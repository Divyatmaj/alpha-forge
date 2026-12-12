"""The engine: keeps BRAIN's simulation slots busy with the most promising candidates,
reads results, learns, and prepares a daily shortlist for you to approve.

Loops (all asyncio, I/O bound — the engine itself uses almost no CPU):
* planner   — tops up the queue: repair > ports > exploration in pyramids you need > evolution > Claude ideas
* runner    — sends batches (multi-simulation when the account allows), polls, stores results
* post      — for passing alphas: fetch PnL, local self-correlation vs your submitted book, BRAIN's /check
* sync      — refreshes pyramid multipliers/counts, consultant summary and your submitted alphas
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from . import fx, gen, llm, results
from .brain import Brain, BrainError, NotSignedIn, VerificationRequired
from .store import Store, decode

log = logging.getLogger("alphaforge.engine")
NY = ZoneInfo("America/New_York")

DEFAULTS = {
    "daily_budget": 3500,          # simulations per BRAIN day (account allows 5,000; leave headroom)
    "slots": 8,                    # concurrent simulations BRAIN allows
    "queue_target": 160,
    "regions": ["USA", "ASI", "EUR", "GLB"],
    "llm_enabled": True,
    "llm_daily_usd": 5.0,
    "daily_target": 4,             # submissions you want per day
    "self_corr_max": 0.7,
    "mix": {"repair": 0.30, "port": 0.10, "explore": 0.40, "evolve": 0.12, "llm": 0.08},
}


def config(store: Store) -> dict:
    return {**DEFAULTS, **store.get("config", {})}


def brain_day_start(now: datetime | None = None) -> float:
    """BRAIN's quota day runs on New York time."""
    now = (now or datetime.now(timezone.utc)).astimezone(NY)
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


@dataclass
class EngineStatus:
    running: bool = False
    paused: bool = False
    message: str = "Starting…"
    in_flight: int = 0
    last_error: str | None = None
    started_today: int = 0
    signed_in: bool = False
    verification_url: str | None = None
    activity: list[str] = field(default_factory=list)


class Engine:
    def __init__(self, store: Store, brain: Brain):
        self.store = store
        self.brain = brain
        self.status = EngineStatus(paused=bool(store.get("engine.paused", False)))
        self._tasks: list[asyncio.Task] = []
        self._wake = asyncio.Event()
        self._slots = asyncio.Semaphore(DEFAULTS["slots"])
        self._rng = random.Random()

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        # Anything left "running" by a previous crash goes back to the queue.
        self.store.conn.execute("UPDATE alphas SET state='queued' WHERE state='running'")
        self.status.running = True
        await self.refresh_session()
        self._tasks = [asyncio.create_task(self._guard(n, f)) for n, f in (
            ("planner", self._planner), ("runner", self._runner), ("post", self._post), ("sync", self._sync))]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.status.running = False

    def pause(self, paused: bool) -> None:
        self.status.paused = paused
        self.store.put("engine.paused", paused)
        self.note("Paused" if paused else "Resumed")
        self._wake.set()

    def note(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M")
        self.status.activity = ([f"{stamp}  {msg}"] + self.status.activity)[:60]
        log.info(msg)

    async def refresh_session(self) -> None:
        s = await self.brain.status()
        if not s.signed_in and not s.verification_url:
            creds = saved_credentials()
            last = self.store.get("brain.auto_signin_at", 0)
            if creds and time.time() - last > 3600:   # captcha sign-in at most hourly
                self.store.put("brain.auto_signin_at", time.time())
                s = await self.brain.sign_in(*creds)
                if s.signed_in:
                    self.note("Signed back in to BRAIN automatically")
        self.status.signed_in = s.signed_in
        self.status.verification_url = s.verification_url
        if not s.signed_in:
            self.status.message = s.message or "Sign in to BRAIN to start."

    async def _guard(self, name: str, fn) -> None:
        """Keep a loop alive across errors; back off on auth problems instead of spinning."""
        while True:
            try:
                await fn()
            except asyncio.CancelledError:
                raise
            except VerificationRequired as v:
                self.status.signed_in = False
                self.status.verification_url = v.url
                self.status.message = "BRAIN wants an identity check — open the link on the dashboard."
                await asyncio.sleep(60)
            except NotSignedIn:
                self.status.signed_in = False
                self.status.message = "Signed out of BRAIN — sign in on the dashboard."
                await asyncio.sleep(60)
            except Exception as e:  # noqa: BLE001 — a loop must never die silently
                self.status.last_error = f"{name}: {e}"
                log.exception("%s loop failed", name)
                await asyncio.sleep(30)

    def _ready(self) -> bool:
        return self.status.signed_in and not self.status.paused

    # ------------------------------------------------------------ budget
    def started_today(self) -> int:
        return self.store.scalar("SELECT count(*) FROM alphas WHERE started_at >= ?", (brain_day_start(),)) or 0

    def budget_left(self) -> int:
        return max(0, config(self.store)["daily_budget"] - self.started_today())

    # ------------------------------------------------------------ planner
    async def _planner(self) -> None:
        while True:
            if self._ready():
                queued = self.store.scalar("SELECT count(*) FROM alphas WHERE state='queued'") or 0
                cfg = config(self.store)
                if queued < cfg["queue_target"] * 0.5 and self.budget_left() > 0:
                    await self.plan(cfg["queue_target"] - queued)
            await asyncio.sleep(45)

    async def plan(self, n: int) -> int:
        cfg = config(self.store)
        mix = cfg["mix"]
        cands: list[gen.Candidate] = []
        cands += gen.repair_batch(self.store, int(n * mix["repair"]))
        cands += gen.port_batch(self.store, int(n * mix["port"]), tuple(cfg["regions"]))
        cands += gen.evolve_batch(self.store, int(n * mix["evolve"]), self._rng)
        targets = self.pyramid_targets()
        per = max(4, int(n * mix["explore"]) // max(1, min(6, len(targets))))
        for region, category, _ in targets[:6]:
            cands += gen.explore_batch(self.store, region, category, per, rng=self._rng)
        added = gen.queue(self.store, cands)
        if cfg["llm_enabled"] and llm.spend_today(self.store) < cfg["llm_daily_usd"] and targets:
            added += await self._llm_ideas(targets, int(n * mix["llm"]))
        if added:
            self.note(f"Queued {added} new candidates")
        return added

    async def _llm_ideas(self, targets, n: int) -> int:
        region, category, _ = targets[self._rng.randrange(min(3, len(targets)))]
        ds = self.store.q("""SELECT id FROM datasets WHERE region=? AND delay=1 AND universe=? AND category=?
                             ORDER BY coalesce(value_score,0) DESC, coalesce(coverage,0) DESC LIMIT 8""",
                          (region, gen.UNIVERSE.get(region, "TOP3000"), category))
        if not ds:
            return 0
        try:
            cands = await llm.ideas(self.store, region, category, self._rng.choice(ds)["id"], n=max(6, n))
        except Exception as e:  # noqa: BLE001 — no key / network: just skip the AI share this round
            self.status.last_error = f"Claude: {e}"
            return 0
        added = gen.queue(self.store, cands)
        if added:
            self.note(f"Claude wrote {added} ideas for {region} {category}")
        return added

    def pyramid_targets(self) -> list[tuple[str, str, float]]:
        """Pyramids to explore, best first: still need alphas this quarter × multiplier × learnability."""
        cfg = config(self.store)
        pyr = self.store.get("brain.pyramids", {})
        counts: dict[str, int] = pyr.get("counts", {})
        mults: dict[str, float] = pyr.get("multipliers", {})
        rows = self.store.q(f"""SELECT region, category, count(*) n FROM datasets WHERE delay=1 AND category IS NOT NULL
                                AND region IN ({','.join('?' * len(cfg['regions']))})
                                AND universe = CASE region {' '.join(f"WHEN '{r}' THEN '{u}'" for r, u in gen.UNIVERSE.items())} END
                                GROUP BY region, category""", tuple(cfg["regions"]))
        hit = gen.arm_stats(self.store, "region || '/' || category")
        out = []
        for r in rows:
            key = f"{r['region']}/D1/{_cat_code(r['category'])}"
            need = max(0, 3 - counts.get(key, 0))
            mult = mults.get(key, 1.0)
            n, s = hit.get(f"{r['region']}/{r['category']}", (0, 0.0))
            rate = (s + 1) / (n + 12)
            score = (1.0 + need) * mult * (0.5 + rate * 10) * self._rng.uniform(0.8, 1.2)
            out.append((r["region"], r["category"], score))
        return sorted(out, key=lambda x: -x[2])

    # ------------------------------------------------------------ runner
    async def _runner(self) -> None:
        while True:
            if not self._ready() or self.budget_left() <= 0:
                self.status.message = ("Paused" if self.status.paused else
                                       "Daily simulation budget used — resumes at midnight New York time"
                                       if self.status.signed_in else self.status.message)
                try:
                    await asyncio.wait_for(self._wake.wait(), 60)
                except asyncio.TimeoutError:
                    pass
                self._wake.clear()
                continue
            await self._slots.acquire()
            batch = self._next_batch()
            if not batch:
                self._slots.release()
                await asyncio.sleep(20)
                continue
            asyncio.create_task(self._run_batch(batch))

    def _next_batch(self) -> list[dict]:
        size = 10 if self.brain.session.can_multi else 1
        size = min(size, self.budget_left())
        if size <= 0:
            return []
        first = self.store.one("SELECT * FROM alphas WHERE state='queued' ORDER BY priority DESC, id LIMIT 1")
        if not first:
            return []
        # A multi-simulation must share region and delay.
        rows = self.store.q("""SELECT * FROM alphas WHERE state='queued' AND region=? AND delay=?
                               ORDER BY priority DESC, id LIMIT ?""", (first["region"], first["delay"], size))
        ids = [r["id"] for r in rows]
        now = time.time()
        with self.store.tx() as c:
            c.execute(f"UPDATE alphas SET state='running', started_at=? WHERE id IN ({','.join('?' * len(ids))})", (now, *ids))
        return [decode(r) for r in rows]

    async def _run_batch(self, batch: list[dict]) -> None:
        self.status.in_flight += len(batch)
        try:
            bodies = [{"type": "REGULAR", "settings": b["settings"], "regular": b["expr"]} for b in batch]
            path = await self.brain.start_simulation(bodies if len(bodies) > 1 else bodies[0])
            done = await self.brain.wait_simulation(path)
            if len(batch) == 1:
                await self._finish(batch[0], done)
            else:
                children = (done or {}).get("children") or []
                for i, child in enumerate(children[:len(batch)]):
                    child_body = await self.brain.wait_simulation(f"/simulations/{child}")
                    await self._finish(batch[i], child_body)
                for b in batch[len(children):]:
                    self._fail(b, (done or {}).get("message") or "BRAIN returned no result for this child")
            self.status.started_today = self.started_today()
        except BrainError as e:
            for b in batch:
                self._fail(b, str(e)[:500])
            if isinstance(e, (NotSignedIn, VerificationRequired)):
                with self.store.tx() as c:   # not their fault: requeue
                    c.execute(f"UPDATE alphas SET state='queued', error=NULL, started_at=NULL WHERE id IN "
                              f"({','.join('?' * len(batch))})", [b["id"] for b in batch])
                raise
        finally:
            self.status.in_flight -= len(batch)
            self._slots.release()

    def _fail(self, row: dict, message: str) -> None:
        self.store.update_alpha(row["id"], state="error", error=message, finished_at=time.time())

    async def _finish(self, row: dict, sim: dict) -> None:
        if not sim or sim.get("status") in ("ERROR", "FAIL") or not sim.get("alpha"):
            self._fail(row, (sim or {}).get("message") or "simulation error")
            return
        body = await self.brain.alpha(sim["alpha"])
        res = results.from_alpha(body)
        self.store.update_alpha(row["id"], state="done", brain_id=sim["alpha"], finished_at=time.time(), **res.columns())
        if res.passes:
            self.note(f"PASS  Sharpe {res.sharpe:.2f} fitness {res.fitness:.2f}  {row['region']} {row.get('category') or ''}  {row['expr'][:60]}")

    # ------------------------------------------------------------ post-processing
    async def _post(self) -> None:
        while True:
            if self.status.signed_in:
                rows = [decode(r) for r in self.store.q("""
                    SELECT * FROM alphas WHERE state='done' AND passes=1 AND status='UNSUBMITTED'
                      AND self_corr IS NULL AND note IS NULL ORDER BY finished_at DESC LIMIT 5""")]
                for r in rows:
                    await self.vet(r)
            await asyncio.sleep(60)

    async def vet(self, r: dict) -> None:
        """Local self-correlation first (free), then BRAIN's own check (authoritative)."""
        try:
            dates, daily = await self.brain.pnl(r["brain_id"])
            with self.store.tx() as c:
                c.execute("INSERT OR REPLACE INTO pnl(alpha_id, dates, values_) VALUES (?,?,?)",
                          (r["id"], json.dumps(dates), json.dumps(daily)))
            local = self.local_self_corr(r["id"], r["region"])
            if local is not None and local >= config(self.store)["self_corr_max"] + 0.05:
                self.store.update_alpha(r["id"], self_corr=local, note=f"too similar to a submitted alpha (corr {local:.2f})")
                return
            check = await self.brain.check(r["brain_id"])
            res = results.apply_check(results.from_alpha(await self.brain.alpha(r["brain_id"])), check)
            self.store.update_alpha(r["id"], **res.columns(),
                                    note="ready" if res.passes else f"BRAIN check failed: {', '.join(res.failed)}")
            if res.passes:
                self.note(f"READY to submit: {r['expr'][:70]}")
        except BrainError as e:
            self.store.update_alpha(r["id"], note=f"check error: {str(e)[:200]}")

    def local_self_corr(self, alpha_id: int, region: str) -> float | None:
        mine = self.store.one("SELECT dates, values_ FROM pnl WHERE alpha_id=?", (alpha_id,))
        if not mine:
            return None
        md = dict(zip(json.loads(mine["dates"]), json.loads(mine["values_"])))
        worst = None
        for o in self.store.q("""SELECT p.dates, p.values_ FROM pnl p JOIN alphas a ON a.id = p.alpha_id
                                 WHERE a.status='ACTIVE' AND a.region=? AND a.id != ?""", (region, alpha_id)):
            od = dict(zip(json.loads(o["dates"]), json.loads(o["values_"])))
            common = sorted(set(md) & set(od))[-1000:]   # ~4 years of trading days
            if len(common) < 120:
                continue
            a = np.array([md[d] for d in common])
            b = np.array([od[d] for d in common])
            if a.std() == 0 or b.std() == 0:
                continue
            c = float(np.corrcoef(a, b)[0, 1])
            worst = c if worst is None else max(worst, c)
        return worst

    # ------------------------------------------------------------ sync with BRAIN
    async def _sync(self) -> None:
        while True:
            if self.status.signed_in:
                await self.sync_account()
            else:
                await self.refresh_session()
            await asyncio.sleep(1800)

    async def sync_account(self) -> None:
        mults_raw = await self.brain.pyramid_multipliers()
        q = await self._quarter()
        counts_raw = await self.brain.pyramid_alphas(q.get("startDate"), q.get("endDate"))
        def key(item):
            cat = item.get("category") or {}
            code = _cat_code(cat.get("name")) if cat.get("name") else str(cat.get("id") or "OTHER").upper()
            return f"{item.get('region')}/D{item.get('delay')}/{code}"
        self.store.put("brain.pyramids", {
            "multipliers": {key(i): i.get("multiplier") for i in mults_raw if i.get("multiplier") is not None},
            "counts": {key(i): int(i.get("alphaCount") or 0) for i in counts_raw},
            "names": {key(i): (i.get("category") or {}).get("name") for i in mults_raw},
            "quarter": q, "at": time.time()})
        self.store.put("brain.summary", await self.brain.consultant_summary())
        # Mark alphas you submitted elsewhere (e.g. on the website) as ACTIVE so correlation checks include them.
        page = await self.brain.my_alphas("ACTIVE", limit=100)
        for a in page.get("results") or []:
            self.store.conn.execute("UPDATE alphas SET status='ACTIVE' WHERE brain_id=?", (a.get("id"),))
        self.note("Synced pyramids and submissions with BRAIN")

    async def _quarter(self) -> dict:
        try:
            summary = await self.brain.consultant_summary()
            qs = summary.get("quarters") or summary.get("data", {}).get("quarters") or []
            if qs:
                return qs[0]
        except BrainError:
            pass
        now = datetime.now(NY).date()
        start = now.replace(month=3 * ((now.month - 1) // 3) + 1, day=1)
        end = (start.replace(month=start.month + 3) if start.month < 10 else start.replace(year=start.year + 1, month=1)) - timedelta(days=1)
        return {"startDate": start.isoformat(), "endDate": end.isoformat()}

    # ------------------------------------------------------------ shortlist & submit
    def shortlist(self, limit: int = 12) -> list[dict]:
        counts = self.store.get("brain.pyramids", {}).get("counts", {})
        rows = [decode(r) for r in self.store.q("""
            SELECT * FROM alphas WHERE passes=1 AND status='UNSUBMITTED' AND state='done'
              AND (note IS NULL OR note='ready') AND coalesce(self_corr, 0) < ?""",
            (config(self.store)["self_corr_max"],))]
        rows = [r for r in rows if not results.implausible(r)]
        for r in rows:
            r["score"] = results.submit_score(r, counts)
            r["ready"] = r.get("note") == "ready"
            r["power_pool"] = results.is_power_pool(r.get("checks")) and (r.get("sharpe") or 0) < (results._limit(r, "LOW_SHARPE") or 1.25)
        # Diversify: at most two per pyramid in the visible list.
        rows.sort(key=lambda r: (-int(r["ready"]), -r["score"]))
        seen: dict[str, int] = {}
        out = []
        for r in rows:
            k = f"{r['region']}/{r.get('category')}"
            if seen.get(k, 0) >= 2:
                continue
            seen[k] = seen.get(k, 0) + 1
            out.append(r)
            if len(out) >= limit:
                break
        return out

    async def submit(self, alpha_id: int, description: str | None = None) -> dict:
        """You pressed Submit. Re-check, attach a Power Pool description if needed, submit, confirm ACTIVE."""
        r = self.store.alpha(alpha_id)
        if not r or r["status"] != "UNSUBMITTED" or not r.get("brain_id"):
            return {"ok": False, "message": "This alpha can't be submitted."}
        self.store.update_alpha(alpha_id, status="SUBMITTING")
        try:
            if description:
                await self.brain.set_properties(r["brain_id"], regular={"description": description})
            outcome = await self.brain.submit(r["brain_id"])
            body = await self.brain.alpha(r["brain_id"])
            if body.get("status") == "ACTIVE":
                self.store.update_alpha(alpha_id, status="ACTIVE", submitted_at=time.time(), note="submitted")
                self.note(f"Submitted ✓ {r['expr'][:60]}")
                return {"ok": True, "message": "Submitted — BRAIN shows it as ACTIVE."}
            failed = [c.get("name") for c in ((outcome or {}).get("is") or {}).get("checks", []) if c.get("result") == "FAIL"]
            self.store.update_alpha(alpha_id, status="UNSUBMITTED", note=f"BRAIN refused: {', '.join(failed) or body.get('status')}")
            return {"ok": False, "message": f"BRAIN did not accept it ({', '.join(failed) or body.get('status')})."}
        except BrainError as e:
            self.store.update_alpha(alpha_id, status="UNSUBMITTED", note=f"submit error: {str(e)[:200]}")
            return {"ok": False, "message": str(e)}


def saved_credentials() -> tuple[str, str] | None:
    import keyring
    try:
        email = keyring.get_password(llm.KEYRING_SERVICE, "brain-email")
        pw = keyring.get_password(llm.KEYRING_SERVICE, "brain-password") if email else None
    except keyring.errors.KeyringError:
        return None
    return (email, pw) if email and pw else None


def save_credentials(email: str, password: str) -> None:
    import keyring
    keyring.set_password(llm.KEYRING_SERVICE, "brain-email", email)
    keyring.set_password(llm.KEYRING_SERVICE, "brain-password", password)


_CAT_CODES = {"Price Volume": "PV", "Fundamental": "FUNDAMENTAL", "Analyst": "ANALYST", "Model": "MODEL",
              "News": "NEWS", "Sentiment": "SENTIMENT", "Social Media": "SOCIALMEDIA", "Option": "OPTION",
              "Other": "OTHER", "Risk": "RISK", "Earnings": "EARNINGS", "Institutions": "INSTITUTIONS",
              "Short Interest": "SHORTINTEREST", "Insiders": "INSIDERS", "Macro": "MACRO", "Imbalance": "IMBALANCE"}


def _cat_code(name: str | None) -> str:
    return _CAT_CODES.get(name or "", (name or "OTHER").upper().replace(" ", ""))
