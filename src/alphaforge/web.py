"""Local dashboard: FastAPI JSON API + a single-page UI, served on 127.0.0.1 only."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

from . import llm, results
from .brain import Brain
from .engine import DEFAULTS, Engine, brain_day_start, config, save_credentials, saved_credentials, _cat_code
from .store import Store, decode

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("alphaforge.web")


def create_app(store: Store | None = None, brain: Brain | None = None, start_engine: bool = True) -> FastAPI:
    store = store or Store()
    brain = brain or Brain(store)
    engine = Engine(store, brain)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_engine:
            await engine.start()
        yield
        await engine.stop()
        await brain.close()

    app = FastAPI(title="Alpha Forge", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    # ---------------------------------------------------------------- status
    @app.get("/api/status")
    async def status():
        day = brain_day_start()
        q = store.scalar
        cfg = config(store)
        submitted_today = q("SELECT count(*) FROM alphas WHERE status='ACTIVE' AND submitted_at >= ?", (day,)) or 0
        st = engine.status
        return {
            "signedIn": st.signed_in, "verificationUrl": st.verification_url, "paused": st.paused,
            "message": st.message, "lastError": st.last_error, "inFlight": st.in_flight,
            "activity": st.activity[:25], "user": brain.session.user_id,
            "multiSim": brain.session.can_multi, "savedLogin": saved_credentials() is not None,
            "today": {
                "simulated": engine.started_today(), "budget": cfg["daily_budget"],
                "passed": q("SELECT count(*) FROM alphas WHERE passes=1 AND finished_at >= ?", (day,)) or 0,
                "submitted": submitted_today, "target": cfg["daily_target"],
                "ready": q("SELECT count(*) FROM alphas WHERE note='ready' AND status='UNSUBMITTED'") or 0,
                "llmSpend": round(llm.spend_today(store), 2), "llmBudget": cfg["llm_daily_usd"],
            },
            "queue": q("SELECT count(*) FROM alphas WHERE state='queued'") or 0,
            "totals": {
                "alphas": q("SELECT count(*) FROM alphas") or 0,
                "passing": q("SELECT count(*) FROM alphas WHERE passes=1") or 0,
                "submitted": q("SELECT count(*) FROM alphas WHERE status='ACTIVE'") or 0,
            },
            "claudeKey": llm.api_key() is not None,
            "config": cfg,
        }

    # ---------------------------------------------------------------- auth
    @app.post("/api/signin")
    async def signin(email: str = Body(...), password: str = Body(...), remember: bool = Body(True)):
        s = await brain.sign_in(email, password)
        if s.signed_in and remember:
            save_credentials(email, password)
        await engine.refresh_session()
        if s.signed_in:
            engine.note("Signed in to BRAIN")
            asyncio.create_task(engine.sync_account())
        return {"signedIn": s.signed_in, "message": s.message, "verificationUrl": s.verification_url,
                "inquiry": s.inquiry}

    @app.post("/api/verify")
    async def verify():
        inquiry = brain.session.inquiry
        if not inquiry:
            raise HTTPException(400, "No identity check is pending")
        s = await brain.finish_verification(inquiry)
        await engine.refresh_session()
        return {"signedIn": s.signed_in}

    @app.post("/api/claude-key")
    async def claude_key(key: str = Body(..., embed=True)):
        llm.set_api_key(key)
        return {"ok": True}

    # ---------------------------------------------------------------- control
    @app.post("/api/pause")
    async def pause(paused: bool = Body(..., embed=True)):
        engine.pause(paused)
        return {"paused": paused}

    @app.post("/api/config")
    async def set_config(values: dict = Body(...)):
        cfg = store.get("config", {})
        for k, v in values.items():
            if k in DEFAULTS:
                cfg[k] = v
        store.put("config", cfg)
        return config(store)

    @app.post("/api/plan")
    async def plan_now():
        return {"queued": await engine.plan(config(store)["queue_target"])}

    # ---------------------------------------------------------------- shortlist & submit
    @app.get("/api/shortlist")
    async def shortlist():
        return [_view(r) for r in engine.shortlist()]

    @app.get("/api/description/{alpha_id}")
    async def description(alpha_id: int):
        r = store.alpha(alpha_id)
        if not r:
            raise HTTPException(404)
        try:
            text = await llm.power_pool_description(store, r)
        except Exception:  # noqa: BLE001 — no Claude key: give an editable starting point
            text = llm.fallback_description(r)
        return {"description": text}

    @app.post("/api/submit/{alpha_id}")
    async def submit(alpha_id: int, description: str | None = Body(None, embed=True)):
        return await engine.submit(alpha_id, description)

    @app.post("/api/vet/{alpha_id}")
    async def vet(alpha_id: int):
        r = store.alpha(alpha_id)
        if not r:
            raise HTTPException(404)
        await engine.vet(r)
        return _view(store.alpha(alpha_id))

    @app.post("/api/dismiss/{alpha_id}")
    async def dismiss(alpha_id: int):
        store.update_alpha(alpha_id, note="dismissed")
        return {"ok": True}

    # ---------------------------------------------------------------- insight
    @app.get("/api/pyramids")
    async def pyramids():
        pyr = store.get("brain.pyramids", {})
        local = store.q("""SELECT region, category, count(*) n, sum(passes) p,
                                  sum(CASE WHEN status='ACTIVE' THEN 1 ELSE 0 END) s
                           FROM alphas WHERE state='done' AND category IS NOT NULL GROUP BY region, category""")
        cells = {}
        for r in local:
            k = f"{r['region']}/D1/{_cat_code(r['category'])}"
            cells[k] = {"region": r["region"], "category": r["category"], "tried": r["n"],
                        "passing": r["p"] or 0, "submittedAllTime": r["s"] or 0}
        for k, m in (pyr.get("multipliers") or {}).items():
            reg, _, code = k.split("/")
            cells.setdefault(k, {"region": reg, "category": (pyr.get("names") or {}).get(k) or code,
                                 "tried": 0, "passing": 0, "submittedAllTime": 0})["multiplier"] = m
        for k, c in (pyr.get("counts") or {}).items():
            if k in cells:
                cells[k]["quarter"] = c
        return {"cells": list(cells.values()), "synced": pyr.get("at"), "quarter": pyr.get("quarter"),
                "summary": store.get("brain.summary")}

    @app.get("/api/stats")
    async def stats():
        since = time.time() - 14 * 86_400
        by_source = store.q("""SELECT source, count(*) n, sum(passes) p, avg(sharpe) sh,
                               sum(CASE WHEN sharpe >= 1.25 THEN 1 ELSE 0 END) strong
                               FROM alphas WHERE state='done' AND finished_at >= ? GROUP BY source""", (since,))
        by_day = store.q("""SELECT date(finished_at, 'unixepoch', 'localtime') d, count(*) n, sum(passes) p
                            FROM alphas WHERE state='done' AND finished_at >= ? GROUP BY d ORDER BY d""", (since,))
        llm_rows = store.q("SELECT date(at,'unixepoch','localtime') d, sum(cost_usd) c, sum(ideas) i FROM llm_calls GROUP BY d ORDER BY d DESC LIMIT 14")
        return {"bySource": [dict(r) for r in by_source], "byDay": [dict(r) for r in by_day],
                "llm": [dict(r) for r in llm_rows]}

    @app.get("/api/alphas")
    async def alphas(view: str = "recent", limit: int = 200):
        where = {
            "recent": "state='done'",
            "passing": "passes=1",
            "near": "state='done' AND passes=0 AND sharpe >= 1.2",
            "queued": "state='queued'",
            "errors": "state='error'",
            "submitted": "status='ACTIVE'",
        }.get(view, "state='done'")
        order = "priority DESC" if view == "queued" else "coalesce(finished_at, created_at) DESC"
        rows = store.q(f"SELECT * FROM alphas WHERE {where} ORDER BY {order} LIMIT ?", (min(limit, 1000),))
        return [_view(decode(r)) for r in rows]

    return app


def _view(r: dict) -> dict:
    d = results.diagnose(r) if r.get("state") == "done" else None
    return {
        "id": r["id"], "expr": r["expr"], "region": r["region"], "universe": r["universe"],
        "delay": r["delay"], "decay": r.get("decay"), "neutralization": r.get("neutralization"),
        "source": r["source"], "recipe": r.get("recipe"), "category": r.get("category"),
        "state": r["state"], "status": r.get("status"), "note": r.get("note"), "error": r.get("error"),
        "sharpe": r.get("sharpe"), "fitness": r.get("fitness"), "turnover": r.get("turnover"),
        "returns": r.get("returns"), "drawdown": r.get("drawdown"), "testSharpe": r.get("test_sharpe"),
        "selfCorr": r.get("self_corr"), "failed": r.get("failed") or [],
        "pyramids": [p.get("name") for p in (r.get("pyramids") or []) if isinstance(p, dict)],
        "themes": [t.get("name") for t in (r.get("themes") or []) if isinstance(t, dict)],
        "diagnosis": d.reason if d else None, "kind": d.kind if d else None,
        "score": round(r.get("score", 0), 2) if r.get("score") is not None else None,
        "ready": r.get("ready"), "powerPool": r.get("power_pool"),
        "brainUrl": f"https://platform.worldquantbrain.com/alpha/{r['brain_id']}" if r.get("brain_id") else None,
        "finishedAt": r.get("finished_at"),
    }
