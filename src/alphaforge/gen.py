"""Candidate generators.

Every generator returns ``Candidate`` objects; the planner decides how many of each to queue.

* repair   — rescue near-misses (the biggest lever: 500+ alphas with Sharpe ≥ 1.25 failed only
             on turnover/fitness/weight/sub-universe). Each diagnosis maps to targeted fixes.
* explore  — new ideas in a chosen pyramid (region × data category): pick a dataset and fields,
             then a template with turnover control built in. Every template stays within the
             Power Pool limits (≤ 8 operators, ≤ 3 fields) so a Sharpe ≥ 1.0 is already useful.
* evolve   — mutate winners: swap to a sibling field, change horizon, peer group, neutralization.
* port     — re-run a winner in another region where the same fields exist (new pyramids, cheap).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Iterable

from . import fx
from .results import diagnose
from .store import Store

# Default universe per region (what the user's account simulates in).
UNIVERSE = {"USA": "TOP3000", "ASI": "MINVOL1M", "EUR": "TOP2500", "GLB": "MINVOL1M",
            "CHN": "TOP2000U", "JPN": "TOP1600", "AMR": "TOP600", "KOR": "TOP600", "TWN": "TOP500",
            "HKG": "TOP500", "IND": "TOP500", "GBR": "TOP800", "DEU": "TOP500"}
NEUTRALIZATIONS = ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET")
GROUPS = ("subindustry", "industry", "sector")


def settings_for(region: str, delay: int = 1, universe: str | None = None, **over) -> dict:
    s = {"instrumentType": "EQUITY", "region": region, "universe": universe or UNIVERSE.get(region, "TOP3000"),
         "delay": delay, "decay": 0, "neutralization": "INDUSTRY", "truncation": 0.08,
         "pasteurization": "ON", "unitHandling": "VERIFY", "nanHandling": "ON",
         "language": "FASTEXPR", "visualization": False, "testPeriod": "P2Y0M0D"}
    if region in ("ASI", "JPN", "KOR", "TWN", "HKG"):
        s["maxTrade"] = "ON"     # BRAIN's investability rule for these markets
    s.update(over)
    return s


@dataclass
class Candidate:
    expr: str
    settings: dict
    source: str
    recipe: str
    priority: float = 0.0
    parent_id: int | None = None
    template_id: str | None = None
    dataset_id: str | None = None
    category: str | None = None

    def row(self) -> dict:
        try:
            summary = fx.summarize(self.expr)
            fields = summary.fields
        except fx.FxError:
            fields = []
        s = self.settings
        return {"fp": fx.fingerprint(self.expr, s), "expr": self.expr, "settings": s,
                "region": s["region"], "universe": s["universe"], "delay": s["delay"],
                "decay": s.get("decay", 0), "neutralization": s.get("neutralization"),
                "truncation": s.get("truncation"), "source": self.source, "recipe": self.recipe,
                "priority": self.priority, "parent_id": self.parent_id, "template_id": self.template_id,
                "dataset_id": self.dataset_id, "category": self.category, "fields": fields, "state": "queued"}


def queue(store: Store, cands: Iterable[Candidate]) -> int:
    """Insert candidates that are valid and new. Returns how many were queued."""
    n = 0
    with store.tx():
        for c in cands:
            if not fx.is_valid(c.expr):
                continue
            if store.insert_alpha(c.row()):
                n += 1
    return n


# ---------------------------------------------------------------- repair

def _parent_settings(r: dict) -> dict:
    s = r["settings"] if isinstance(r["settings"], dict) else json.loads(r["settings"])
    return {**settings_for(r["region"], r["delay"], r["universe"]), **s}


def repairs_for(r: dict) -> list[Candidate]:
    """Targeted fixes for one finished alpha, ordered best-first."""
    d = diagnose(r)
    base = _parent_settings(r)
    e = r["expr"]
    out: list[Candidate] = []
    pr = (r.get("sharpe") or 0)

    def add(expr: str, recipe: str, bonus: float = 0.0, **over):
        out.append(Candidate(expr, {**base, **over}, "repair", f"{d.kind}: {recipe}", priority=pr + bonus,
                             parent_id=r["id"], dataset_id=r.get("dataset_id"), category=r.get("category")))

    def safe(f, *a):
        try:
            return f(e, *a)
        except fx.FxError:
            return None

    if d.kind == "NEAR_TURNOVER":
        to = r.get("turnover") or 0.5
        for dec in ((6, 12, 20) if to > 0.5 else (4, 8, 15)):
            if dec > (base.get("decay") or 0):
                add(e, f"decay {dec}", 0.3, decay=dec)
        for t, label in (("ts_decay_linear({x}, 10)", "linear-decay smoothing 10d"),
                         ("ts_mean({x}, 5)", "5-day average"),
                         ("hump({x}, hump=0.01)", "hump: ignore tiny weight changes")):
            if (w := safe(fx.wrap, t)):
                add(w, label, 0.2)
        if (w := safe(fx.wrap, "trade_when(volume > adv20, {x}, -1)")):
            add(w, "trade only on high-volume days", 0.1)
    elif d.kind == "CONCENTRATED":
        if "scale(" in e and (w := safe(fx.replace_call, "scale", "rank")):
            add(w, "scale → rank (caps the biggest weights)", 0.3)
        if (w := safe(fx.wrap, "rank(winsorize({x}, std=4))")):
            add(w, "winsorize + rank", 0.2)
        add(e, "truncation 0.03", 0.1, truncation=0.03)
    elif d.kind == "SUB_UNIVERSE":
        for g in ("subindustry", "industry"):
            if (w := safe(fx.wrap, f"group_rank({{x}}, {g})")):
                add(w, f"rank within {g}", 0.2, neutralization=g.upper())
        add(e, "subindustry neutralization", 0.1, neutralization="SUBINDUSTRY")
    elif d.kind == "WEAK_RECENT":
        if (w := safe(fx.scale_windows, 2.0)):
            add(w, "double the lookbacks (slower, steadier)", 0.1)
        for n in NEUTRALIZATIONS:
            if n != base.get("neutralization"):
                add(e, f"{n.lower()} neutralization", 0.0, neutralization=n)
    elif d.kind == "FLIP":
        if (w := safe(fx.negate)):
            add(w, "flip the sign", 0.4)
    elif d.kind == "NEAR_POWER_POOL":
        for n in NEUTRALIZATIONS:
            if n != base.get("neutralization"):
                add(e, f"{n.lower()} neutralization", 0.0, neutralization=n)
        add(e, "decay 4", 0.0, decay=max(4, base.get("decay") or 0))
    return out


def repair_batch(store: Store, limit: int) -> list[Candidate]:
    """Best unrepaired near-misses → their fixes."""
    rows = store.q("""
        SELECT a.* FROM alphas a
        WHERE a.state = 'done' AND a.passes = 0 AND a.sharpe IS NOT NULL
          AND (a.sharpe >= 1.05 OR a.sharpe <= -1.2)
          AND NOT EXISTS (SELECT 1 FROM alphas c WHERE c.parent_id = a.id AND c.source = 'repair')
        ORDER BY abs(a.sharpe) * coalesce(a.fitness, 0.5) DESC
        LIMIT ?""", (max(1, limit // 3),))
    from .store import decode
    out: list[Candidate] = []
    for row in rows:
        out += repairs_for(decode(row))
        if len(out) >= limit:
            break
    return out[:limit]


# ---------------------------------------------------------------- templates

@dataclass(frozen=True)
class Template:
    id: str
    text: str                 # placeholders: {f} field, {w} window, {g} group
    families: tuple[str, ...] # which data categories it suits ("*" = any)
    windows: tuple[int, ...] = (63, 126, 252)
    decays: tuple[int, ...] = (0, 4)
    why: str = ""


# Built from what has passed on this account (slow, smoothed, group-relative signals) and
# from the public playbook. ts_backfill raises coverage on sparse fields and isn't counted.
TEMPLATES: tuple[Template, ...] = (
    Template("grank_tsrank", "group_rank(ts_rank(ts_backfill({f}, 21), {w}), {g})", ("*",),
             why="Unusual for this stock vs its own history, compared within peers"),
    Template("gscale_tsmean", "group_scale(ts_mean(ts_backfill({f}, 21), {w}), {g})", ("*",), (21, 63, 252),
             why="Smoothed level relative to peers — your two strongest passers use this"),
    Template("zscore", "rank(ts_zscore(ts_backfill({f}, 63), {w}))", ("*",), (63, 126),
             why="How far from its own normal the value is right now"),
    Template("grank_decay", "group_rank(ts_decay_linear(ts_backfill({f}, 21), {w}), {g})", ("*",), (5, 10, 21),
             why="Recent values weighted more, compared within peers; built-in smoothing"),
    Template("revision", "group_rank(ts_delta(ts_backfill({f}, 63), {w}), {g})",
             ("Analyst", "Fundamental", "Earnings", "Model", "Other", "Institutions", "Short Interest"), (21, 63),
             why="Change in the value (revisions/drift), compared within peers"),
    Template("neg_revision", "-group_rank(ts_delta(ts_backfill({f}, 63), {w}), {g})",
             ("Short Interest", "Risk", "Insiders"), (21, 63),
             why="Rising short interest / risk predicts underperformance"),
    Template("av_diff", "rank(ts_av_diff(ts_backfill({f}, 21), {w}))",
             ("News", "Sentiment", "Social Media", "Other", "Model"), (21, 63),
             why="Today's value vs its recent average — surprises in attention/sentiment"),
    Template("yield", "group_rank(ts_backfill({f}, 63) / cap, {g})", ("Fundamental", "Analyst", "Earnings"), (63,),
             why="Value per dollar of market cap (yield-style), within peers"),
    Template("vec_mean", "group_rank(ts_mean(vec_avg({f}), {w}), {g})", ("*",), (5, 21, 63),
             why="Average of a vector field (news/sentiment events), smoothed, within peers"),
    Template("option_spread", "rank(ts_mean(ts_backfill({f}, 21), {w}))", ("Option", "Risk", "Imbalance"), (5, 21),
             why="Smoothed option-implied signal"),
)


def template_for_field(field_type: str | None, category: str | None) -> list[Template]:
    vector = (field_type or "").upper() == "VECTOR"
    out = []
    for t in TEMPLATES:
        if vector != ("vec_avg" in t.text):
            continue
        if "*" in t.families or (category and category in t.families):
            out.append(t)
    return out


def render(t: Template, f: str, w: int, g: str) -> str:
    return t.text.format(f=f, w=w, g=g)


# ---------------------------------------------------------------- bandit statistics

def arm_stats(store: Store, dim: str, where: str = "1=1", params: tuple = ()) -> dict[str, tuple[int, float]]:
    """(trials, successes) per value of ``dim``. Success = passes, or a strong near-miss (half credit)."""
    rows = store.q(f"""
        SELECT {dim} AS k, count(*) AS n,
               sum(CASE WHEN passes = 1 THEN 1.0
                        WHEN sharpe >= 1.25 OR (sharpe >= 1.0 AND checks LIKE '%POWER_POOL_CORRELATION%') THEN 0.5
                        ELSE 0 END) AS s
        FROM alphas WHERE state = 'done' AND {dim} IS NOT NULL AND {where} GROUP BY {dim}""", params)
    return {r["k"]: (r["n"], r["s"] or 0.0) for r in rows}


def thompson(options: list[str], stats: dict[str, tuple[int, float]], prior: tuple[float, float] = (1, 12),
             rng: random.Random | None = None) -> str:
    """Pick the option with the highest Beta-sampled success rate (exploration built in)."""
    rng = rng or random
    best, best_v = options[0], -1.0
    for o in options:
        n, s = stats.get(o, (0, 0.0))
        v = rng.betavariate(prior[0] + s, prior[1] + max(0.0, n - s))
        if v > best_v:
            best, best_v = o, v
    return best


# ---------------------------------------------------------------- explore

def explore_batch(store: Store, region: str, category: str, limit: int, delay: int = 1,
                  rng: random.Random | None = None) -> list[Candidate]:
    """New ideas inside one pyramid (region × category)."""
    rng = rng or random.Random()
    universe = UNIVERSE.get(region, "TOP3000")
    datasets = store.q("""SELECT id, name, coverage, value_score, field_count, user_count FROM datasets
                          WHERE region=? AND delay=? AND universe=? AND category=? AND field_count > 0""",
                       (region, delay, universe, category))
    if not datasets:
        return []
    ds_stats = arm_stats(store, "dataset_id", "region = ?", (region,))
    tpl_stats = arm_stats(store, "template_id")
    neut_stats = arm_stats(store, "neutralization", "region = ?", (region,))
    out: list[Candidate] = []
    tried = 0
    while len(out) < limit and tried < limit * 6:
        tried += 1
        ds_ids = [d["id"] for d in datasets]
        ds = thompson(ds_ids, ds_stats, rng=rng)
        fields = store.q("""SELECT id, type, coverage, alpha_count FROM fields
                            WHERE dataset_id=? AND region=? AND delay=? AND universe=?
                              AND coalesce(coverage, 0.5) >= 0.3 AND type IN ('MATRIX', 'VECTOR')""",
                         (ds, region, delay, universe))
        if not fields:
            datasets = [d for d in datasets if d["id"] != ds]
            if not datasets:
                break
            continue
        # Prefer fields with good coverage that few people have mined (less prod-correlation).
        weights = [max(0.05, (f["coverage"] or 0.5)) / (1 + (f["alpha_count"] or 0) / 50) for f in fields]
        f = rng.choices(fields, weights=weights)[0]
        tpls = template_for_field(f["type"], category)
        if not tpls:
            continue
        chosen = thompson([x.id for x in tpls], tpl_stats, rng=rng)
        t = next(x for x in tpls if x.id == chosen)
        w, g = rng.choice(t.windows), rng.choice(GROUPS)
        neut = thompson(list(NEUTRALIZATIONS), neut_stats, rng=rng)
        expr = render(t, f["id"], w, g)
        s = settings_for(region, delay, universe, neutralization=neut, decay=rng.choice(t.decays))
        out.append(Candidate(expr, s, "explore", f"{category}: {t.why}", priority=0.5,
                             template_id=t.id, dataset_id=ds, category=category))
    return out


# ---------------------------------------------------------------- evolve & port

def evolve_batch(store: Store, limit: int, rng: random.Random | None = None) -> list[Candidate]:
    """Mutate the best recent alphas (passers and strong near-misses)."""
    rng = rng or random.Random()
    from .store import decode
    rows = [decode(r) for r in store.q("""
        SELECT * FROM alphas WHERE state='done' AND sharpe >= 1.2 AND coalesce(fitness,0) >= 0.7
        ORDER BY passes DESC, fitness DESC, finished_at DESC LIMIT 60""")]
    out: list[Candidate] = []
    rng.shuffle(rows)
    for r in rows:
        if len(out) >= limit:
            break
        base = _parent_settings(r)
        try:
            summary = fx.summarize(r["expr"])
        except fx.FxError:
            continue
        muts: list[tuple[str, dict, str]] = []
        # sibling field from the same dataset
        if summary.fields and r.get("dataset_id"):
            sib = store.q("""SELECT id FROM fields WHERE dataset_id=? AND region=? AND delay=? AND universe=?
                             AND id != ? AND coalesce(coverage,0.5) >= 0.4 ORDER BY random() LIMIT 2""",
                          (r["dataset_id"], r["region"], r["delay"], r["universe"], summary.fields[0]))
            for s in sib:
                muts.append((fx.swap_field(r["expr"], summary.fields[0], s["id"]), {}, f"sibling field {s['id']}"))
        for factor, label in ((0.5, "shorter horizon"), (2.0, "longer horizon")):
            try:
                muts.append((fx.scale_windows(r["expr"], factor), {}, label))
            except fx.FxError:
                pass
        for n in NEUTRALIZATIONS:
            if n != base.get("neutralization"):
                muts.append((r["expr"], {"neutralization": n}, f"{n.lower()} neutralization"))
                break
        for expr, over, label in muts[:3]:
            out.append(Candidate(expr, {**base, **over}, "evolve", label, priority=(r.get("fitness") or 0),
                                 parent_id=r["id"], dataset_id=r.get("dataset_id"), category=r.get("category")))
    return out[:limit]


def port_batch(store: Store, limit: int, regions: tuple[str, ...] = ("USA", "EUR", "ASI", "GLB")) -> list[Candidate]:
    """Run passers in other regions where every field exists — each is a new pyramid."""
    from .store import decode
    rows = [decode(r) for r in store.q("""
        SELECT * FROM alphas WHERE state='done' AND (passes = 1 OR status = 'ACTIVE') AND sharpe >= 1.2
        ORDER BY finished_at DESC LIMIT 80""")]
    out: list[Candidate] = []
    for r in rows:
        fields = r.get("fields") or []
        if not fields:
            continue
        for region in regions:
            if region == r["region"]:
                continue
            uni = UNIVERSE[region]
            have = store.scalar(f"""SELECT count(DISTINCT id) FROM fields WHERE region=? AND delay=? AND universe=?
                                    AND id IN ({','.join('?' * len(fields))})""",
                                (region, r["delay"], uni, *fields))
            if have != len(fields):
                continue
            base = _parent_settings(r)
            s = settings_for(region, r["delay"], uni, neutralization=base.get("neutralization"),
                             decay=base.get("decay", 0), truncation=base.get("truncation", 0.08))
            out.append(Candidate(r["expr"], s, "port", f"port {r['region']} → {region}",
                                 priority=1.0 + (r.get("fitness") or 0), parent_id=r["id"],
                                 dataset_id=r.get("dataset_id"), category=r.get("category")))
            if len(out) >= limit:
                return out
    return out
