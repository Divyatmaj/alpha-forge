"""Claude-powered idea generation and Power Pool descriptions.

Ideas are hypothesis-first: Claude sees one dataset's fields (with BRAIN's descriptions), what
has already been tried in this pyramid and *why it failed*, and the account's pass bars, then
proposes expressions with turnover control built in. Every expression is parsed locally before
it can cost a simulation.
"""

from __future__ import annotations

import logging
import time
from typing import Literal

import anthropic
import keyring
from pydantic import BaseModel, Field

from . import fx
from .gen import Candidate, NEUTRALIZATIONS, settings_for, UNIVERSE
from .store import Store, decode

log = logging.getLogger("alphaforge.llm")
MODEL = "claude-opus-5-5"
KEYRING_SERVICE = "alphaforge"
# $ per million tokens (input, output) — used only for the spend display.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def api_key() -> str | None:
    try:
        return keyring.get_password(KEYRING_SERVICE, "anthropic")
    except keyring.errors.KeyringError:
        return None


def set_api_key(key: str) -> None:
    keyring.set_password(KEYRING_SERVICE, "anthropic", key.strip())


def client() -> anthropic.AsyncAnthropic:
    """Key saved in the Keychain first; otherwise the SDK's own lookup (env var or `ant auth login`)."""
    key = api_key()
    return anthropic.AsyncAnthropic(api_key=key) if key else anthropic.AsyncAnthropic()


class Idea(BaseModel):
    hypothesis: str = Field(description="One sentence: the economic reason this should predict relative returns")
    expression: str = Field(description="FASTEXPR expression using only the listed fields and operators")
    neutralization: Literal["SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"]
    decay: int = Field(description="Simulation decay, 0-20")


class IdeaBatch(BaseModel):
    ideas: list[Idea]


class PowerPoolDescription(BaseModel):
    idea: str
    data: str
    operators: str


SYSTEM = """You are a quantitative researcher writing alphas for WorldQuant BRAIN in the FASTEXPR language.
An alpha is a cross-sectional signal: each day it ranks stocks; BRAIN goes long the high values and short the low ones.

What passes on this account (from its own history):
- Slow, smoothed, peer-relative signals pass; fast raw signals fail on turnover. Build turnover control into every idea
  (ts_mean / ts_decay_linear / ts_rank over 21–252 days, group_rank within subindustry/industry/sector).
- Fitness = Sharpe × sqrt(|returns| / max(turnover, 0.125)). Aim for turnover 5–30%.
- Sparse fields need ts_backfill(field, 21..63) first. Vector fields (type VECTOR) need vec_avg/vec_sum/vec_count first.
- Prefer rank/group_rank over scale (scale concentrates weight).
- Keep each alpha to at most 3 data fields and at most 8 operators (Power Pool limits); grouping keys (sector, industry,
  subindustry, market) don't count as fields.
- Use round windows (5, 10, 21, 63, 126, 252). Every idea must have a one-sentence economic reason.
Only use the fields listed in the prompt plus price/volume basics (close, open, high, low, volume, vwap, returns, adv20, cap).
Write each expression as plain FASTEXPR; multi-line programs with `name = ...;` assignments are allowed."""


async def _parse(model_cls, system: str, prompt: str, store: Store, purpose: str, effort: str = "medium"):
    c = client()
    started = time.time()
    resp = await c.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=model_cls,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    u = resp.usage
    pin, pout = PRICES.get(MODEL, (4.0, 20.0))
    cost = (u.input_tokens * pin + u.output_tokens * pout) / 1e6
    store.conn.execute("INSERT INTO llm_calls(at, model, purpose, input_tokens, output_tokens, cost_usd, ideas) "
                       "VALUES (?,?,?,?,?,?,?)", (started, resp.model, purpose, u.input_tokens, u.output_tokens, cost, None))
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request")
    return resp.parsed_output


def spend_today(store: Store) -> float:
    return store.scalar("SELECT coalesce(sum(cost_usd), 0) FROM llm_calls WHERE at >= ?", (time.time() - 86_400,)) or 0.0


def _context(store: Store, region: str, category: str, dataset_id: str, delay: int = 1) -> str:
    uni = UNIVERSE.get(region, "TOP3000")
    ds = store.one("SELECT name, description FROM datasets WHERE id=? AND region=? AND delay=? AND universe=?",
                   (dataset_id, region, delay, uni))
    fields = store.q("""SELECT id, type, coverage, description FROM fields
                        WHERE dataset_id=? AND region=? AND delay=? AND universe=? AND type IN ('MATRIX','VECTOR')
                        ORDER BY coalesce(coverage,0) DESC LIMIT 60""", (dataset_id, region, delay, uni))
    tried = [decode(r) for r in store.q("""
        SELECT expr, sharpe, fitness, turnover, failed FROM alphas
        WHERE state='done' AND region=? AND dataset_id=? ORDER BY finished_at DESC LIMIT 40""", (region, dataset_id))]
    best = sorted([t for t in tried if t["sharpe"] is not None], key=lambda t: -(t["fitness"] or -9))[:6]
    worst = [t for t in tried if t not in best][:8]
    lines = [f"Region {region}, delay {delay}, universe {uni}. Data category: {category}.",
             f"Dataset {dataset_id}: {ds['name'] if ds else ''} — {(ds['description'] or '')[:400] if ds else ''}",
             "", "Fields (id · type · coverage · description):"]
    for f in fields:
        lines.append(f"- {f['id']} · {f['type']} · {f['coverage'] or 0:.2f} · {(f['description'] or '')[:140]}")
    if best:
        lines += ["", "Best results so far in this dataset (expression → Sharpe / fitness / turnover):"]
        lines += [f"- {t['expr'][:200]} → {t['sharpe']:.2f} / {t['fitness'] or 0:.2f} / {(t['turnover'] or 0):.0%}" for t in best]
    if worst:
        lines += ["", "Recent failures and why (learn from these):"]
        lines += [f"- {t['expr'][:160]} → Sharpe {t['sharpe'] if t['sharpe'] is not None else 'error'}, "
                  f"turnover {(t['turnover'] or 0):.0%}, failed {', '.join(t['failed'] or []) or '—'}" for t in worst]
    return "\n".join(lines)


async def ideas(store: Store, region: str, category: str, dataset_id: str, n: int = 12, delay: int = 1) -> list[Candidate]:
    prompt = (_context(store, region, category, dataset_id, delay) +
              f"\n\nWrite {n} distinct alpha ideas for this dataset. Vary the economic mechanism, not just windows. "
              "Avoid repeating the failures above. Each must be a complete FASTEXPR expression.")
    batch: IdeaBatch = await _parse(IdeaBatch, SYSTEM, prompt, store, f"ideas {region}/{category}", effort="high")
    out: list[Candidate] = []
    for idea in batch.ideas:
        try:
            s = fx.summarize(idea.expression)
        except fx.FxError as e:
            log.info("discarding unparseable idea %r: %s", idea.expression, e)
            continue
        if len(s.fields) > 6:
            continue
        settings = settings_for(region, delay, neutralization=idea.neutralization if idea.neutralization in NEUTRALIZATIONS else "INDUSTRY",
                                decay=max(0, min(20, idea.decay)))
        out.append(Candidate(idea.expression, settings, "llm", idea.hypothesis[:300], priority=0.8,
                             dataset_id=dataset_id, category=category))
    store.conn.execute("UPDATE llm_calls SET ideas=? WHERE id=(SELECT max(id) FROM llm_calls)", (len(out),))
    return out


async def power_pool_description(store: Store, alpha: dict) -> str:
    """BRAIN's required template: three headed parts, the whole at least 100 characters."""
    summary = fx.summarize(alpha["expr"])
    fields = store.q(f"""SELECT DISTINCT id, description FROM fields WHERE region=? AND id IN
                         ({','.join('?' * len(summary.fields))})""", (alpha["region"], *summary.fields)) if summary.fields else []
    prompt = (f"Alpha expression:\n{alpha['expr']}\n\nFields:\n" +
              "\n".join(f"- {f['id']}: {(f['description'] or '')[:200]}" for f in fields) +
              f"\n\nOperators used: {', '.join(summary.operators)}\n\n"
              "Write the three parts of a WorldQuant BRAIN Power Pool description, 2-4 plain sentences each: "
              "idea (the economic hypothesis), data (why these fields capture it), operators (why each transformation).")
    d: PowerPoolDescription = await _parse(PowerPoolDescription, "You write concise, accurate alpha documentation.",
                                           prompt, store, "power pool description", effort="low")
    return format_description(d.idea, d.data, d.operators)


def format_description(idea: str, data: str, operators: str) -> str:
    return f"Idea: {idea.strip()}\nRationale for data used: {data.strip()}\nRationale for operators used: {operators.strip()}"


def fallback_description(alpha: dict) -> str:
    """Used when no Claude key is set: a factual template the person can edit before submitting."""
    s = fx.summarize(alpha["expr"])
    return format_description(
        f"Signal built from {', '.join(s.fields) or 'price data'} ({alpha.get('category') or 'data'} category), "
        f"compared across stocks to predict relative returns.",
        f"{', '.join(s.fields) or 'These fields'} capture information that is not yet fully reflected in prices.",
        f"{', '.join(s.operators)} normalise the raw values, smooth them over time to limit turnover, and compare "
        f"each stock with its peers.")
