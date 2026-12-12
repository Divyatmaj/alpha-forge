"""Read BRAIN alpha results: stats, checks, pass/fail, near-miss diagnosis, and scores.

Pass bars are taken from BRAIN's own checks (``limit``) rather than hard-coded, because they
differ by account and alpha class (e.g. Sharpe 1.58 for a Regular alpha on this account,
1.0 for a Power Pool alpha).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Checks that don't block a submission at simulation time (informational, or decided later).
SOFT_CHECKS = frozenset({
    "PROD_CORRELATION", "MATCHES_COMPETITION", "MATCHES_PYRAMID", "MATCHES_THEMES", "CLUSTER_TEST",
    "OSMOSIS_ALLOCATION", "POWER_POOL_DESCRIPTION_LENGTH", "POWER_POOL_DESCRIPTION_FORMAT",
    "DATA_DIVERSITY", "SELF_CORRELATION", "POWER_POOL_CORRELATION",
})
TURNOVER_FIXABLE = frozenset({"LOW_FITNESS", "HIGH_TURNOVER"})
POWER_POOL_MAX_OPERATORS = 8
POWER_POOL_MAX_FIELDS = 3
POWER_POOL_MIN_SHARPE = 1.0


@dataclass
class Result:
    sharpe: float | None = None
    fitness: float | None = None
    turnover: float | None = None
    returns: float | None = None
    drawdown: float | None = None
    margin: float | None = None
    train_sharpe: float | None = None
    train_fitness: float | None = None
    test_sharpe: float | None = None
    checks: list[dict] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    pyramids: list[dict] = field(default_factory=list)
    themes: list[dict] = field(default_factory=list)
    self_corr: float | None = None
    prod_corr: float | None = None

    @property
    def passes(self) -> bool:
        return self.sharpe is not None and not self.failed

    def limit(self, name: str) -> float | None:
        for c in self.checks:
            if c.get("name") == name and isinstance(c.get("limit"), (int, float)):
                return float(c["limit"])
        return None

    def columns(self) -> dict[str, Any]:
        return {
            "sharpe": self.sharpe, "fitness": self.fitness, "turnover": self.turnover,
            "returns": self.returns, "drawdown": self.drawdown, "margin": self.margin,
            "train_sharpe": self.train_sharpe, "train_fitness": self.train_fitness,
            "test_sharpe": self.test_sharpe, "checks": self.checks, "failed": self.failed,
            "pyramids": self.pyramids, "themes": self.themes, "passes": int(self.passes),
            "self_corr": self.self_corr, "prod_corr": self.prod_corr,
        }


def _num(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse_checks(checks: list[dict]) -> tuple[list[str], list[dict], list[dict], float | None]:
    failed, pyramids, themes, test = [], [], [], None
    for c in checks or []:
        name, res = c.get("name"), c.get("result")
        if res == "FAIL" and name not in SOFT_CHECKS:
            failed.append(name)
        if name == "MATCHES_PYRAMID":
            pyramids = c.get("pyramids") or []
        elif name == "MATCHES_THEMES":
            themes = c.get("themes") or []
        elif name == "LOW_2Y_SHARPE":
            test = _num(c.get("value"))
    return failed, pyramids, themes, test


def from_alpha(body: dict) -> Result:
    """From GET /alphas/{id}."""
    is_ = body.get("is") or {}
    train = body.get("train") or {}
    test = body.get("test") or {}
    checks = is_.get("checks") or []
    failed, pyr, themes, test_2y = parse_checks(checks)
    return Result(
        sharpe=_num(is_.get("sharpe")), fitness=_num(is_.get("fitness")), turnover=_num(is_.get("turnover")),
        returns=_num(is_.get("returns")), drawdown=_num(is_.get("drawdown")), margin=_num(is_.get("margin")),
        train_sharpe=_num(train.get("sharpe")), train_fitness=_num(train.get("fitness")),
        test_sharpe=_num(test.get("sharpe")) if test else test_2y,
        checks=checks, failed=failed, pyramids=pyr, themes=themes,
        self_corr=_num(is_.get("selfCorrelation")), prod_corr=_num(is_.get("prodCorrelation")),
    )


def apply_check(res: Result, body: dict) -> Result:
    """Merge GET /alphas/{id}/check (adds SELF_CORRELATION / PROD_CORRELATION verdicts)."""
    checks = (body.get("is") or {}).get("checks") or body.get("checks") or []
    if not checks:
        return res
    hard = []
    for c in checks:
        n, r = c.get("name"), c.get("result")
        if n == "SELF_CORRELATION":
            res.self_corr = _num(c.get("value"))
        if n == "PROD_CORRELATION":
            res.prod_corr = _num(c.get("value"))
        if r == "FAIL" and (n not in SOFT_CHECKS or n in ("SELF_CORRELATION", "PROD_CORRELATION")):
            hard.append(n)
    res.checks = checks
    res.failed = hard
    return res


# ---------------------------------------------------------------- diagnosis

@dataclass
class Diagnosis:
    kind: str          # PASS | NEAR_TURNOVER | CONCENTRATED | SUB_UNIVERSE | WEAK_RECENT | FLIP | POWER_POOL | WEAK
    reason: str


def diagnose(r: dict) -> Diagnosis:
    """Classify a finished alpha (a store row) into the repair it needs."""
    sh, fails = r.get("sharpe"), set(r.get("failed") or [])
    if sh is None:
        return Diagnosis("WEAK", "no result")
    sh_bar = _limit(r, "LOW_SHARPE") or 1.25
    if not fails:
        if is_power_pool(r.get("checks")) and sh < sh_bar:
            return Diagnosis("PASS", "passes as a Power Pool alpha (needs a description when submitted)")
        return Diagnosis("PASS", "passes every check")
    if sh <= -0.8 * sh_bar:
        return Diagnosis("FLIP", f"Sharpe {sh:.2f}: the signal works upside down — negate it")
    if sh >= 0.85 * sh_bar:
        rest = fails - TURNOVER_FIXABLE - {"LOW_SHARPE", "LOW_2Y_SHARPE"}
        if fails & TURNOVER_FIXABLE and not rest:
            return Diagnosis("NEAR_TURNOVER", f"strong Sharpe {sh:.2f} but trades too much "
                             f"({_pct(r.get('turnover'))}) — slow it down with decay/smoothing")
        if "CONCENTRATED_WEIGHT" in fails:
            return Diagnosis("CONCENTRATED", "weight piles into a few names — rank/winsorize/truncate")
        if "LOW_SUB_UNIVERSE_SHARPE" in fails:
            return Diagnosis("SUB_UNIVERSE", "edge lives in small names — compare within peers, finer neutralization")
        if fails <= {"LOW_2Y_SHARPE"} | TURNOVER_FIXABLE:
            return Diagnosis("WEAK_RECENT", "fades in the last two years — try longer windows / a different neutralization")
    if is_power_pool(r.get("checks")) and sh >= 0.85 * POWER_POOL_MIN_SHARPE:
        return Diagnosis("NEAR_POWER_POOL", f"Power Pool eligible, Sharpe {sh:.2f} — needs a small push past 1.0")
    return Diagnosis("WEAK", f"Sharpe {sh:.2f} is far from the bar {sh_bar:.2f}")


def is_power_pool(checks: list[dict] | None) -> bool:
    """BRAIN marks Power Pool eligibility by including this check (exact name)."""
    return any(isinstance(c, dict) and str(c.get("name", "")).upper() == "POWER_POOL_CORRELATION"
               for c in checks or [])


def power_pool_eligible(r: dict) -> bool:
    """Eligible and clean: BRAIN offered the Power Pool route and nothing hard failed.

    For eligible alphas BRAIN reports LOW_SHARPE/LOW_FITNESS as warnings, so ``failed`` is
    already empty when the Power Pool bar (Sharpe ≥ 1.0) is met.
    """
    return is_power_pool(r.get("checks")) and not (r.get("failed") or []) and (r.get("sharpe") or 0) >= POWER_POOL_MIN_SHARPE


def _limit(r: dict, name: str) -> float | None:
    for c in r.get("checks") or []:
        if isinstance(c, dict) and c.get("name") == name and isinstance(c.get("limit"), (int, float)):
            return float(c["limit"])
    return None


def _pct(x: float | None) -> str:
    return "?" if x is None else f"{x * 100:.0f}%"


# ---------------------------------------------------------------- scores

def implausible(r: dict) -> str | None:
    """Results that can't be real (data glitches, look-ahead): never shortlist them."""
    sh, fit, ret, test = r.get("sharpe"), r.get("fitness"), r.get("returns"), r.get("test_sharpe")
    if sh is not None and abs(sh) > 5:
        return f"Sharpe {sh:.2f} is implausibly high"
    if fit is not None and fit > 6:
        return f"fitness {fit:.2f} is implausibly high"
    if ret is not None and abs(ret) > 1.0:
        return f"returns {ret:.0%} a year is implausible"
    if test is not None and test == 0 and (sh or 0) > 2:
        return "no trading in the last two years"
    return None


def search_reward(r: dict) -> float:
    """Reward for the bandit/search: fitness-first, continuous turnover penalty.

    A step penalty can't tell 45% turnover from 90%; this one gives the search a gradient
    toward slower signals, which is what turns high-Sharpe ideas into passing ones.
    """
    sh, fit, to = r.get("sharpe"), r.get("fitness"), r.get("turnover")
    if sh is None or fit is None:
        return -1.0
    if implausible(r):
        return -1.0
    score = 0.6 * fit + 0.4 * sh / 1.6
    if to is not None:
        score -= 1.5 * max(0.0, to - 0.35) + 3.0 * max(0.0, 0.01 - to)
    fails = set(r.get("failed") or [])
    score -= 0.4 * len(fails & {"CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE_SHARPE"})
    if r.get("test_sharpe") is not None and r.get("sharpe"):
        score -= 0.5 * max(0.0, 0.5 - r["test_sharpe"] / max(r["sharpe"], 0.1))
    return score


def submit_score(r: dict, pyramid_counts: dict[str, int] | None = None) -> float:
    """Rank passing alphas for the daily shortlist.

    Values: fitness and Sharpe margin above the bar, out-of-sample holding up, turnover in the
    5–30% sweet spot, pyramid multiplier, and above all opening a pyramid you haven't filled
    yet this quarter (that's what moves Genius level fastest).
    """
    sh, fit, to = r.get("sharpe") or 0, r.get("fitness") or 0, r.get("turnover") or 0
    bar = _limit(r, "LOW_SHARPE") or 1.25
    score = 1.0 * fit + 0.8 * (sh - bar)
    if r.get("test_sharpe") is not None and sh > 0:
        score += 0.5 * min(1.0, r["test_sharpe"] / sh)
    if 0.05 <= to <= 0.30:
        score += 0.3
    elif to > 0.5:
        score -= 0.3
    pyr = r.get("pyramids") or []
    if pyr:
        score += 0.4 * max((p.get("multiplier") or 1) for p in pyr) - 0.4
        if pyramid_counts is not None:
            # Strongly prefer pyramids that still need alphas this quarter (3 completes one).
            need = [max(0, 3 - pyramid_counts.get(p.get("name", ""), 0)) for p in pyr]
            score += 0.6 * max(need)
    themes = r.get("themes") or []
    if themes:
        score += 0.2 * (max((t.get("multiplier") or 1) for t in themes) - 1)
    if r.get("self_corr") is not None:
        score -= 1.0 * max(0.0, r["self_corr"] - 0.5)
    return score
