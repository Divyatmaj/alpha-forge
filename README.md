# Alpha Forge

A research engine for WorldQuant BRAIN that finds, repairs and shortlists alphas across many data categories and regions, so you can submit 3–4 good ones a day. **You approve every submission.**

## How it works

```
 ┌── Generate ──────────────────────────────────────────────────────────────┐
 │ repair   near-misses: decay / smoothing / hump / rank / peer-group fixes │
 │ port     passers re-run in other regions where the same fields exist     │
 │ explore  pyramids you still need (region × data category), chosen by a   │
 │          Thompson-sampling bandit over datasets, templates, neutralization│
 │ evolve   sibling fields, horizons, peer groups of your best alphas       │
 │ Claude   hypothesis-first ideas that learn from why earlier ones failed  │
 └──────────────┬───────────────────────────────────────────────────────────┘
                ▼  deduplicated by canonical expression + settings
 ┌── Simulate ── 8 slots × multi-simulation (10 per batch), daily budget ───┐
                ▼
 ┌── Read results ── pass bars taken from BRAIN's own checks ───────────────┐
 │ PASS / NEAR_TURNOVER / CONCENTRATED / SUB_UNIVERSE / WEAK_RECENT / FLIP  │
 │ Power Pool eligibility from BRAIN's POWER_POOL_CORRELATION check         │
                ▼
 ┌── Vet ── daily-PnL self-correlation vs your submitted book, then /check ─┐
                ▼
 ┌── Shortlist ── fitness, Sharpe margin, out-of-sample, turnover sweet     │
 │   spot, pyramid multiplier and pyramids you still need this quarter      │
                ▼
      You press Submit (Power Pool alphas get a description you can edit)
```

Everything it learns feeds back: bandit statistics come straight from the results table, and Claude sees each dataset's best results and recent failures (with the failed checks) before it writes new ideas.

## Run

```sh
uv run alphaforge import          # one-time: pull history + data catalog from AlphaHarness (read-only)
uv run alphaforge serve           # engine + dashboard at http://127.0.0.1:8765
uv run alphaforge install-agent   # start automatically at login (uninstall-agent to undo)
```

In the dashboard: **Settings → sign in to BRAIN** (the captcha is solved automatically; if BRAIN asks for an identity check, a link appears), and optionally add an **Anthropic API key** for Claude ideas. Credentials live in the macOS Keychain.

**Share the quota wisely:** BRAIN allows about 5,000 simulations a day per account. Alpha Forge defaults to 3,500. If AlphaHarness is still running labs, they draw on the same quota.

## Layout

```
src/alphaforge/
  fx.py        FASTEXPR parser, canonical form, field/operator analysis, safe rewrites
  brain.py     BRAIN API client (ALTCHA sign-in, identity check, async polling, submit)
  results.py   result parsing, diagnosis, search reward, submit score, implausibility filter
  gen.py       repair / explore (bandit) / evolve / port generators, template library
  llm.py       Claude ideas + Power Pool descriptions (structured outputs)
  engine.py    planner, runner, vetting, account sync, shortlist, submit
  importer.py  AlphaHarness import
  web.py       dashboard API; static/index.html is the UI
tests/         unit tests + end-to-end tests against an in-memory fake BRAIN
```

Data: `~/.alphaforge/forge.db` (SQLite). Logs: `~/.alphaforge/logs/`.
