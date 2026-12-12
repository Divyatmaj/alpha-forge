"""One-way import from AlphaHarness (read-only): alphas with results, the data catalog,
and daily PnL for submitted alphas (needed for self-correlation checks).

AlphaHarness keeps a lock on its DuckDB file while running, so we copy it to a temp
snapshot first. Nothing in ~/.alpha-harness is ever modified.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable

from . import fx
from .results import parse_checks
from .store import Store

HARNESS = Path.home() / ".alpha-harness"

SETTING_KEYS = {"neutralization": "neutralization", "decay": "decay", "truncation": "truncation",
                "pasteurization": "pasteurization", "nan_handling": "nanHandling",
                "max_trade": "maxTrade"}


def _snapshot() -> Path:
    src = HARNESS / "catalog.duckdb"
    if not src.exists():
        raise FileNotFoundError(f"No AlphaHarness catalog at {src}")
    tmp = Path(tempfile.mkdtemp(prefix="alphaforge-import-"))
    shutil.copy2(src, tmp / "catalog.duckdb")
    wal = src.with_suffix(".duckdb.wal")
    if wal.exists():
        shutil.copy2(wal, tmp / "catalog.duckdb.wal")
    return tmp / "catalog.duckdb"


def import_harness(store: Store, progress: Callable[[str], None] = print) -> dict[str, int]:
    import duckdb  # imported lazily: only the importer needs it

    snap = _snapshot()
    con = duckdb.connect(str(snap), read_only=True)
    stats = {"datasets": 0, "fields": 0, "alphas": 0, "duplicates": 0, "pnl": 0}
    try:
        # -- datasets
        rows = con.execute("""SELECT dataset_id, region, delay, universe, name, category_name,
                              subcategory_name, description, coverage, value_score, field_count,
                              alpha_count, user_count FROM data_set""").fetchall()
        with store.tx() as c:
            c.executemany("INSERT OR REPLACE INTO datasets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        stats["datasets"] = len(rows)
        progress(f"datasets: {len(rows)}")

        # -- fields (streamed; there are about a million)
        cur = con.execute("""SELECT field_id, region, delay, universe, dataset_id, category_name,
                             field_type, description, coverage, alpha_count, user_count FROM data_field""")
        while batch := cur.fetchmany(50_000):
            with store.tx() as c:
                c.executemany("INSERT OR REPLACE INTO fields VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
            stats["fields"] += len(batch)
        progress(f"fields: {stats['fields']}")

        field_dataset = {}
        for fid, region, delay, ds, cat in con.execute(
                "SELECT field_id, region, delay, dataset_id, category_name FROM data_field").fetchall():
            field_dataset.setdefault((fid, region, delay), (ds, cat))

        # -- alphas
        cols = ["alpha_id", "expression", "region", "delay", "universe", "neutralization", "decay",
                "truncation", "pasteurization", "nan_handling", "max_trade", "sharpe", "fitness",
                "turnover", "returns", "drawdown", "margin", "train_sharpe", "train_fitness",
                "test_sharpe", "checks", "status", "date_created", "date_submitted",
                "self_correlation", "prod_correlation"]
        cur = con.execute(f"SELECT {', '.join(cols)} FROM alpha WHERE expression IS NOT NULL ORDER BY date_created")
        brain_to_local: dict[str, int] = {}
        while batch := cur.fetchmany(5_000):
            with store.tx():
                for raw in batch:
                    a = dict(zip(cols, raw))
                    settings = {"instrumentType": "EQUITY", "region": a["region"], "universe": a["universe"],
                                "delay": a["delay"], "language": "FASTEXPR", "visualization": False,
                                "unitHandling": "VERIFY", "testPeriod": "P2Y0M0D"}
                    for k, wire in SETTING_KEYS.items():
                        if a.get(k) is not None:
                            settings[wire] = a[k]
                    checks = json.loads(a["checks"]) if isinstance(a["checks"], str) else (a["checks"] or [])
                    failed, pyramids, themes, test2y = parse_checks(checks)
                    try:
                        summary = fx.summarize(a["expression"])
                        fields = summary.fields
                    except fx.FxError:
                        fields = []
                    ds, cat = next((field_dataset[(f, a["region"], a["delay"])] for f in fields
                                    if (f, a["region"], a["delay"]) in field_dataset), (None, None))
                    submitted = a["status"] == "ACTIVE"
                    values = {
                        "fp": fx.fingerprint(a["expression"], settings), "expr": a["expression"],
                        "settings": settings, "region": a["region"], "universe": a["universe"],
                        "delay": a["delay"], "decay": a["decay"], "neutralization": a["neutralization"],
                        "truncation": a["truncation"], "source": "import", "recipe": "AlphaHarness history",
                        "dataset_id": ds, "category": cat, "fields": fields, "state": "done",
                        "brain_id": a["alpha_id"], "sharpe": a["sharpe"], "fitness": a["fitness"],
                        "turnover": a["turnover"], "returns": a["returns"], "drawdown": a["drawdown"],
                        "margin": a["margin"], "train_sharpe": a["train_sharpe"],
                        "train_fitness": a["train_fitness"],
                        "test_sharpe": a["test_sharpe"] if a["test_sharpe"] is not None else test2y,
                        "checks": checks, "failed": failed, "pyramids": pyramids, "themes": themes,
                        "passes": int(a["sharpe"] is not None and not failed),
                        "self_corr": a["self_correlation"], "prod_corr": a["prod_correlation"],
                        "status": "ACTIVE" if submitted else "UNSUBMITTED",
                        "submitted_at": a["date_submitted"].timestamp() if submitted and a["date_submitted"] else None,
                        "created_at": a["date_created"].timestamp() if a["date_created"] else time.time(),
                        "finished_at": a["date_created"].timestamp() if a["date_created"] else None,
                    }
                    new_id = store.insert_alpha(values)
                    if new_id:
                        stats["alphas"] += 1
                        brain_to_local[a["alpha_id"]] = new_id
                    else:
                        stats["duplicates"] += 1
                        if submitted:  # the same idea was simulated twice; keep the submitted copy's identity
                            store.conn.execute(
                                "UPDATE alphas SET status='ACTIVE', submitted_at=?, brain_id=? WHERE fp=?",
                                (values["submitted_at"], a["alpha_id"], values["fp"]))
                            brain_to_local[a["alpha_id"]] = store.scalar("SELECT id FROM alphas WHERE fp=?", (values["fp"],))
            progress(f"alphas: {stats['alphas']} (+{stats['duplicates']} duplicates)")

        # -- daily PnL for every alpha we have it for (self-correlation needs it)
        pnl_rows = con.execute("SELECT alpha_id, date, pnl FROM alpha_pnl ORDER BY alpha_id, date").fetchall()
        series: dict[str, tuple[list, list]] = {}
        for aid, d, v in pnl_rows:
            s = series.setdefault(aid, ([], []))
            s[0].append(str(d))
            s[1].append(float(v or 0))
        with store.tx() as c:
            for aid, (dates, vals) in series.items():
                local = brain_to_local.get(aid) or store.scalar("SELECT id FROM alphas WHERE brain_id = ?", (aid,))
                if local:
                    c.execute("INSERT OR REPLACE INTO pnl(alpha_id, dates, values_) VALUES (?, ?, ?)",
                              (local, json.dumps(dates), json.dumps(vals)))
                    stats["pnl"] += 1
        progress(f"pnl series: {stats['pnl']}")
        store.event("import", f"Imported {stats['alphas']} alphas, {stats['datasets']} datasets, "
                              f"{stats['fields']} fields from AlphaHarness", **stats)
        store.put("import.harness", {"at": time.time(), **stats})
    finally:
        con.close()
        shutil.rmtree(snap.parent, ignore_errors=True)
    return stats
