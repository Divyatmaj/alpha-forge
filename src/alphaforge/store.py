"""SQLite store: every candidate alpha, its simulation result and lineage, the data catalog,
bandit statistics and an event log. One file at ~/.alphaforge/forge.db (WAL mode)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

HOME = Path(os.environ.get("ALPHAFORGE_HOME", Path.home() / ".alphaforge"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS alphas (
    id              INTEGER PRIMARY KEY,
    fp              TEXT UNIQUE NOT NULL,           -- fingerprint(expression, settings)
    expr            TEXT NOT NULL,
    settings        TEXT NOT NULL,                  -- JSON, BRAIN wire format
    region          TEXT, universe TEXT, delay INTEGER, decay INTEGER,
    neutralization  TEXT, truncation REAL,
    source          TEXT NOT NULL,                  -- import|repair|template|explore|evolve|llm|port|manual
    recipe          TEXT,                           -- what produced it, human readable
    template_id     TEXT,
    parent_id       INTEGER REFERENCES alphas(id),
    dataset_id      TEXT, category TEXT,
    fields          TEXT,                           -- JSON list
    priority        REAL DEFAULT 0,
    state           TEXT NOT NULL DEFAULT 'queued', -- queued|running|done|error|skipped
    created_at      REAL NOT NULL,
    started_at      REAL, finished_at REAL,
    brain_id        TEXT,                           -- BRAIN alpha id
    error           TEXT,
    sharpe REAL, fitness REAL, turnover REAL, returns REAL, drawdown REAL, margin REAL,
    train_sharpe REAL, train_fitness REAL, test_sharpe REAL,
    checks          TEXT,                           -- JSON list of BRAIN checks
    failed          TEXT,                           -- JSON list of failed check names
    pyramids        TEXT, themes TEXT,              -- JSON from MATCHES_PYRAMID / MATCHES_THEMES
    passes          INTEGER,                        -- 1 if no hard check failed
    self_corr REAL, prod_corr REAL,
    status          TEXT DEFAULT 'UNSUBMITTED',     -- UNSUBMITTED|SUBMITTING|ACTIVE|REJECTED
    submitted_at    REAL,
    note            TEXT
);
CREATE INDEX IF NOT EXISTS alphas_state ON alphas(state, priority DESC);
CREATE INDEX IF NOT EXISTS alphas_passes ON alphas(passes, status);
CREATE INDEX IF NOT EXISTS alphas_parent ON alphas(parent_id);
CREATE INDEX IF NOT EXISTS alphas_dataset ON alphas(dataset_id);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT, region TEXT, delay INTEGER, universe TEXT,
    name TEXT, category TEXT, subcategory TEXT, description TEXT,
    coverage REAL, value_score REAL, field_count INTEGER, alpha_count INTEGER, user_count INTEGER,
    PRIMARY KEY (id, region, delay, universe)
);
CREATE TABLE IF NOT EXISTS fields (
    id TEXT, region TEXT, delay INTEGER, universe TEXT,
    dataset_id TEXT, category TEXT, type TEXT, description TEXT,
    coverage REAL, alpha_count INTEGER, user_count INTEGER,
    PRIMARY KEY (id, region, delay, universe)
);
CREATE INDEX IF NOT EXISTS fields_dataset ON fields(dataset_id, region, delay);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL, message TEXT NOT NULL, data TEXT
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY, at REAL, model TEXT, purpose TEXT,
    input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, ideas INTEGER
);
CREATE TABLE IF NOT EXISTS pnl (
    alpha_id INTEGER PRIMARY KEY REFERENCES alphas(id),
    dates TEXT NOT NULL, values_ TEXT NOT NULL     -- JSON arrays: daily PnL (not cumulative)
);
"""

# Columns that sit directly on alphas (everything else in a result goes to JSON).
ALPHA_COLUMNS = {
    "expr", "settings", "region", "universe", "delay", "decay", "neutralization", "truncation",
    "source", "recipe", "template_id", "parent_id", "dataset_id", "category", "fields", "priority",
    "state", "created_at", "started_at", "finished_at", "brain_id", "error", "sharpe", "fitness",
    "turnover", "returns", "drawdown", "margin", "train_sharpe", "train_fitness", "test_sharpe",
    "checks", "failed", "pyramids", "themes", "passes", "self_corr", "prod_corr", "status",
    "submitted_at", "note", "fp",
}
JSON_COLUMNS = {"settings", "fields", "checks", "failed", "pyramids", "themes"}


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else HOME / "forge.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.conn.executescript(SCHEMA)

    # -- connections (one per thread; SQLite is happiest that way)
    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
        return c

    @contextmanager
    def tx(self):
        c = self.conn
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def q(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchall()

    def one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        r = self.one(sql, params)
        return r[0] if r else None

    # -- alphas
    @staticmethod
    def _encode(values: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in values.items():
            if k not in ALPHA_COLUMNS:
                raise KeyError(f"unknown alpha column {k}")
            out[k] = json.dumps(v) if k in JSON_COLUMNS and v is not None and not isinstance(v, str) else v
        return out

    def insert_alpha(self, values: dict[str, Any]) -> int | None:
        """Insert unless the fingerprint already exists. Returns the new id, or None for a duplicate."""
        values = self._encode({"created_at": time.time(), **values})
        cols = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        cur = self.conn.execute(f"INSERT OR IGNORE INTO alphas ({cols}) VALUES ({marks})", tuple(values.values()))
        return cur.lastrowid if cur.rowcount else None

    def update_alpha(self, alpha_id: int, **values: Any) -> None:
        values = self._encode(values)
        sets = ", ".join(f"{k} = ?" for k in values)
        self.conn.execute(f"UPDATE alphas SET {sets} WHERE id = ?", (*values.values(), alpha_id))

    def alpha(self, alpha_id: int) -> dict[str, Any] | None:
        r = self.one("SELECT * FROM alphas WHERE id = ?", (alpha_id,))
        return decode(r) if r else None

    def exists(self, fp: str) -> bool:
        return self.one("SELECT 1 FROM alphas WHERE fp = ?", (fp,)) is not None

    # -- key/value
    def get(self, key: str, default: Any = None) -> Any:
        r = self.one("SELECT value FROM kv WHERE key = ?", (key,))
        return json.loads(r[0]) if r else default

    def put(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO kv(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, json.dumps(value), time.time()))

    # -- events
    def event(self, kind: str, message: str, **data: Any) -> None:
        self.conn.execute("INSERT INTO events(at, kind, message, data) VALUES (?, ?, ?, ?)",
                          (time.time(), kind, message, json.dumps(data) if data else None))


def decode(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in JSON_COLUMNS:
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except (TypeError, ValueError):
                pass
    return d
