"""SQLite storage for prediction history."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT    NOT NULL,
    label            TEXT,
    inputs_json      TEXT    NOT NULL,
    primary_model    TEXT    NOT NULL,
    risk_level       TEXT    NOT NULL,
    probability      REAL    NOT NULL,
    predicted_label  TEXT    NOT NULL,
    lr_probability   REAL    NOT NULL,
    rf_probability   REAL    NOT NULL,
    models_agree     INTEGER NOT NULL
);
"""


def connect(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path) -> None:
    with closing(connect(path)) as conn, conn:
        conn.executescript(SCHEMA)


def save_prediction(path, result: dict, label: str | None = None) -> int:
    with closing(connect(path)) as conn, conn:
        cur = conn.execute(
            """INSERT INTO predictions (created_at, label, inputs_json, primary_model, risk_level,
                   probability, predicted_label, lr_probability, rf_probability, models_agree)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                (label or "").strip()[:80] or None,
                json.dumps(result["inputs"]),
                result["primary_model"],
                result["risk_level"],
                result["probability"],
                result["predicted_label"],
                result["results"]["logistic_regression"]["probability"],
                result["results"]["random_forest"]["probability"],
                int(result["models_agree"]),
            ),
        )
        return int(cur.lastrowid)


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["inputs"] = json.loads(d.pop("inputs_json"))
    d["models_agree"] = bool(d["models_agree"])
    return d


def list_predictions(path, limit: int = 500) -> list[dict]:
    with closing(connect(path)) as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_row(r) for r in rows]


def delete_prediction(path, pred_id: int) -> bool:
    with closing(connect(path)) as conn, conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        return cur.rowcount > 0


def clear_predictions(path) -> int:
    with closing(connect(path)) as conn, conn:
        return conn.execute("DELETE FROM predictions").rowcount


def stats(path) -> dict:
    with closing(connect(path)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        by_level = dict(conn.execute(
            "SELECT risk_level, COUNT(*) FROM predictions GROUP BY risk_level").fetchall())
        agree = conn.execute("SELECT COALESCE(AVG(models_agree), 0) FROM predictions").fetchone()[0]
        avg_p = conn.execute("SELECT COALESCE(AVG(probability), 0) FROM predictions").fetchone()[0]
    return {"total": int(total), "by_level": {k: int(v) for k, v in by_level.items()},
            "agreement_rate": float(agree), "mean_probability": float(avg_p)}
