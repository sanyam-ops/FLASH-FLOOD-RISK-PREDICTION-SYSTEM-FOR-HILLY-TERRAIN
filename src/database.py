"""SQLite persistence for prediction history."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT    NOT NULL,
    site_name        TEXT,
    inputs_json      TEXT    NOT NULL,
    risk_level       TEXT    NOT NULL,
    probabilities_json TEXT  NOT NULL,
    flood_probability REAL   NOT NULL,
    runoff_mm        REAL,
    model_name       TEXT    NOT NULL,
    top_factors_json TEXT,
    explanation      TEXT
);
CREATE INDEX IF NOT EXISTS idx_pred_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_pred_risk ON predictions(risk_level);
"""


class PredictionStore:
    def __init__(self, path):
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(self, *, inputs, risk_level, probabilities, flood_probability, runoff_mm, model_name,
            top_factors, explanation, site_name=None):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO predictions (created_at, site_name, inputs_json, risk_level, probabilities_json,"
                " flood_probability, runoff_mm, model_name, top_factors_json, explanation)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (now, site_name, json.dumps(inputs), risk_level, json.dumps(probabilities), float(flood_probability),
                 None if runoff_mm is None else float(runoff_mm), model_name, json.dumps(top_factors), explanation))
            return cur.lastrowid

    @staticmethod
    def _row(r):
        d = dict(r)
        d["inputs"] = json.loads(d.pop("inputs_json"))
        d["probabilities"] = json.loads(d.pop("probabilities_json"))
        d["top_factors"] = json.loads(d.pop("top_factors_json") or "[]")
        return d

    def list(self, limit=50, offset=0, risk_level=None):
        q, args = "SELECT * FROM predictions", []
        if risk_level:
            q += " WHERE risk_level = ?"
            args.append(risk_level)
        q += " ORDER BY id DESC LIMIT ? OFFSET ?"
        args += [int(limit), int(offset)]
        with self._conn() as c:
            rows = [self._row(r) for r in c.execute(q, args)]
            total = c.execute("SELECT COUNT(*) FROM predictions" + (" WHERE risk_level = ?" if risk_level else ""),
                              [risk_level] if risk_level else []).fetchone()[0]
        return rows, total

    def all(self):
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM predictions ORDER BY id")]

    def get(self, pid):
        with self._conn() as c:
            r = c.execute("SELECT * FROM predictions WHERE id = ?", (pid,)).fetchone()
        return self._row(r) if r else None

    def delete(self, pid):
        with self._conn() as c:
            return c.execute("DELETE FROM predictions WHERE id = ?", (pid,)).rowcount

    def clear(self):
        with self._conn() as c:
            return c.execute("DELETE FROM predictions").rowcount

    def stats(self):
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            by_risk = {r[0]: r[1] for r in c.execute(
                "SELECT risk_level, COUNT(*) FROM predictions GROUP BY risk_level")}
            by_day = [{"day": r[0], "count": r[1], "avg_flood_probability": round(r[2], 4)} for r in c.execute(
                "SELECT substr(created_at,1,10) d, COUNT(*), AVG(flood_probability) FROM predictions "
                "GROUP BY d ORDER BY d")]
            agg = c.execute("SELECT AVG(flood_probability), MAX(flood_probability), AVG(runoff_mm) "
                            "FROM predictions").fetchone()
            factors = {}
            for (tf,) in c.execute("SELECT top_factors_json FROM predictions"):
                for f in json.loads(tf or "[]")[:3]:
                    factors[f] = factors.get(f, 0) + 1
        return {"total": total, "by_risk": by_risk, "by_day": by_day,
                "avg_flood_probability": None if agg[0] is None else round(agg[0], 4),
                "max_flood_probability": None if agg[1] is None else round(agg[1], 4),
                "avg_runoff_mm": None if agg[2] is None else round(agg[2], 2),
                "top_factor_counts": dict(sorted(factors.items(), key=lambda t: -t[1]))}
