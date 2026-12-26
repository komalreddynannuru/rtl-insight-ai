"""Lightweight SQLite analysis history store.

Privacy & minimization guarantee:
- Does NOT store raw uploaded RTL source code.
- Stores sanitized filename, SHA-256 fingerprint, timestamps, model/dataset
  versions, summary metrics, and predictions only.
- Supports deleting individual records or clearing all history.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = ROOT / "experiments" / "analysis_history.db"


class AnalysisHistoryStore:
    """SQLite-backed local storage for RTL Insight AI analysis records."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    design_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    parse_status TEXT NOT NULL,
                    defect_model_version TEXT,
                    synth_model_version TEXT,
                    quality_category TEXT,
                    checklist_index INTEGER,
                    review_priority TEXT,
                    summary_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_analysis(
        self,
        design_id: str,
        sha256: str,
        parse_status: str,
        defect_result: dict[str, Any] | None = None,
        synthesis_result: dict[str, Any] | None = None,
        quality_result: dict[str, Any] | None = None,
        features_summary: dict[str, Any] | None = None,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        # Strip any large/raw source fields defensively
        payload = {
            "design_id": design_id,
            "sha256": sha256,
            "timestamp_utc": ts,
            "parse_status": parse_status,
            "features_summary": features_summary or {},
            "defect_summary": {
                "status": defect_result.get("status") if defect_result else "not_run",
                "model_version": defect_result.get("model_version") if defect_result else None,
                "dataset": defect_result.get("dataset") if defect_result else None,
                "binary_label": (defect_result.get("binary_prediction") or {}).get("label") if defect_result else None,
                "fault_family": (defect_result.get("fault_family_prediction") or {}).get("predicted_family") if defect_result else None,
                "ood_status": ((defect_result.get("binary_prediction") or {}).get("ood") or {}).get("ood_status") if defect_result else None,
            },
            "synthesis_summary": {
                "status": synthesis_result.get("status") if synthesis_result else "not_run",
                "model_version": synthesis_result.get("model_version") if synthesis_result else None,
                "dataset": synthesis_result.get("dataset") if synthesis_result else None,
                "ood_status": (synthesis_result.get("ood") or {}).get("ood_status") if synthesis_result else None,
                "predictions": {
                    k: {"value": v.get("predicted_value"), "unit": v.get("unit")}
                    for k, v in (synthesis_result.get("predictions") or {}).items()
                }
                if synthesis_result
                else {},
            },
            "quality_summary": {
                "overall_category": quality_result.get("overall_category") if quality_result else None,
                "checklist_index": quality_result.get("transparent_checklist_index") if quality_result else None,
                "review_priority": ((quality_result.get("risk_analysis") or {}).get("review_priority")) if quality_result else None,
            },
        }
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO analyses (
                    design_id, sha256, timestamp_utc, parse_status,
                    defect_model_version, synth_model_version,
                    quality_category, checklist_index, review_priority, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    design_id,
                    sha256,
                    ts,
                    parse_status,
                    payload["defect_summary"]["model_version"],
                    payload["synthesis_summary"]["model_version"],
                    payload["quality_summary"]["overall_category"],
                    payload["quality_summary"]["checklist_index"],
                    payload["quality_summary"]["review_priority"],
                    json.dumps(payload),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_analyses(self, limit: int = 100) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("summary_json"))
            out.append(d)
        return out

    def get_analysis(self, record_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["summary"] = json.loads(d.pop("summary_json"))
        return d

    def delete_analysis(self, record_id: int) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM analyses WHERE id = ?", (record_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_all(self) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM analyses")
            conn.commit()
            return cur.rowcount
