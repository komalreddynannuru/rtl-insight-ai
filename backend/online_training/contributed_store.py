"""Data-quality-gated storage for user-contributed labeled RTL training samples.

Enforces strict separation between Engine 1 (Defect Detection) and Engine 2
(Pre-Synthesis PPA Prediction), prevents syntax-error / duplicate / test-split
leakage, and never stores raw RTL source text on disk.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.defect_detection.config import FAULT_FAMILY_MAP
from backend.feature_extraction import FEATURE_COLUMNS, validate_feature_vector
from backend.rtl_parser import parse_rtl_source, validate_uploaded_bytes
from backend.synthesis_prediction.config import METREX_PROCESSED_CSV, VERIFIED_TARGETS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRIB_DB = ROOT / "datasets" / "contributed" / "contributed_samples.sqlite"
ALLOWED_FAULT_FAMILIES = sorted(set(FAULT_FAMILY_MAP.values()))


def _load_heldout_eval_hashes() -> dict[str, set[str]]:
    """Load normalized_sha256 hashes of held-out val/test designs when CSVs exist locally."""
    out: dict[str, set[str]] = {"engine2_eval": set()}
    try:
        if METREX_PROCESSED_CSV.exists():
            df = pd.read_csv(METREX_PROCESSED_CSV, usecols=["split", "normalized_sha256"])
            eval_df = df[df["split"].isin(["val", "test"])]
            out["engine2_eval"] = set(eval_df["normalized_sha256"].astype(str))
    except Exception:
        pass
    return out


class ContributedDatasetStore:
    """SQLite-backed staging & audit queue for verified uploaded training designs."""

    def __init__(self, db_path: str | Path = DEFAULT_CONTRIB_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS engine1_contributions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    submitted_at_utc TEXT NOT NULL,
                    design_name TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    normalized_sha256 TEXT NOT NULL,
                    parse_status TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    defect_label INTEGER,
                    fault_family TEXT,
                    verification_source TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    rejection_reason TEXT,
                    trained_flag INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS engine2_contributions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    submitted_at_utc TEXT NOT NULL,
                    design_name TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    normalized_sha256 TEXT NOT NULL,
                    parse_status TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    cell_count REAL,
                    area_um2 REAL,
                    delay_ns REAL,
                    static_power_nw REAL,
                    technology_tag TEXT NOT NULL,
                    verification_source TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    rejection_reason TEXT,
                    trained_flag INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.commit()

    @staticmethod
    def parse_rtl_for_training(rtl_bytes: bytes, filename: str) -> tuple[bool, dict[str, Any], list[str]]:
        """Validate upload bytes and parse structural features safely."""
        val = validate_uploaded_bytes(rtl_bytes, filename)
        if not val.is_valid:
            return False, {}, val.errors

        pr = parse_rtl_source(val.text, source_name=val.sanitized_filename, file_size_bytes=val.size_bytes)
        pr.sha256 = val.sha256
        feat_ok, feat_errs = validate_feature_vector(pr.features)
        if not feat_ok:
            return False, {"parse_result": pr.to_dict()}, feat_errs
        return True, {"parse_result": pr.to_dict(), "validation": val.to_summary_dict()}, []

    def add_engine2_sample(
        self,
        *,
        design_name: str,
        parse_dict: dict[str, Any],
        targets: dict[str, float | None],
        verification_source: str = "User-Verified Yosys / Sky130 Pre-Synthesis Run",
        technology_tag: str = "sky130_yosys_presynth",
        strict_heldout_guard: bool = True,
    ) -> dict[str, Any]:
        """Audit and stage one uploaded design for Engine 2 incremental training."""
        parse_status = str(parse_dict.get("parse_status", "unknown"))
        sha256 = str(parse_dict.get("sha256") or "")
        norm_sha = str(parse_dict.get("normalized_sha256") or sha256)
        features = dict(parse_dict.get("features") or {})

        # Clean target inputs
        clean_targets: dict[str, float | None] = {}
        invalid_target_msgs: list[str] = []
        provided_count = 0
        for t in VERIFIED_TARGETS:
            raw_v = targets.get(t)
            if raw_v is None or raw_v == "":
                clean_targets[t] = None
                continue
            try:
                val_f = float(raw_v)
            except (TypeError, ValueError):
                invalid_target_msgs.append(f"{t} must be numeric")
                clean_targets[t] = None
                continue
            if not math.isfinite(val_f) or val_f <= 0.0:
                invalid_target_msgs.append(f"{t} must be finite and > 0 (got {raw_v})")
                clean_targets[t] = None
            else:
                clean_targets[t] = round(val_f, 6)
                provided_count += 1

        feat_ok, feat_errs = validate_feature_vector(features)

        validation_status = "Validated"
        rejection_reason = ""
        if parse_status in {"syntax_error", "empty_or_unreadable"}:
            validation_status = "Excluded"
            rejection_reason = f"parse_failed ({parse_status}): fix RTL syntax before training"
        elif not feat_ok:
            validation_status = "Excluded"
            rejection_reason = f"invalid_features: {'; '.join(feat_errs)}"
        elif invalid_target_msgs:
            validation_status = "Excluded"
            rejection_reason = "; ".join(invalid_target_msgs)
        elif provided_count == 0:
            validation_status = "Excluded"
            rejection_reason = "no_valid_positive_targets_provided"
        else:
            # Duplicate check in existing Validated queue
            with closing(self._connect()) as conn:
                dup = conn.execute(
                    "SELECT id, design_name FROM engine2_contributions "
                    "WHERE normalized_sha256 = ? AND validation_status = 'Validated' LIMIT 1",
                    (norm_sha,),
                ).fetchone()
            if dup is not None:
                validation_status = "Excluded"
                rejection_reason = f"duplicate_normalized_rtl (matches queued #{dup['id']} {dup['design_name']})"
            elif strict_heldout_guard:
                held = _load_heldout_eval_hashes()["engine2_eval"]
                if norm_sha in held:
                    validation_status = "Excluded"
                    rejection_reason = "leakage_guard: matches held-out MetRex val/test split"

        ts = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO engine2_contributions (
                    submitted_at_utc, design_name, sha256, normalized_sha256, parse_status,
                    features_json, cell_count, area_um2, delay_ns, static_power_nw,
                    technology_tag, verification_source, validation_status, rejection_reason, trained_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    ts,
                    design_name,
                    sha256,
                    norm_sha,
                    parse_status,
                    json.dumps({c: float(features.get(c, 0.0)) for c in FEATURE_COLUMNS}),
                    clean_targets.get("cell_count"),
                    clean_targets.get("area_um2"),
                    clean_targets.get("delay_ns"),
                    clean_targets.get("static_power_nw"),
                    technology_tag,
                    verification_source,
                    validation_status,
                    rejection_reason,
                ),
            )
            row_id = int(cur.lastrowid)
            conn.commit()

        return {
            "id": row_id,
            "engine": "synthesis_prediction",
            "design_name": design_name,
            "validation_status": validation_status,
            "rejection_reason": rejection_reason,
            "targets": clean_targets,
        }

    def add_engine1_sample(
        self,
        *,
        design_name: str,
        parse_dict: dict[str, Any],
        defect_label: int,
        fault_family: str | None = None,
        verification_source: str = "User-Verified Simulation / Lint / Formal Check",
    ) -> dict[str, Any]:
        """Audit and stage one uploaded design for Engine 1 incremental training."""
        parse_status = str(parse_dict.get("parse_status", "unknown"))
        sha256 = str(parse_dict.get("sha256") or "")
        norm_sha = str(parse_dict.get("normalized_sha256") or sha256)
        features = dict(parse_dict.get("features") or {})
        feat_ok, feat_errs = validate_feature_vector(features)

        fam_clean = str(fault_family).strip() if fault_family else None
        if defect_label == 0:
            fam_clean = None

        validation_status = "Validated"
        rejection_reason = ""
        if parse_status in {"syntax_error", "empty_or_unreadable"}:
            validation_status = "Excluded"
            rejection_reason = f"parse_failed ({parse_status}): syntax errors are not defect labels"
        elif not feat_ok:
            validation_status = "Excluded"
            rejection_reason = f"invalid_features: {'; '.join(feat_errs)}"
        elif defect_label not in (0, 1):
            validation_status = "Excluded"
            rejection_reason = f"invalid defect_label={defect_label} (must be 0 or 1)"
        elif fam_clean is not None and fam_clean not in ALLOWED_FAULT_FAMILIES:
            validation_status = "Excluded"
            rejection_reason = f"unsupported fault_family={fam_clean}"
        else:
            with closing(self._connect()) as conn:
                dup = conn.execute(
                    "SELECT id, design_name, defect_label FROM engine1_contributions "
                    "WHERE normalized_sha256 = ? AND validation_status = 'Validated' LIMIT 1",
                    (norm_sha,),
                ).fetchone()
            if dup is not None:
                validation_status = "Excluded"
                rejection_reason = f"duplicate_normalized_rtl (matches queued #{dup['id']} {dup['design_name']})"

        ts = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO engine1_contributions (
                    submitted_at_utc, design_name, sha256, normalized_sha256, parse_status,
                    features_json, defect_label, fault_family, verification_source,
                    validation_status, rejection_reason, trained_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    ts,
                    design_name,
                    sha256,
                    norm_sha,
                    parse_status,
                    json.dumps({c: float(features.get(c, 0.0)) for c in FEATURE_COLUMNS}),
                    int(defect_label) if defect_label in (0, 1) else None,
                    fam_clean,
                    verification_source,
                    validation_status,
                    rejection_reason,
                ),
            )
            row_id = int(cur.lastrowid)
            conn.commit()

        return {
            "id": row_id,
            "engine": "defect_detection",
            "design_name": design_name,
            "validation_status": validation_status,
            "rejection_reason": rejection_reason,
            "defect_label": defect_label,
            "fault_family": fam_clean,
        }

    def list_engine2(self, status_filter: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM engine2_contributions"
        params: tuple[Any, ...] = ()
        if status_filter:
            q += " WHERE validation_status = ?"
            params = (status_filter,)
        q += " ORDER BY id DESC"
        with closing(self._connect()) as conn:
            rows = [dict(r) for r in conn.execute(q, params).fetchall()]
        for r in rows:
            r["features"] = json.loads(r.pop("features_json"))
        return rows

    def list_engine1(self, status_filter: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM engine1_contributions"
        params: tuple[Any, ...] = ()
        if status_filter:
            q += " WHERE validation_status = ?"
            params = (status_filter,)
        q += " ORDER BY id DESC"
        with closing(self._connect()) as conn:
            rows = [dict(r) for r in conn.execute(q, params).fetchall()]
        for r in rows:
            r["features"] = json.loads(r.pop("features_json"))
        return rows

    def mark_trained(self, engine: str, row_ids: list[int]) -> None:
        if not row_ids:
            return
        tbl = "engine2_contributions" if engine == "synthesis_prediction" else "engine1_contributions"
        placeholders = ",".join("?" for _ in row_ids)
        with closing(self._connect()) as conn:
            conn.execute(f"UPDATE {tbl} SET trained_flag = 1 WHERE id IN ({placeholders})", tuple(row_ids))
            conn.commit()

    def reset_trained_flags(self, engine: str) -> None:
        tbl = "engine2_contributions" if engine == "synthesis_prediction" else "engine1_contributions"
        with closing(self._connect()) as conn:
            conn.execute(f"UPDATE {tbl} SET trained_flag = 0")
            conn.commit()

    def delete_row(self, engine: str, row_id: int) -> None:
        tbl = "engine2_contributions" if engine == "synthesis_prediction" else "engine1_contributions"
        with closing(self._connect()) as conn:
            conn.execute(f"DELETE FROM {tbl} WHERE id = ?", (int(row_id),))
            conn.commit()

    def clear_engine_queue(self, engine: str) -> None:
        tbl = "engine2_contributions" if engine == "synthesis_prediction" else "engine1_contributions"
        with closing(self._connect()) as conn:
            conn.execute(f"DELETE FROM {tbl}")
            conn.commit()

    def summary_counts(self) -> dict[str, dict[str, int]]:
        with closing(self._connect()) as conn:
            e1_val = conn.execute("SELECT COUNT(*) FROM engine1_contributions WHERE validation_status='Validated'").fetchone()[0]
            e1_exc = conn.execute("SELECT COUNT(*) FROM engine1_contributions WHERE validation_status='Excluded'").fetchone()[0]
            e1_pend = conn.execute("SELECT COUNT(*) FROM engine1_contributions WHERE validation_status='Validated' AND trained_flag=0").fetchone()[0]
            e2_val = conn.execute("SELECT COUNT(*) FROM engine2_contributions WHERE validation_status='Validated'").fetchone()[0]
            e2_exc = conn.execute("SELECT COUNT(*) FROM engine2_contributions WHERE validation_status='Excluded'").fetchone()[0]
            e2_pend = conn.execute("SELECT COUNT(*) FROM engine2_contributions WHERE validation_status='Validated' AND trained_flag=0").fetchone()[0]
        return {
            "engine1": {"validated": int(e1_val), "excluded": int(e1_exc), "untrained": int(e1_pend)},
            "engine2": {"validated": int(e2_val), "excluded": int(e2_exc), "untrained": int(e2_pend)},
        }
