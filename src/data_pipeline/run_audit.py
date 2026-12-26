"""Run the reproducible Stage-1 dataset audit across all downloaded samples.

Audits:
1. VeriBugBench (defect detection candidate) — from datasets/raw/veribugbench/
   - Reads project_paths.json and dataset manifests
   - Samples up to all 45 reference clean files + published single-fault buggy versions
     (explicitly labeled origin='generated_mutation' vs 'clean_reference'!)
   - Records line-level mutation metadata when available in manifest/filename
2. CircuitNet 3.0 representative sample (synthesis prediction candidate) — from
   datasets/raw/circuitnet3_sample/
   - Parses power_summary.txt ('Total Power') and feature.json (cell_count, cell delays)
   - Runs full RTL validation, target plausibility, outlier, and leakage-free split checks
3. HWE-bench JSONL metadata (already extracted in datasets/inspected/hwe_bench_inventory.json)
   - Documents real-world bug PR metadata vs standalone RTL availability

Outputs:
- datasets/cleaned/*, datasets/processed/*, datasets/rejected/*, datasets/reports/*
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_pipeline import (
    audit_defect_records,
    audit_synthesis_records,
    write_pipeline_outputs,
)

RAW_DIR = ROOT / "datasets" / "raw"
INSPECTED_DIR = ROOT / "datasets" / "inspected"


def parse_power_summary(path: Path) -> float | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Total\s+Power\s*:\s*([0-9eE.+-]+)", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def parse_feature_json_metrics(path: Path) -> dict[str, Any]:
    """Extract verified cell_count and gate-level delay stats from feature.json."""
    if not path.exists():
        return {
            "cell_count": None,
            "max_at": None,
            "wns": None,
            "tns": None,
            "endpoint_slack_count": 0,
            "max_cell_delay": None,
            "mean_cell_delay": None,
            "p95_cell_delay": None,
            "valid_delay_arcs": 0,
            "has_area_field": False,
            "has_wns_tns_at_field": False,
            "feature_json_error": "missing_or_skipped_gt_1mb",
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return {
            "cell_count": None,
            "max_cell_delay": None,
            "mean_cell_delay": None,
            "p95_cell_delay": None,
            "valid_delay_arcs": 0,
            "has_area_field": False,
            "has_wns_tns_at_field": False,
            "feature_json_error": str(exc),
        }

    delays: list[float] = []
    ats: list[float] = []
    slacks: list[float] = []
    has_area = False
    has_sta = False
    for inst in data.values():
        if not isinstance(inst, dict):
            continue
        for k, v in inst.items():
            kl = k.lower()
            if "area" in kl:
                has_area = True
            if k == "AT":
                has_sta = True
                try:
                    ats.append(float(v))
                except (ValueError, TypeError):
                    pass
            elif kl == "slack":
                has_sta = True
                try:
                    slacks.append(float(v))
                except (ValueError, TypeError):
                    pass
            elif kl.startswith("delay"):
                for part in str(v).split():
                    if part.upper() == "N/A":
                        continue
                    try:
                        dv = float(part)
                        if dv >= 0:
                            delays.append(dv)
                    except ValueError:
                        pass

    wns = min(slacks) if slacks else None
    tns = sum(s for s in slacks if s < 0) if slacks else None
    return {
        "cell_count": len(data),
        "max_at": round(float(max(ats)), 6) if ats else None,
        "wns": round(float(wns), 6) if wns is not None else None,
        "tns": round(float(tns), 6) if tns is not None else None,
        "endpoint_slack_count": len(slacks),
        "max_cell_delay": round(float(max(delays)), 6) if delays else None,
        "mean_cell_delay": round(float(np.mean(delays)), 6) if delays else None,
        "p95_cell_delay": round(float(np.percentile(delays, 95)), 6) if delays else None,
        "valid_delay_arcs": len(delays),
        "has_area_field": has_area,
        "has_wns_tns_at_field": has_sta,
        "feature_json_error": None,
    }


def run_circuitnet3_sample_audit() -> dict[str, Any]:
    sample_dir = RAW_DIR / "circuitnet3_sample"
    manifest_path = INSPECTED_DIR / "circuitnet3_canonical_match.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    extra_meta = []

    for item in manifest_data.get("sample_manifest", []):
        key = item["design_key"]
        d = sample_dir / key
        rtl_rel = item["files"].get("rtl")
        rtl_path = ROOT / rtl_rel if rtl_rel else None
        pwr = parse_power_summary(d / "power_summary.txt")
        fm = parse_feature_json_metrics(d / "feature.json")
        extra_meta.append(
            {
                "design_key": key,
                "has_area": fm["has_area_field"],
                "has_wns_tns_at": fm["has_wns_tns_at_field"],
                "feature_json_error": fm["feature_json_error"],
                "valid_delay_arcs": fm["valid_delay_arcs"],
            }
        )
        records.append(
            {
                "record_id": key,
                "design_family": key,
                "rtl_path": str(rtl_path) if rtl_path else "",
                "report_matched": pwr is not None or fm["cell_count"] is not None,
                "is_augmented": False,
                "technology_node": "unspecified_excluded_pdk",
                "total_power": pwr,
                "cell_count": fm["cell_count"],
                "max_at": fm["max_at"],
                "wns": fm["wns"],
                "tns": fm["tns"],
                "max_cell_delay": fm["max_cell_delay"],
                "mean_cell_delay": fm["mean_cell_delay"],
            }
        )

    res = audit_synthesis_records(
        records,
        dataset_name="CircuitNet 3.0 (40-design representative sample)",
        target_cols=[
            "total_power",
            "cell_count",
            "max_at",
            "wns",
            "tns",
            "max_cell_delay",
            "mean_cell_delay",
        ],
    )
    res["summary"]["feature_json_parsed_count"] = sum(
        1 for m in extra_meta if m["feature_json_error"] is None
    )
    res["summary"]["feature_json_skipped_or_error_count"] = sum(
        1 for m in extra_meta if m["feature_json_error"] is not None
    )
    res["summary"]["any_area_field_found"] = any(m["has_area"] for m in extra_meta)
    res["summary"]["any_wns_tns_at_field_found"] = any(m["has_wns_tns_at"] for m in extra_meta)
    paths = write_pipeline_outputs(res, "circuitnet3_sample")
    print("[CircuitNet3.0 sample audit] Done:", res["summary"]["validated_count"], "validated /", res["summary"]["original_record_count"])
    return {"summary": res["summary"], "outputs": paths}


def _extract_mutation_op_and_line(name: str) -> tuple[str, int | None]:
    """Parse operator & optional line number from VeriBugBench mutant directory name."""
    # Example: lshift_reg_ExprDelete_75_23
    m = re.search(r"_([A-Za-z]+(?:Insert|Delete|Update|Replace|Modify|Swap|Flip|Shift|Negate|Invert)[A-Za-z_]*)_(\d+)_\d+", name)
    if m:
        return m.group(1), int(m.group(2))
    m2 = re.search(r"_([A-Z][A-Za-z0-9]+)_(\d+)(?:_\d+)?$", name)
    if m2:
        return m2.group(1), int(m2.group(2))
    return "unknown_mutation", None


def run_veribugbench_audit() -> dict[str, Any]:
    import csv

    vbb_root = RAW_DIR / "veribugbench"
    inst_csv = vbb_root / "metadata" / "instances.csv"
    if not inst_csv.exists():
        raise FileNotFoundError(f"VeriBugBench metadata/instances.csv not found at {inst_csv}")

    records: list[dict[str, Any]] = []
    source_groups = Counter()
    operator_counts = Counter()
    projects_seen = set()
    clean_origins_seen = set()
    missing_mutant_files = 0
    missing_origin_files = 0
    clean_count = 0
    buggy_count = 0

    with inst_csv.open("r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        iid = row["instance_id"]
        pid = row["project_id"]
        sgrp = row["source_group"]
        op = row["operator_id"]
        art_rel = row["mutant_artifact"]
        projects_seen.add(pid)
        source_groups[sgrp] += 1
        operator_counts[op] += 1

        mut_path = vbb_root / art_rel
        _, line_no = _extract_mutation_op_and_line(iid)
        if not mut_path.exists():
            missing_mutant_files += 1
            continue

        buggy_count += 1
        records.append(
            {
                "record_id": f"{iid}::mutant",
                "project_id": pid,
                "rtl_path": str(mut_path),
                "label": 1,
                "label_type": op,
                "origin": "generated_mutation",
                "line_number": line_no,
            }
        )

        # Paired clean baseline file '<stem>_origin.v' (deduplicated downstream by SHA256)
        orig_path = mut_path.with_name(f"{mut_path.stem}_origin{mut_path.suffix}")
        if orig_path.exists():
            key = (pid, orig_path.read_bytes() if orig_path.stat().st_size < 500_000 else orig_path.name)
            if key not in clean_origins_seen:
                clean_origins_seen.add(key)
                clean_count += 1
                records.append(
                    {
                        "record_id": f"{iid}::origin",
                        "project_id": pid,
                        "rtl_path": str(orig_path),
                        "label": 0,
                        "label_type": "clean_origin_baseline",
                        "origin": "clean_reference",
                        "line_number": None,
                    }
                )
        else:
            missing_origin_files += 1

    res = audit_defect_records(records, dataset_name="VeriBugBench v1.0 (authoritative instances.csv)")
    res["summary"]["instances_csv_row_count"] = len(rows)
    res["summary"]["project_count"] = len(projects_seen)
    res["summary"]["source_group_instance_distribution"] = dict(source_groups)
    res["summary"]["missing_mutant_files"] = missing_mutant_files
    res["summary"]["missing_origin_files"] = missing_origin_files
    res["summary"]["unique_clean_origin_files_added"] = clean_count
    res["summary"]["mutant_files_added"] = buggy_count
    res["summary"]["operator_distribution"] = dict(operator_counts.most_common())
    res["summary"]["real_world_bug_count"] = 0
    res["summary"]["generated_mutation_count"] = buggy_count

    paths = write_pipeline_outputs(res, "veribugbench_v1")
    print(
        "[VeriBugBench audit] Done:",
        res["summary"]["validated_count"],
        "validated /",
        res["summary"]["original_record_count"],
        f"(missing_mut={missing_mutant_files}, missing_orig={missing_origin_files})",
    )
    return {"summary": res["summary"], "outputs": paths}


if __name__ == "__main__":
    targets = set(sys.argv[1:]) or {"circuitnet3", "veribugbench"}
    if "circuitnet3" in targets:
        run_circuitnet3_sample_audit()
    if "veribugbench" in targets:
        run_veribugbench_audit()
