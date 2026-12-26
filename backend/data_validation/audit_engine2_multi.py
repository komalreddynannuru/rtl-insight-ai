"""Multi-dataset audit, real Yosys+Sky130 synthesis, and deduplicated merge for Engine 2.

Combines cleanly without leakage against MetRex val/test:
  1. scale-lab/MetRex (24,029 validated pre-synthesis Yosys+Sky130; val=3,648 & test=3,580 frozen)
  2. scale-lab/Pluto yosys-sky130 (up to 464 designs with verified area_um2 + delay_ns + Yosys cell_count)
  3. Unlabeled clean Verilog datasets genuinely synthesized via open-source yowasp-yosys +
     sky130_fd_sc_hd__tt_025C_1v80.lib (producing real cell_count & area_um2; delay_ns/static_power_nw=NaN):
       - scale-lab/Pluto-train (diverse subset across problem groups)
       - dakies/nvlabs-verilogeval-v2-spec-to-rtl (MIT reference RTL)
       - hkust-zhiyao/RTLLM (verified_*.v human RTL)
       - a015kh/rtl-ppa-verilog-reviewed-v6.3.0 (MIT reviewed RTL)
       - VeriBugBench unique clean *_origin.v modules
       - Suku0/PyraNet-Clean sample (4 MB streamed subset)
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.feature_extraction import FEATURE_COLUMNS
from backend.rtl_parser import parse_rtl_source

SKY130_LIB = ROOT / "datasets" / "raw" / "pdk" / "sky130_fd_sc_hd__tt_025C_1v80.lib"
METREX_CSV = ROOT / "datasets" / "processed" / "metrex_validated_training_eligible.csv"
OUT_CSV = ROOT / "datasets" / "processed" / "engine2_multidataset_validated.csv"
AUDIT_JSON = ROOT / "datasets" / "reports" / "engine2_multi_audit_report.json"

_CELL_LINE_RE = re.compile(r"^\s*(\d+)\s+[0-9.]+\s+sky130_fd_sc_hd__\S+", flags=re.M)
_CHIP_AREA_RE = re.compile(r"Chip area for module [^:]+:\s*([0-9.]+)")


def _run_yosys_batch(items: list[tuple[int, str]], allow_single_fallback: bool = True) -> dict[int, tuple[int, float]]:
    """Run one Yosys process over a small list of (idx, rtl_code) items using design -reset."""
    if not items:
        return {}
    out: dict[int, tuple[int, float]] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        shutil.copy2(SKY130_LIB, td_p / "sky130.lib")
        script_lines = []
        for idx, code in items:
            (td_p / f"d_{idx}.v").write_text(code, encoding="utf-8", errors="replace")
            script_lines.append(
                f"log ===START_{idx}===; "
                f"read_verilog -sv d_{idx}.v; "
                f"synth -auto-top; "
                f"dfflibmap -liberty sky130.lib; "
                f"abc -liberty sky130.lib; "
                f"opt_clean -purge; "
                f"stat -liberty sky130.lib; "
                f"log ===END_{idx}===; "
                f"design -reset"
            )
        (td_p / "batch.ys").write_text("\n".join(script_lines), encoding="utf-8")
        cmd = [
            sys.executable,
            "-c",
            f"import os, sys, yowasp_yosys; os.chdir(r'{td}'); sys.exit(yowasp_yosys.run_yosys(['-l', 'batch.log', '-q', '-s', 'batch.ys']))",
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=60 if len(items) > 1 else 25)
        except Exception:
            pass
        log = (td_p / "batch.log").read_text(encoding="utf-8", errors="replace") if (td_p / "batch.log").exists() else ""
        for m in re.finditer(r"===START_(\d+)===(.*?)===END_\1===", log, flags=re.S):
            idx = int(m.group(1))
            blk = m.group(2)
            cells = sum(int(x.group(1)) for x in _CELL_LINE_RE.finditer(blk))
            ma = _CHIP_AREA_RE.findall(blk)
            area = float(ma[-1]) if ma else 0.0
            if cells > 0 and area > 0.0:
                out[idx] = (cells, round(area, 4))

    # If a multi-item batch aborted mid-way due to 1 malformed design, skip the failing item and finish remainder!
    if allow_single_fallback and len(items) > 1 and len(out) < len(items):
        # Find where batch stopped and try remaining individually in fast 4-item chunks or singles
        rem = [pair for pair in items if pair[0] not in out]
        # Avoid re-trying item immediately after last parsed item blindly as single batch if needed
        if len(rem) <= len(items):
            for pair in rem:
                out.update(_run_yosys_batch([pair], allow_single_fallback=False))
    return out


def synthesize_parallel(records: list[dict[str, Any]], max_workers: int = 4, batch_size: int = 12) -> dict[int, tuple[int, float]]:
    indexed = [(i, r["rtl_code"]) for i, r in enumerate(records)]
    batches = [indexed[j : j + batch_size] for j in range(0, len(indexed), batch_size)]
    merged: dict[int, tuple[int, float]] = {}
    t0 = time.perf_counter()
    done_b = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_run_yosys_batch, batches):
            merged.update(res)
            done_b += 1
            if done_b % 20 == 0 or done_b == len(batches):
                print(
                    f"  [Yosys-Sky130] Batches {done_b}/{len(batches)} | "
                    f"synthesized={len(merged)}/{len(records)} | {time.perf_counter() - t0:.1f}s"
                )
    return merged


def _collect_clean_sources(max_pluto_train: int = 1500, max_pyranet: int = 500) -> list[dict[str, Any]]:
    raw_dir = ROOT / "datasets" / "raw"
    candidates: list[dict[str, Any]] = []

    # 1. scale-lab/Pluto (yosys-sky130) — has verified area_um2 + delay_ns!
    pluto_pq = raw_dir / "pluto" / "yosys_sky130.parquet"
    if pluto_pq.exists():
        df_p = pd.read_parquet(pluto_pq)
        for idx, row in df_p.iterrows():
            pid = str(row.get("problem_id") or f"pluto_{idx}")
            sm = row.get("synth_metrics") or {}
            for variant in ["unopt", "opt_area", "opt_delay", "opt_power"]:
                code = row.get(variant)
                vm = sm.get(variant) if isinstance(sm, dict) else None
                if isinstance(code, str) and code.strip():
                    candidates.append(
                        {
                            "source_dataset": "Pluto_yosys_sky130",
                            "record_id": f"{pid}::{variant}",
                            "group_id": f"pluto::{pid}",
                            "rtl_code": code,
                            "gt_area_um2": float(vm["area"]) if isinstance(vm, dict) and vm.get("area") else None,
                            "gt_delay_ns": float(vm["delay"]) if isinstance(vm, dict) and vm.get("delay") else None,
                        }
                    )

    # 2. scale-lab/Pluto-train (diverse subset across problems: unopt + first opt_area)
    pt_pq = raw_dir / "pluto_train" / "train.parquet"
    if pt_pq.exists():
        df_pt = pd.read_parquet(pt_pq)
        pt_count = 0
        for idx, row in df_pt.iterrows():
            if pt_count >= max_pluto_train:
                break
            pid = str(row.get("id") or f"pt_{idx}")
            added_this = []
            if isinstance(row.get("unopt"), str) and row["unopt"].strip():
                added_this.append(("unopt", row["unopt"]))
            oas = row.get("opt_areas")
            if oas is not None and hasattr(oas, "__iter__") and not isinstance(oas, str):
                oas_l = [x for x in list(oas) if isinstance(x, str) and "module " in x]
                if oas_l:
                    added_this.append(("opt_area0", oas_l[0]))
            for tag, code in added_this:
                if pt_count >= max_pluto_train:
                    break
                candidates.append(
                    {
                        "source_dataset": "Pluto_train_Yosys",
                        "record_id": f"{pid}::{tag}",
                        "group_id": f"pluto_train::{pid}",
                        "rtl_code": code,
                    }
                )
                pt_count += 1

    # 3. VerilogEval-v2 (MIT)
    ve_pq = raw_dir / "verilogeval" / "test.parquet"
    if ve_pq.exists():
        df_ve = pd.read_parquet(ve_pq)
        for idx, row in df_ve.iterrows():
            code = row.get("ref")
            pid = str(row.get("problem_id") or f"ve_{idx}")
            if isinstance(code, str) and "module " in code:
                candidates.append(
                    {
                        "source_dataset": "VerilogEval_v2_Yosys",
                        "record_id": pid,
                        "group_id": f"ve::{pid}",
                        "rtl_code": code,
                    }
                )

    # 4. RTLLM verified_*.v
    rtllm_dir = raw_dir / "rtllm"
    if rtllm_dir.exists():
        for vf in sorted(rtllm_dir.rglob("verified_*.v")):
            candidates.append(
                {
                    "source_dataset": "RTLLM_Yosys",
                    "record_id": str(vf.relative_to(rtllm_dir)),
                    "group_id": f"rtllm::{vf.parent.name}",
                    "rtl_code": vf.read_text(encoding="utf-8", errors="replace"),
                }
            )

    # 5. a015kh/rtl-ppa-verilog-reviewed (MIT)
    a0_p = raw_dir / "a015kh_rtl_ppa" / "verilog.jsonl"
    if a0_p.exists():
        for idx, line in enumerate(a0_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            d = json.loads(line)
            if isinstance(d.get("rtl"), str) and "module " in d["rtl"]:
                candidates.append(
                    {
                        "source_dataset": "RTL_PPA_Reviewed_Yosys",
                        "record_id": str(d.get("rtl_id") or idx),
                        "group_id": f"a015kh::{idx}",
                        "rtl_code": d["rtl"],
                    }
                )

    # 6. VeriBugBench clean *_origin.v
    vb_csv = ROOT / "datasets" / "processed" / "veribugbench_v1_phase3_validated_training_eligible.csv"
    if vb_csv.exists():
        df_vb = pd.read_csv(vb_csv)
        for _, row in df_vb[df_vb["label"] == 0].iterrows():
            p = Path(str(row["rtl_path"]))
            if p.exists():
                candidates.append(
                    {
                        "source_dataset": "VeriBugBench_CleanOrigins_Yosys",
                        "record_id": str(row["record_id"]),
                        "group_id": f"vb::{row['project_id']}",
                        "rtl_code": p.read_text(encoding="utf-8", errors="replace"),
                    }
                )

    # 7. PyraNet-Clean streamed sample
    pn_p = raw_dir / "pyranet_clean" / "train_sample.jsonl"
    if pn_p.exists():
        pn_cnt = 0
        for idx, line in enumerate(pn_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if pn_cnt >= max_pyranet:
                break
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            code = str(d.get("code") or "")
            if "module " in code and "endmodule" in code and len(code) <= 20000:
                candidates.append(
                    {
                        "source_dataset": "PyraNet_Clean_Sample_Yosys",
                        "record_id": f"pyranet_{idx}",
                        "group_id": f"pyranet::{idx}",
                        "rtl_code": code,
                    }
                )
                pn_cnt += 1

    return candidates


def build_engine2_multidataset() -> dict[str, Any]:
    if not METREX_CSV.exists():
        raise FileNotFoundError(f"Missing base MetRex CSV: {METREX_CSV}")
    if not SKY130_LIB.exists():
        raise FileNotFoundError(f"Missing Sky130 Liberty file: {SKY130_LIB}")

    print("[Engine 2 Multi] Loading frozen MetRex validated dataset...")
    df_metrex = pd.read_csv(METREX_CSV)
    df_metrex["source_dataset"] = "MetRex"
    heldout_hashes = set(df_metrex[df_metrex["split"].isin(["val", "test"])]["normalized_sha256"].astype(str))
    seen_hashes = set(df_metrex["normalized_sha256"].astype(str))

    print("[Engine 2 Multi] Collecting & parsing candidate clean RTL sources...")
    raw_cands = _collect_clean_sources()

    audit_counts: Counter[str] = Counter()
    by_source_counts: dict[str, Counter[str]] = {}
    parsed_valid: list[dict[str, Any]] = []

    for c in raw_cands:
        src = c["source_dataset"]
        sc = by_source_counts.setdefault(src, Counter())
        sc["raw"] += 1
        code = c["rtl_code"]
        if len(code.encode("utf-8", errors="replace")) > 250_000:
            audit_counts["oversized"] += 1
            sc["excluded"] += 1
            continue
        pr = parse_rtl_source(code, c["record_id"])
        if pr.parse_status != "ok" or pr.features.get("num_modules", 0) < 1:
            audit_counts[f"parse_{pr.parse_status}"] += 1
            sc["excluded"] += 1
            continue
        if pr.normalized_sha256 in heldout_hashes:
            audit_counts["excluded_metrex_heldout_overlap"] += 1
            sc["excluded"] += 1
            continue
        if pr.normalized_sha256 in seen_hashes:
            audit_counts["excluded_duplicate_normalized_rtl"] += 1
            sc["excluded"] += 1
            continue
        seen_hashes.add(pr.normalized_sha256)
        c["parse_result"] = pr
        parsed_valid.append(c)

    print(f"[Engine 2 Multi] Valid unique parseable candidates to synthesize: {len(parsed_valid)}")
    synth_map = synthesize_parallel(parsed_valid, max_workers=4, batch_size=12)

    # Group-aware val/test split ONLY for the new extra pool (MetRex splits stay untouched!)
    rng = np.random.default_rng(42)
    unique_groups = sorted({parsed_valid[i]["group_id"] for i in synth_map})
    rng.shuffle(unique_groups)
    n_g = len(unique_groups)
    test_g = set(unique_groups[: max(1, int(0.12 * n_g))])
    val_g = set(unique_groups[max(1, int(0.12 * n_g)) : max(2, int(0.22 * n_g))])

    extra_rows: list[dict[str, Any]] = []
    for idx, c in enumerate(parsed_valid):
        src = c["source_dataset"]
        sc = by_source_counts[src]
        if idx not in synth_map:
            audit_counts["yosys_synth_failed_or_zero_cell"] += 1
            sc["yosys_failed"] += 1
            continue
        y_cells, y_area = synth_map[idx]
        pr = c["parse_result"]
        if y_cells <= 1 and pr.features.get("code_lines", 0) >= 8:
            audit_counts["degenerate_single_cell"] += 1
            sc["degenerate"] += 1
            continue

        gid = c["group_id"]
        split_label = "test" if gid in test_g else ("val" if gid in val_g else "train")
        area_val = float(c["gt_area_um2"]) if c.get("gt_area_um2") else float(y_area)
        delay_val = float(c["gt_delay_ns"]) if c.get("gt_delay_ns") else np.nan

        row = {
            "record_id": f"{src}::{c['record_id']}",
            "source_dataset": src,
            "module_name": c["record_id"],
            "parse_status": pr.parse_status,
            "sha256": pr.sha256,
            "normalized_sha256": pr.normalized_sha256,
            "cell_count": int(y_cells),
            "area_um2": round(area_val, 4),
            "delay_ns": round(delay_val, 4) if pd.notna(delay_val) else np.nan,
            "static_power_nw": np.nan,  # Only MetRex uses compatible static leakage corner
            "split": split_label,
        }
        for col in FEATURE_COLUMNS:
            row[col] = pr.features[col]
        extra_rows.append(row)
        audit_counts["validated_synthesized"] += 1
        sc["validated"] += 1

    df_extra = pd.DataFrame(extra_rows)
    common_cols = [
        "record_id",
        "source_dataset",
        "module_name",
        "parse_status",
        "sha256",
        "normalized_sha256",
        "cell_count",
        "area_um2",
        "delay_ns",
        "static_power_nw",
        "split",
    ] + FEATURE_COLUMNS
    for col in common_cols:
        if col not in df_metrex.columns:
            df_metrex[col] = df_metrex.get("design_name", "")
        if col not in df_extra.columns:
            df_extra[col] = np.nan

    df_all = pd.concat([df_metrex[common_cols], df_extra[common_cols]], ignore_index=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUT_CSV, index=False)

    # Zero leakage check
    tr_h = set(df_all[df_all["split"] == "train"]["normalized_sha256"].astype(str))
    va_h = set(df_all[df_all["split"] == "val"]["normalized_sha256"].astype(str))
    te_h = set(df_all[df_all["split"] == "test"]["normalized_sha256"].astype(str))
    overlap = len(tr_h & va_h) + len(tr_h & te_h) + len(va_h & te_h)

    report = {
        "dataset_name": "Engine 2 Multi-Dataset Pre-Synthesis Pool (MetRex + Pluto + Yosys-Sky130 Clean Benchmarks)",
        "total_validated_rows": int(len(df_all)),
        "metrex_rows": int(len(df_metrex)),
        "added_validated_rows": int(len(df_extra)),
        "split_counts_total": {k: int(v) for k, v in df_all["split"].value_counts().items()},
        "target_nonnull_counts": {t: int(df_all[t].notna().sum()) for t in ["cell_count", "area_um2", "delay_ns", "static_power_nw"]},
        "source_breakdown": {k: dict(v) for k, v in by_source_counts.items()},
        "audit_counts": dict(audit_counts),
        "hash_overlap_across_splits": int(overlap),
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Engine 2 Multi] DONE:", json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    build_engine2_multidataset()
