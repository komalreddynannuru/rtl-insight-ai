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
SYNTH_CACHE_JSONL = ROOT / "datasets" / "raw" / "engine2_synth_cache.jsonl"

_CELL_LINE_RE = re.compile(r"^\s*(\d+)\s+[0-9.]+\s+sky130_fd_sc_hd__\S+", flags=re.M)
_CHIP_AREA_RE = re.compile(r"Chip area for module [^:]+:\s*([0-9.]+)")
_MEM_ARRAY_RE = re.compile(r"\]\s*[A-Za-z_][A-Za-z0-9_]*\s*\[\s*\d+\s*:\s*\d+\s*\]")


def _run_yosys_batch(items: list[tuple[int, str]], allow_single_fallback: bool = True) -> dict[int, tuple[int, float]]:
    """Run one Yosys process over a small list of (idx, rtl_code) items using design -reset."""
    if not items:
        return {}
    out: dict[int, tuple[int, float]] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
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
        tlim = 18 if len(items) > 1 else 8
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP") else 0,
            )
            proc.wait(timeout=tlim)
        except Exception:
            if proc is not None:
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except Exception:
                    try:
                        proc.kill()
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

    # Fast single-level bisect ONLY when batch partially completed; never stall recursively
    if allow_single_fallback and len(items) >= 4 and len(out) < len(items):
        rem = [pair for pair in items if pair[0] not in out]
        if 0 < len(rem) < len(items):
            mid = max(1, len(rem) // 2)
            out.update(_run_yosys_batch(rem[:mid], allow_single_fallback=False))
            out.update(_run_yosys_batch(rem[mid:], allow_single_fallback=False))
    return out


def synthesize_parallel(
    records: list[dict[str, Any]],
    max_workers: int = 3,
    batch_size: int = 12,
    cache_path: Path | None = None,
) -> dict[int, tuple[int, float]]:
    indexed = [(i, r["rtl_code"]) for i, r in enumerate(records)]
    batches = [indexed[j : j + batch_size] for j in range(0, len(indexed), batch_size)]
    merged: dict[int, tuple[int, float]] = {}
    t0 = time.perf_counter()
    done_b = 0
    cache_f = cache_path.open("a", encoding="utf-8") if cache_path else None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for res in ex.map(_run_yosys_batch, batches):
                merged.update(res)
                if cache_f and res:
                    for idx_k, (c_v, a_v) in res.items():
                        nh_k = records[idx_k]["parse_result"].normalized_sha256
                        cache_f.write(json.dumps({"hash": nh_k, "cells": c_v, "area": a_v}) + "\n")
                    cache_f.flush()
                done_b += 1
                if done_b % 20 == 0 or done_b == len(batches):
                    print(
                        f"  [Yosys-Sky130] Batches {done_b}/{len(batches)} | "
                        f"synthesized={len(merged)}/{len(records)} | {time.perf_counter() - t0:.1f}s"
                    )
    finally:
        if cache_f:
            cache_f.close()
    return merged


def _collect_clean_sources(max_pluto_train: int = 3200, max_pyranet: int = 1200, max_bv_clean: int = 1200) -> list[dict[str, Any]]:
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
            for col in ["opt_areas", "opt_delays", "opt_powers"]:
                oas = row.get(col)
                if oas is not None and hasattr(oas, "__iter__") and not isinstance(oas, str):
                    oas_l = [x for x in list(oas) if isinstance(x, str) and "module " in x]
                    if oas_l:
                        added_this.append((col, oas_l[0]))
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
    pn_p = raw_dir / "pyranet_clean" / "train_sample24mb.jsonl"
    if not pn_p.exists():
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
            if "module " in code and "endmodule" in code and len(code) <= 12000:
                candidates.append(
                    {
                        "source_dataset": "PyraNet_Clean_Sample_Yosys",
                        "record_id": f"pyranet_{idx}",
                        "group_id": f"pyranet::{idx}",
                        "rtl_code": code,
                    }
                )
                pn_cnt += 1

    # 8. WANGNingroci/BuggyVerilog reconstructed clean fixed Verilog modules
    bv_p = raw_dir / "buggyverilog" / "generative_sample.jsonl"
    if bv_p.exists():
        bv_cnt = 0
        for idx, line in enumerate(bv_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if bv_cnt >= max_bv_clean:
                break
            if not line.strip():
                continue
            try:
                raw_obj = json.loads(line)
            except Exception:
                continue
            fc = ""
            if isinstance(raw_obj.get("text"), list) and len(raw_obj["text"]) >= 2:
                p0 = str(raw_obj["text"][0])
                marker = "buggy code segment:\n"
                pos_s = p0.find(marker)
                code_part = p0[pos_s + len(marker) :] if pos_s != -1 else p0
                end_m = code_part.rfind("endmodule")
                if end_m == -1:
                    continue
                bc = code_part[: end_m + len("endmodule")]
                try:
                    fix_obj = json.loads(str(raw_obj["text"][1]))
                    mod = str(fix_obj.get("buggy_code") or "")
                    orig = str(fix_obj.get("correct_code") or "")
                except Exception:
                    continue
                if bc and orig and mod and mod != orig and mod in bc:
                    fc = bc.replace(mod, orig, 1)
            else:
                bc = str(raw_obj.get("buggy_code") or "")
                orig = str(raw_obj.get("original") or "")
                mod = str(raw_obj.get("modified") or "")
                if bc and orig and mod and mod in bc:
                    fc = bc.replace(mod, orig, 1)
            if fc and len(fc) <= 10000:
                candidates.append(
                    {
                        "source_dataset": "BuggyVerilog_Fixed_Yosys",
                        "record_id": f"bv_fix_{idx}",
                        "group_id": f"bv_fix::{idx}",
                        "rtl_code": fc,
                    }
                )
                bv_cnt += 1

    # 9. architect-ubc-capstone/rtl-augmented-v3 clean golden sources (MIT)
    ra_p = raw_dir / "rtl_augmented_v3" / "extracted_pairs.jsonl"
    if ra_p.exists():
        for idx, line in enumerate(ra_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "source_clean" and r.get("clean_code") and len(str(r["clean_code"])) <= 15000:
                candidates.append(
                    {
                        "source_dataset": "RTL_Augmented_v3_Yosys",
                        "record_id": f"{r['project']}::clean_{idx}",
                        "group_id": f"rtlaug::{r['project']}",
                        "rtl_code": str(r["clean_code"]),
                    }
                )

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

    # Reuse already-synthesized Sky130 metrics from prior run + incremental cache
    prior_synth_cache: dict[str, tuple[int, float]] = {}
    if OUT_CSV.exists():
        try:
            df_prev = pd.read_csv(OUT_CSV, usecols=["source_dataset", "normalized_sha256", "cell_count", "area_um2"])
            for _, pr_r in df_prev[df_prev["source_dataset"] != "MetRex"].iterrows():
                if pd.notna(pr_r["cell_count"]) and pd.notna(pr_r["area_um2"]):
                    prior_synth_cache[str(pr_r["normalized_sha256"])] = (int(pr_r["cell_count"]), float(pr_r["area_um2"]))
        except Exception:
            pass
    if SYNTH_CACHE_JSONL.exists():
        for cl in SYNTH_CACHE_JSONL.read_text(encoding="utf-8", errors="replace").splitlines():
            if not cl.strip():
                continue
            try:
                co = json.loads(cl)
                prior_synth_cache[str(co["hash"])] = (int(co["cells"]), float(co["area"]))
            except Exception:
                pass

    print(f"[Engine 2 Multi] Collecting & parsing candidate clean RTL sources (cached={len(prior_synth_cache)})...")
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
        if (
            pr.features.get("code_lines", 0) > 120
            or pr.features.get("max_declared_width", 0) > 32
            or pr.features.get("op_arithmetic", 0) > 8
            or pr.features.get("num_for_loops", 0) > 2
            or pr.features.get("total_declared_reg_bits", 0) > 256
            or _MEM_ARRAY_RE.search(code)
        ):
            audit_counts["excluded_large_for_batch_yosys"] += 1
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

    to_synth_indices = [i for i, c in enumerate(parsed_valid) if c["parse_result"].normalized_sha256 not in prior_synth_cache]
    synth_map: dict[int, tuple[int, float]] = {}
    for i, c in enumerate(parsed_valid):
        nh = c["parse_result"].normalized_sha256
        if nh in prior_synth_cache:
            synth_map[i] = prior_synth_cache[nh]
    print(f"[Engine 2 Multi] Total unique valid={len(parsed_valid)} (cache hits={len(synth_map)}, new to synthesize={len(to_synth_indices)})")
    if to_synth_indices:
        sub_records = [parsed_valid[i] for i in to_synth_indices]
        sub_map = synthesize_parallel(sub_records, max_workers=3, batch_size=12, cache_path=SYNTH_CACHE_JSONL)
        for local_i, res_pair in sub_map.items():
            synth_map[to_synth_indices[local_i]] = res_pair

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
