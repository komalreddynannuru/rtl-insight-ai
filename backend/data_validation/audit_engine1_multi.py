"""Multi-dataset audit, cleaning, deduplication, and grouped split builder for Engine 1.

Combines cleanly without label fabrication or duplicate/comment leakage:
  1. VeriBugBench v1.0 (MIT): 2,518 validated synthetic mutants + clean origins
  2. HWE-bench v1.1 (Apache-2.0): real-world GitHub PR bug/fix RTL commits
  3. CatIIIIIIII/VeriDebug: real/curated buggy + fixed RTL pairs with bug types
  4. pasantiesteban/CirFix_Repair: student/benchmark buggy + clean RTL (deduped)
  5. Verified Clean Reference RTL Pools (label=0):
       - scale-lab/Pluto (BSD-3-Clause)
       - scale-lab/Pluto-train (diverse subset)
       - dakies/nvlabs-verilogeval-v2-spec-to-rtl (MIT)
       - hkust-zhiyao/RTLLM verified_*.v
       - a015kh/rtl-ppa-verilog-reviewed-v6.3.0 (MIT)
       - Suku0/PyraNet-Clean sample (4 MB streamed subset)
  6. Separate audit of matthewdelorenzo/dpo_verilog_buggy (2,774 rows):
       Excluded due to ~49% syntax errors and ~84% embedded '// Bug:' comments
       that would cause comment_lines leakage.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.defect_detection.config import FAULT_FAMILY_MAP
from backend.feature_extraction import FEATURE_COLUMNS
from backend.rtl_parser import parse_rtl_source

OUT_CSV = ROOT / "datasets" / "processed" / "engine1_multidataset_validated.csv"
AUDIT_JSON = ROOT / "datasets" / "reports" / "engine1_multi_audit_report.json"

RTLAUG_TO_FAMILY: dict[str, str] = {
    "operator_typo": "expression",
    "off_by_one_counter": "expression",
    "inverted_condition": "statement_branch",
    "missing_enable": "statement_branch",
    "missing_reset": "statement_branch",
    "state_transition": "statement_branch",
    "case_swap": "statement_branch",
    "missing_else_latch": "statement_branch",
    "wrong_bitwidth": "partselect_slice",
    "concat_swap": "partselect_slice",
    "width_bit_cutoff": "partselect_slice",
    "blocking_nonblocking": "assign_io",
    "unconnected_port": "assign_io",
    "signal_typo": "assign_io",
    "delayed_signal": "clock_edge",
}

VERIDEBUG_TO_FAMILY: dict[str, str] = {
    "logic": "expression",
    "comparison": "expression",
    "arithmetic": "expression",
    "bitwise": "expression",
    "value": "expression",
    "data": "expression",
    "others": "expression",
    "condition": "statement_branch",
    "state": "statement_branch",
    "initial": "statement_branch",
    "assignment": "assign_io",
    "signal": "assign_io",
    "width": "partselect_slice",
}


def _audit_dpo_verilog_buggy(raw_dir: Path) -> dict[str, Any]:
    dpo_p = raw_dir / "dpo_verilog_buggy" / "modified_verilog_codes.json"
    if not dpo_p.exists():
        return {"status": "missing"}
    rows = [json.loads(l) for l in dpo_p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    parse_counts = Counter()
    bug_comment_cnt = 0
    for d in rows:
        txt = str(d.get("text") or "")
        if re.search(r"//.*\b(bug|introduced|incorrect|unwanted|omitted|error)\b", txt, re.I):
            bug_comment_cnt += 1
        pr = parse_rtl_source(txt, "dpo.v")
        parse_counts[pr.parse_status] += 1
    return {
        "dataset_name": "matthewdelorenzo/dpo_verilog_buggy",
        "license": "MIT",
        "original_count": len(rows),
        "parse_counts": dict(parse_counts),
        "rows_with_explicit_bug_comments": bug_comment_cnt,
        "decision": "Excluded from training (high syntax_error rate + explicit '// Bug:' comments leak comment_lines)",
    }


def _extract_module_name(code: str, fallback: str) -> str:
    m = re.search(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)", code)
    return m.group(1) if m else fallback


def build_engine1_multidataset() -> dict[str, Any]:
    raw_dir = ROOT / "datasets" / "raw"
    proc_dir = ROOT / "datasets" / "processed"

    records: list[dict[str, Any]] = []
    source_stats: dict[str, Counter[str]] = {}
    seen_hashes: dict[str, int] = {}  # normalized_sha256 -> label

    def _try_add(
        *,
        source_dataset: str,
        record_id: str,
        group_id: str,
        rtl_code: str,
        label: int,
        origin: str,
        fault_family: str | None = None,
        allow_partial_sv: bool = True,
    ) -> None:
        sc = source_stats.setdefault(source_dataset, Counter())
        sc["raw"] += 1
        if not rtl_code or len(rtl_code.encode("utf-8", errors="replace")) > 350_000:
            sc["excluded_size_or_empty"] += 1
            return
        pr = parse_rtl_source(rtl_code, record_id)
        allowed = ("ok", "partial_unsupported") if allow_partial_sv else ("ok",)
        if pr.parse_status not in allowed or pr.features.get("num_modules", 0) < 1:
            sc[f"excluded_{pr.parse_status}"] += 1
            return
        if pr.normalized_sha256 in seen_hashes:
            if seen_hashes[pr.normalized_sha256] != label:
                sc["excluded_conflicting_label"] += 1
            else:
                sc["excluded_duplicate"] += 1
            return
        seen_hashes[pr.normalized_sha256] = label
        row = {
            "record_id": f"{source_dataset}::{record_id}",
            "source_dataset": source_dataset,
            "group_id": group_id,
            "label": int(label),
            "origin": origin,
            "fault_family": fault_family if label == 1 else None,
            "parse_status": pr.parse_status,
            "sha256": pr.sha256,
            "normalized_sha256": pr.normalized_sha256,
        }
        for col in FEATURE_COLUMNS:
            row[col] = pr.features[col]
        records.append(row)
        sc["validated"] += 1
        sc[f"validated_label_{label}"] += 1

    # 1. VeriBugBench v1.0 (already audited CSV; re-register hashes and group by project_id)
    vb_csv = proc_dir / "veribugbench_v1_phase3_validated_training_eligible.csv"
    if vb_csv.exists():
        df_vb = pd.read_csv(vb_csv)
        sc_vb = source_stats.setdefault("VeriBugBench_v1", Counter())
        for _, r in df_vb.iterrows():
            sc_vb["raw"] += 1
            nh = str(r["normalized_sha256"])
            lbl = int(r["label"])
            if nh in seen_hashes:
                sc_vb["excluded_duplicate"] += 1
                continue
            seen_hashes[nh] = lbl
            fam = FAULT_FAMILY_MAP.get(str(r.get("label_type") or "")) if lbl == 1 else None
            row = {
                "record_id": f"VeriBugBench_v1::{r['record_id']}",
                "source_dataset": "VeriBugBench_v1",
                "group_id": f"vb::{r['project_id']}",
                "label": lbl,
                "origin": str(r.get("origin") or "generated_mutation"),
                "fault_family": fam,
                "parse_status": str(r.get("parse_status", "ok")),
                "sha256": str(r["sha256"]),
                "normalized_sha256": nh,
            }
            for col in FEATURE_COLUMNS:
                row[col] = r[col]
            records.append(row)
            sc_vb["validated"] += 1
            sc_vb[f"validated_label_{lbl}"] += 1

    # 2. HWE-bench v1.1 (real-world open-source commit bug/fix pairs!)
    hwe_p = raw_dir / "hwe_bench" / "extracted_pairs.jsonl"
    if hwe_p.exists():
        for idx, line in enumerate(hwe_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("distinct_code"):
                continue
            stem = Path(r["file_path"]).stem
            gid = f"hwe::{r['repo']}::{stem}"
            _try_add(
                source_dataset="HWE_Bench_RealWorld",
                record_id=f"{r['instance_id']}::{stem}::buggy_{idx}",
                group_id=gid,
                rtl_code=r["before_code"],
                label=1,
                origin="real_world_commit_bug",
                fault_family=None,
            )
            _try_add(
                source_dataset="HWE_Bench_RealWorld",
                record_id=f"{r['instance_id']}::{stem}::fixed_{idx}",
                group_id=gid,
                rtl_code=r["after_code"],
                label=0,
                origin="real_world_verified_fix",
                fault_family=None,
            )

    # 3. CatIIIIIIII/VeriDebug (generative.jsonl + embedding.jsonl aligned by index)
    vd_gen_p = raw_dir / "veridebug" / "generative.jsonl"
    vd_emb_p = raw_dir / "veridebug" / "embedding.jsonl"
    if vd_gen_p.exists() and vd_emb_p.exists():
        gens = [json.loads(l) for l in vd_gen_p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        embs = [json.loads(l) for l in vd_emb_p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        for idx, g in enumerate(gens):
            bc = str(g.get("buggy_code") or "")
            orig = str(g.get("original") or "")
            mod = str(g.get("modified") or "")
            if not (bc and orig and mod and mod in bc):
                continue
            fc = bc.replace(mod, orig, 1)
            mod_name = _extract_module_name(bc, f"vd_{idx}")
            gid = f"veridebug::{mod_name}"
            btypes = embs[idx].get("type") if idx < len(embs) else None
            raw_bt = btypes[0] if isinstance(btypes, list) and btypes else (str(btypes) if btypes else "")
            fam = VERIDEBUG_TO_FAMILY.get(raw_bt.lower().strip())
            _try_add(
                source_dataset="VeriDebug",
                record_id=f"{mod_name}::buggy_{idx}",
                group_id=gid,
                rtl_code=bc,
                label=1,
                origin="curated_verilog_bug",
                fault_family=fam,
            )
            _try_add(
                source_dataset="VeriDebug",
                record_id=f"{mod_name}::fixed_{idx}",
                group_id=gid,
                rtl_code=fc,
                label=0,
                origin="curated_verilog_fix",
                fault_family=None,
            )

    # 3b. WANGNingroci/BuggyVerilog streamed training pairs (['text'] = [prompt_with_buggy, json_fix])
    bv_gen_p = raw_dir / "buggyverilog" / "generative_sample.jsonl"
    if bv_gen_p.exists():
        for idx, line in enumerate(bv_gen_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            try:
                raw_obj = json.loads(line)
            except Exception:
                continue
            bc = orig = mod = ""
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
            else:
                bc = str(raw_obj.get("buggy_code") or "")
                orig = str(raw_obj.get("original") or "")
                mod = str(raw_obj.get("modified") or "")
            if not (bc and orig and mod and mod != orig and mod in bc):
                continue
            fc = bc.replace(mod, orig, 1)
            mod_name = _extract_module_name(bc, f"bv_{idx}")
            gid = f"buggyverilog::{mod_name}"
            _try_add(
                source_dataset="BuggyVerilog_Train",
                record_id=f"{mod_name}::buggy_{idx}",
                group_id=gid,
                rtl_code=bc,
                label=1,
                origin="curated_verilog_bug",
                fault_family=None,
            )
            _try_add(
                source_dataset="BuggyVerilog_Train",
                record_id=f"{mod_name}::fixed_{idx}",
                group_id=gid,
                rtl_code=fc,
                label=0,
                origin="curated_verilog_fix",
                fault_family=None,
            )

    # 3c. architect-ubc-capstone/rtl-augmented-v3 (MIT domain-categorized RTL bugs + clean sources)
    ra_p = raw_dir / "rtl_augmented_v3" / "extracted_pairs.jsonl"
    if ra_p.exists():
        for idx, line in enumerate(ra_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            proj = str(r.get("project") or f"ra_{idx}")
            gid = f"rtlaug::{proj}"
            if r.get("kind") == "source_clean" and r.get("clean_code"):
                _try_add(
                    source_dataset="RTL_Augmented_v3",
                    record_id=f"{proj}::clean_{idx}",
                    group_id=gid,
                    rtl_code=str(r["clean_code"]),
                    label=0,
                    origin="clean_reference",
                )
            elif r.get("kind") == "bug_pair" and r.get("buggy_code"):
                fam = RTLAUG_TO_FAMILY.get(str(r.get("bug_category") or "").lower().strip())
                _try_add(
                    source_dataset="RTL_Augmented_v3",
                    record_id=f"{proj}::bug_{idx}",
                    group_id=gid,
                    rtl_code=str(r["buggy_code"]),
                    label=1,
                    origin="curated_verilog_bug",
                    fault_family=fam,
                )

    # 4. pasantiesteban/CirFix_Repair benchmarks (deduped strictly against VeriBugBench)
    cf_dir = raw_dir / "cirfix" / "benchmarks"
    if cf_dir.exists():
        for vf in sorted(cf_dir.rglob("*.v")):
            low = vf.name.lower()
            if "_tb" in low or low.startswith("test_") or low == "tokens.v" or "backup" in low:
                continue
            parent_proj = vf.relative_to(cf_dir).parts[0]
            gid = f"cirfix::{parent_proj}"
            is_bug = ("buggy" in low) or ("kgoliya" in low) or ("wadden" in low)
            _try_add(
                source_dataset="CirFix_Benchmarks",
                record_id=str(vf.relative_to(cf_dir)),
                group_id=gid,
                rtl_code=vf.read_text(encoding="utf-8", errors="replace"),
                label=1 if is_bug else 0,
                origin="benchmark_student_bug" if is_bug else "clean_reference",
                fault_family=None,
            )

    # 5. Clean Verified Reference Pools (label=0)
    ve_pq = raw_dir / "verilogeval" / "test.parquet"
    if ve_pq.exists():
        for idx, row in pd.read_parquet(ve_pq).iterrows():
            pid = str(row.get("problem_id") or f"ve_{idx}")
            _try_add(
                source_dataset="VerilogEval_v2_Clean",
                record_id=pid,
                group_id=f"ve::{pid}",
                rtl_code=str(row.get("ref") or ""),
                label=0,
                origin="clean_reference",
            )

    rtllm_dir = raw_dir / "rtllm"
    if rtllm_dir.exists():
        for vf in sorted(rtllm_dir.rglob("verified_*.v")):
            _try_add(
                source_dataset="RTLLM_Clean",
                record_id=str(vf.relative_to(rtllm_dir)),
                group_id=f"rtllm::{vf.parent.name}",
                rtl_code=vf.read_text(encoding="utf-8", errors="replace"),
                label=0,
                origin="clean_reference",
            )

    a0_p = raw_dir / "a015kh_rtl_ppa" / "verilog.jsonl"
    if a0_p.exists():
        for idx, line in enumerate(a0_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            d = json.loads(line)
            _try_add(
                source_dataset="RTL_PPA_Clean",
                record_id=str(d.get("rtl_id") or idx),
                group_id=f"a015kh::{idx}",
                rtl_code=str(d.get("rtl") or ""),
                label=0,
                origin="clean_reference",
            )

    pluto_pq = raw_dir / "pluto" / "yosys_sky130.parquet"
    if pluto_pq.exists():
        for idx, row in pd.read_parquet(pluto_pq).iterrows():
            pid = str(row.get("problem_id") or f"pluto_{idx}")
            for var in ["opt_area", "unopt"]:
                _try_add(
                    source_dataset="Pluto_Clean",
                    record_id=f"{pid}::{var}",
                    group_id=f"pluto::{pid}",
                    rtl_code=str(row.get(var) or ""),
                    label=0,
                    origin="clean_reference",
                )

    pt_pq = raw_dir / "pluto_train" / "train.parquet"
    if pt_pq.exists():
        pt_added = 0
        for idx, row in pd.read_parquet(pt_pq).iterrows():
            if pt_added >= 2400:
                break
            pid = str(row.get("id") or f"pt_{idx}")
            code = str(row.get("unopt") or "")
            if code:
                before_n = len(records)
                _try_add(
                    source_dataset="Pluto_Train_Clean",
                    record_id=f"{pid}::unopt",
                    group_id=f"pluto_train::{pid}",
                    rtl_code=code,
                    label=0,
                    origin="clean_reference",
                )
                if len(records) > before_n:
                    pt_added += 1

    pn_p = raw_dir / "pyranet_clean" / "train_sample24mb.jsonl"
    if not pn_p.exists():
        pn_p = raw_dir / "pyranet_clean" / "train_sample.jsonl"
    if pn_p.exists():
        pn_added = 0
        for idx, line in enumerate(pn_p.read_text(encoding="utf-8", errors="replace").splitlines()):
            if pn_added >= 2500:
                break
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            code = str(d.get("code") or "")
            if "module " in code and "endmodule" in code:
                before_n = len(records)
                _try_add(
                    source_dataset="PyraNet_Clean",
                    record_id=f"pn_{idx}",
                    group_id=f"pyranet::{_extract_module_name(code, str(idx))}",
                    rtl_code=code,
                    label=0,
                    origin="clean_reference",
                )
                if len(records) > before_n:
                    pn_added += 1

    df_all = pd.DataFrame(records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUT_CSV, index=False)

    dpo_audit = _audit_dpo_verilog_buggy(raw_dir)
    report = {
        "dataset_name": "Engine 1 Multi-Dataset Defect Detection Pool",
        "total_validated_rows": int(len(df_all)),
        "label_distribution": {
            "clean_0": int((df_all["label"] == 0).sum()),
            "defect_or_bug_1": int((df_all["label"] == 1).sum()),
        },
        "origin_distribution": {str(k): int(v) for k, v in df_all["origin"].value_counts().items()},
        "fault_family_distribution": {str(k): int(v) for k, v in df_all["fault_family"].dropna().value_counts().items()},
        "unique_groups": int(df_all["group_id"].nunique()),
        "source_breakdown": {k: dict(v) for k, v in source_stats.items()},
        "excluded_external_dataset_audit": dpo_audit,
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Engine 1 Multi] DONE:", json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    build_engine1_multidataset()
