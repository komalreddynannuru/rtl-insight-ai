"""Disk-safe selective HTTP Range extractor for CircuitNet 3.0 canonical pairs.

Fetches ONLY:
  - Canonical unmutated RTL '.v' file (saved to datasets/raw/circuitnet3_canon600/rtl/)
  - 'power_summary.txt' (parsed in memory -> Total Power scalar)
  - 'feature.json' (parsed in memory -> cell_count, max_at, wns, tns, cell delays;
    raw JSON immediately discarded so disk usage stays tiny!)

Strictly skips 'final_netlist.v' and all '.eN' mutated variants.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import struct
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from backend.synthesis_prediction.config import RAW_SUBSET_DIR, TARGETS_CSV
from src.data_pipeline.circuitnet3_match_sample import (
    final_canonical_key,
    rtl_canonical_key,
)
from src.data_pipeline.probe_sources import (
    UA,
    extract_remote_zip_entry,
    http_range,
    parse_zip_central_directory,
)

ZIP_URL = "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0/resolve/main/circuitNetv3.zip"
MAX_FEATURE_JSON_BYTES = 18_000_000  # uncompressed safety cap for 16 GB RAM laptop
MAX_RTL_BYTES = 500_000

_tls = threading.local()


def _parse_power_bytes(data: bytes) -> float | None:
    text = data.decode("utf-8", errors="replace")
    m = re.search(r"Total\s+Power\s*:\s*([0-9eE.+-]+)", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _parse_feature_json_bytes(data: bytes) -> dict[str, Any]:
    obj = json.loads(data.decode("utf-8", errors="replace"))
    delays: list[float] = []
    ats: list[float] = []
    slacks: list[float] = []
    for inst in obj.values():
        if not isinstance(inst, dict):
            continue
        for k, v in inst.items():
            if k == "AT":
                try:
                    ats.append(float(v))
                except (TypeError, ValueError):
                    pass
            elif k == "slack":
                try:
                    slacks.append(float(v))
                except (TypeError, ValueError):
                    pass
            elif k.startswith("Delay"):
                for tok in str(v).split():
                    if tok == "N/A":
                        continue
                    try:
                        dv = float(tok)
                        if dv >= 0:
                            delays.append(dv)
                    except ValueError:
                        pass
    wns = min(slacks) if slacks else None
    tns = sum(s for s in slacks if s < 0) if slacks else None
    return {
        "cell_count": len(obj),
        "max_at": round(float(max(ats)), 6) if ats else None,
        "wns": round(float(wns), 6) if wns is not None else None,
        "tns": round(float(tns), 6) if tns is not None else None,
        "endpoint_slack_count": len(slacks),
        "max_cell_delay": round(float(max(delays)), 6) if delays else None,
        "mean_cell_delay": round(float(np.mean(delays)), 6) if delays else None,
        "valid_delay_arcs": len(delays),
    }


def _fetch_one(
    final_url: str,
    key: str,
    rtl_e: dict,
    fin_map: dict,
    rtl_dir: Path,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "design_key": key,
        "rtl_zip_path": rtl_e["name"],
        "rtl_size_bytes": rtl_e["uncomp_size"],
        "feature_json_size_bytes": fin_map["feature.json"]["uncomp_size"] if "feature.json" in fin_map else None,
        "total_power": None,
        "cell_count": None,
        "max_at": None,
        "wns": None,
        "tns": None,
        "endpoint_slack_count": None,
        "max_cell_delay": None,
        "mean_cell_delay": None,
        "valid_delay_arcs": None,
        "rtl_path": "",
        "fetch_status": "ok",
        "fetch_note": "",
    }
    try:
        # 1. RTL file (saved to disk)
        if rtl_e["uncomp_size"] > MAX_RTL_BYTES:
            rec["fetch_status"] = "skipped_large_rtl"
            return rec
        rtl_out = rtl_dir / Path(rtl_e["name"]).name
        if not rtl_out.exists():
            rtl_bytes = extract_remote_zip_entry(final_url, rtl_e)
            rtl_out.write_bytes(rtl_bytes)
        rec["rtl_path"] = str(rtl_out)

        # 2. power_summary.txt (in memory)
        if "power_summary.txt" in fin_map:
            pwr_bytes = extract_remote_zip_entry(final_url, fin_map["power_summary.txt"])
            rec["total_power"] = _parse_power_bytes(pwr_bytes)

        # 3. feature.json (in memory, discarded immediately after parsing)
        fj_e = fin_map.get("feature.json")
        if fj_e:
            if fj_e["uncomp_size"] <= MAX_FEATURE_JSON_BYTES:
                fj_bytes = extract_remote_zip_entry(final_url, fj_e)
                parsed = _parse_feature_json_bytes(fj_bytes)
                rec.update(parsed)
                del fj_bytes
            else:
                rec["fetch_note"] = f"feature_json_skipped_gt_{MAX_FEATURE_JSON_BYTES}"
    except Exception as exc:
        rec["fetch_status"] = "error"
        rec["fetch_note"] = str(exc)[:200]
    return rec


def fetch_canonical_subset(target_count: int = 600, max_workers: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[CircuitNet3.0 Fetch] Resolving archive URL and reading ZIP CD...")
    req = urllib.request.Request(ZIP_URL, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.url
        total_size = int(r.headers["Content-Length"])

    tail = http_range(final_url, total_size - 65536, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    _, _, _, _, _et, cd_size, cd_offset, _ = struct.unpack_from("<IHHHHIIH", tail, eocd_pos)
    cd_bytes = http_range(final_url, cd_offset, cd_offset + cd_size - 1, timeout=120)
    entries = [e for e in parse_zip_central_directory(cd_bytes) if not e["is_dir"]]

    ds_rtl, aug_rtl = {}, {}
    ds_final: dict[str, dict] = {}
    for e in entries:
        parts = e["name"].split("/")
        if len(parts) < 4:
            continue
        grp, sub = parts[1], parts[2]
        if grp == "dataset" and sub == "RTL":
            k, clk = rtl_canonical_key(parts[-1])
            if k:
                ds_rtl[k] = {**e, "clk_port": clk}
        elif grp == "dataset_augment" and sub == "RTL":
            k, clk = rtl_canonical_key(parts[-1])
            if k:
                aug_rtl[k] = {**e, "clk_port": clk}
        elif grp == "dataset" and sub == "Final":
            k, is_mut = final_canonical_key(parts[3])
            if not is_mut:
                ds_final.setdefault(k, {})[parts[-1]] = e

    all_rtl = {**aug_rtl, **ds_rtl}
    matched_keys = sorted(set(all_rtl) & set(ds_final))
    # Prioritize designs whose feature.json fits safely under MAX_FEATURE_JSON_BYTES
    eligible = [
        k for k in matched_keys
        if "feature.json" in ds_final[k]
        and "power_summary.txt" in ds_final[k]
        and all_rtl[k]["uncomp_size"] <= MAX_RTL_BYTES
        and ds_final[k]["feature.json"]["uncomp_size"] <= MAX_FEATURE_JSON_BYTES
    ]
    print(
        f"  Canonical matched={len(matched_keys)}, eligible(rtl<=500KB & feature.json<=18MB)={len(eligible)}"
    )

    if target_count >= len(eligible):
        picks = eligible
    else:
        idxs = np.linspace(0, len(eligible) - 1, num=target_count, dtype=int)
        picks = [eligible[i] for i in idxs]

    rtl_dir = RAW_SUBSET_DIR / "rtl"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    TARGETS_CSV.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Fetching {len(picks)} designs with {max_workers} threads (skipping final_netlist.v)...")
    results: list[dict[str, Any]] = []
    ok_cnt = err_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_fetch_one, final_url, k, all_rtl[k], ds_final[k], rtl_dir)
            for k in picks
        ]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            if r["fetch_status"] == "ok":
                ok_cnt += 1
            else:
                err_cnt += 1
            if i % 100 == 0 or i == len(picks):
                print(f"    Progress: {i}/{len(picks)} (ok={ok_cnt}, err={err_cnt})")

    results.sort(key=lambda r: r["design_key"])
    fieldnames = list(results[0].keys()) if results else []
    with TARGETS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    rtl_disk_bytes = sum(p.stat().st_size for p in rtl_dir.glob("*") if p.is_file())
    elapsed = time.perf_counter() - t0
    summary = {
        "total_canonical_matched": len(matched_keys),
        "eligible_within_caps": len(eligible),
        "requested": target_count,
        "fetched_ok": ok_cnt,
        "errors_or_skipped": err_cnt,
        "rtl_disk_mb": round(rtl_disk_bytes / (1024 * 1024), 2),
        "targets_csv": str(TARGETS_CSV),
        "elapsed_seconds": round(elapsed, 1),
    }
    print(f"[CircuitNet3.0 Fetch] Done in {elapsed:.1f}s | ok={ok_cnt}, err={err_cnt}, rtl_disk={summary['rtl_disk_mb']} MB")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    fetch_canonical_subset(target_count=args.count, max_workers=args.workers)
