"""Canonical-key matcher and representative sampler for CircuitNet 3.0.

Matches:
  RTL filename:   <id>.<module_name>.<clk_port>.v   -> canonical key '<id>_<module_name>'
  Final dir name: <id>_<module_name>                -> canonical key '<id>_<module_name>'
  (Augmented Final dir '<id>_<module_name>.eN' is tracked separately and NEVER
   silently matched to the unmutated RTL!)
"""
from __future__ import annotations

import json
import re
import struct
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_pipeline.probe_sources import (
    UA,
    extract_remote_zip_entry,
    http_range,
    parse_zip_central_directory,
)

RAW_DIR = ROOT / "datasets" / "raw"
INSPECTED_DIR = ROOT / "datasets" / "inspected"


def rtl_canonical_key(filename: str) -> tuple[str | None, str | None]:
    """Return (canonical_key, clk_port) from '<id>.<module>.<clk>.v'."""
    stem = Path(filename).name
    if stem.lower().endswith(".v"):
        stem = stem[:-2]
    elif stem.lower().endswith(".sv"):
        stem = stem[:-3]
    parts = stem.split(".")
    if len(parts) >= 3 and parts[0].isdigit():
        clk = parts[-1]
        mod = ".".join(parts[1:-1])
        return f"{parts[0]}_{mod}", clk
    return None, None


def final_canonical_key(dirname: str) -> tuple[str, bool]:
    """Return (base_key, is_augmented_variant) from Final directory name."""
    m = re.match(r"^(.*)\.e(\d+)$", dirname)
    if m:
        return m.group(1), True
    return dirname, False


def netlist_key(filename: str) -> tuple[str | None, bool, str | None]:
    """Parse '<id>.<mod>[.eN].<clk>.v.<suffix>'."""
    bn = Path(filename).name
    m = re.match(r"^(\d+)\.(.+?)(?:\.(e\d+))?\.([^.]+)\.v(?:\.(.+))?$", bn)
    if m:
        return f"{m.group(1)}_{m.group(2)}", bool(m.group(3)), m.group(5)
    return None, False, None


def run(sample_count: int = 40) -> dict:
    url = "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0/resolve/main/circuitNetv3.zip"
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.url
        total_size = int(r.headers["Content-Length"])

    tail = http_range(final_url, total_size - 65536, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    _, _, _, _, entries_total, cd_size, cd_offset, _ = struct.unpack_from(
        "<IHHHHIIH", tail, eocd_pos
    )
    cd_bytes = http_range(final_url, cd_offset, cd_offset + cd_size - 1, timeout=120)
    entries = [e for e in parse_zip_central_directory(cd_bytes) if not e["is_dir"]]

    ds_rtl, aug_rtl = {}, {}
    ds_rtl_unparsed, aug_rtl_unparsed = [], []
    ds_final, aug_final_base, aug_final_mut = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    ds_netlist_keys, aug_netlist_base, aug_netlist_mut = set(), set(), set()

    for e in entries:
        parts = e["name"].split("/")
        if len(parts) < 4:
            continue
        grp, sub = parts[1], parts[2]
        if grp == "dataset" and sub == "RTL":
            k, clk = rtl_canonical_key(parts[-1])
            if k:
                ds_rtl[k] = {**e, "clk_port": clk}
            else:
                ds_rtl_unparsed.append(e["name"])
        elif grp == "dataset_augment" and sub == "RTL":
            k, clk = rtl_canonical_key(parts[-1])
            if k:
                aug_rtl[k] = {**e, "clk_port": clk}
            else:
                aug_rtl_unparsed.append(e["name"])
        elif grp == "dataset" and sub == "Final":
            k, is_mut = final_canonical_key(parts[3])
            ds_final[k][parts[-1]] = e
        elif grp == "dataset_augment" and sub == "Final":
            k, is_mut = final_canonical_key(parts[3])
            if is_mut:
                aug_final_mut[parts[3]][parts[-1]] = e
            else:
                aug_final_base[k][parts[-1]] = e
        elif grp == "dataset" and sub == "Netlist":
            k, is_mut, _ = netlist_key(parts[-1])
            if k:
                ds_netlist_keys.add(k)
        elif grp == "dataset_augment" and sub == "Netlist":
            k, is_mut, _ = netlist_key(parts[-1])
            if k:
                (aug_netlist_mut if is_mut else aug_netlist_base).add(k)

    # Combine unique canonical RTL map (prefer dataset/RTL over dataset_augment/RTL)
    all_rtl = {**aug_rtl, **ds_rtl}
    matched_ds_internal = sorted(set(ds_rtl) & set(ds_final))
    matched_all_rtl_to_ds_final = sorted(set(all_rtl) & set(ds_final))
    matched_aug_base = sorted(set(aug_rtl) & set(aug_final_base))
    rtl_overlap_ds_vs_aug = len(set(ds_rtl) & set(aug_rtl))
    ds_rtl_only = len(set(ds_rtl) - set(aug_rtl))

    # Extract representative sample from matched_all_rtl_to_ds_final (unmutated canonical matches!)
    # Prioritize dataset/RTL internal matches first, evenly spaced
    pool = matched_ds_internal if len(matched_ds_internal) >= sample_count else matched_all_rtl_to_ds_final
    step = max(1, len(pool) // sample_count)
    picks = pool[::step][:sample_count]

    sample_dir = RAW_DIR / "circuitnet3_sample"
    manifest = []
    extracted_bytes = 0
    for key in picks:
        rtl_e = all_rtl[key]
        rtl_src_group = "dataset" if key in ds_rtl else "dataset_augment"
        fin_map = ds_final[key]
        d_out = sample_dir / key
        d_out.mkdir(parents=True, exist_ok=True)
        rec = {
            "design_key": key,
            "rtl_source_group": rtl_src_group,
            "clk_port": rtl_e["clk_port"],
            "rtl_zip_path": rtl_e["name"],
            "rtl_size_bytes": rtl_e["uncomp_size"],
            "final_netlist_size_bytes": fin_map["final_netlist.v"]["uncomp_size"]
            if "final_netlist.v" in fin_map
            else None,
            "files": {},
        }
        try:
            if rtl_e["uncomp_size"] <= 500_000:
                rp = d_out / Path(rtl_e["name"]).name
                if not rp.exists():
                    data = extract_remote_zip_entry(final_url, rtl_e)
                    rp.write_bytes(data)
                    extracted_bytes += len(data)
                rec["files"]["rtl"] = str(rp.relative_to(ROOT))
            for fn in ("feature.json", "power_summary.txt"):
                fe = fin_map.get(fn)
                if fe and fe["uncomp_size"] <= 1_000_000:
                    fp = d_out / fn
                    if not fp.exists():
                        data = extract_remote_zip_entry(final_url, fe)
                        fp.write_bytes(data)
                        extracted_bytes += len(data)
                    rec["files"][fn] = str(fp.relative_to(ROOT))
                    rec[f"{fn}_size_bytes"] = fe["uncomp_size"]
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = f"error: {exc}"
        manifest.append(rec)

    summary = {
        "source_url": "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0",
        "archive_size_bytes": total_size,
        "dataset_rtl_parsed": len(ds_rtl),
        "dataset_rtl_unparsed": len(ds_rtl_unparsed),
        "dataset_rtl_unparsed_examples": ds_rtl_unparsed[:5],
        "dataset_augment_rtl_parsed": len(aug_rtl),
        "dataset_augment_rtl_unparsed": len(aug_rtl_unparsed),
        "dataset_augment_rtl_unparsed_examples": aug_rtl_unparsed[:5],
        "unique_canonical_rtl_union": len(all_rtl),
        "rtl_overlap_dataset_and_augment": rtl_overlap_ds_vs_aug,
        "dataset_rtl_only": ds_rtl_only,
        "dataset_final_dirs": len(ds_final),
        "dataset_augment_final_base_dirs": len(aug_final_base),
        "dataset_augment_final_mutated_e_dirs": len(aug_final_mut),
        "dataset_netlist_unique_keys": len(ds_netlist_keys),
        "dataset_augment_netlist_base_keys": len(aug_netlist_base),
        "dataset_augment_netlist_mutated_keys": len(aug_netlist_mut),
        "matched_dataset_rtl_to_dataset_final": len(matched_ds_internal),
        "matched_all_rtl_union_to_dataset_final": len(matched_all_rtl_to_ds_final),
        "matched_dataset_augment_rtl_to_base_final": len(matched_aug_base),
        "unmatched_dataset_final_count": len(set(ds_final) - set(all_rtl)),
        "unmatched_dataset_final_examples": sorted(list(set(ds_final) - set(all_rtl)))[:10],
        "sample_extracted_count": len(manifest),
        "sample_extracted_bytes": extracted_bytes,
        "sample_pool_used": "dataset_internal" if len(matched_ds_internal) >= sample_count else "rtl_union_to_dataset_final",
        "sample_manifest": manifest,
        "raw_matching_note": (
            "dataset_augment/Final contains .eN mutated variants whose corresponding "
            "mutated RTL source files are not stored as .eN files in dataset_augment/RTL. "
            "Only canonical unmutated RTL-to-Final pairs are safe for direct RTL-to-PPA pairing."
        ),
    }
    INSPECTED_DIR.mkdir(parents=True, exist_ok=True)
    out = INSPECTED_DIR / "circuitnet3_canonical_match.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    print(f"  dataset RTL={len(ds_rtl)}, augment RTL={len(aug_rtl)}, union={len(all_rtl)}")
    print(f"  dataset Final={len(ds_final)}, aug Final base={len(aug_final_base)}, aug Final mutated(.eN)={len(aug_final_mut)}")
    print(f"  matched(ds_rtl & ds_final)={len(matched_ds_internal)}, matched(union_rtl & ds_final)={len(matched_all_rtl_to_ds_final)}")
    print(f"  sampled={len(manifest)} designs, extracted={extracted_bytes/1024:.1f} KB")
    return summary


if __name__ == "__main__":
    run(sample_count=40)
