"""Detailed CircuitNet 3.0 zip inventory + lightweight representative sampler.

Reads the remote ZIP central directory (8.29 MB) via HTTP Range requests and
extracts only small RTL + feature.json + power_summary.txt files for a
representative sample of designs (well under 10 MB total).
"""
from __future__ import annotations

import json
import struct
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import sys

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


def run_circuitnet3_audit(sample_per_split: int = 25) -> dict:
    url = "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0/resolve/main/circuitNetv3.zip"
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.url
        total_size = int(r.headers["Content-Length"])

    tail_size = min(65536, total_size)
    tail = http_range(final_url, total_size - tail_size, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    _, _, _, _, entries_total, cd_size, cd_offset, _ = struct.unpack_from(
        "<IHHHHIIH", tail, eocd_pos
    )
    cd_bytes = http_range(final_url, cd_offset, cd_offset + cd_size - 1, timeout=120)
    entries = parse_zip_central_directory(cd_bytes)
    files = [e for e in entries if not e["is_dir"]]

    # Explore exact sub-directory structure
    lvl3_counts = Counter()
    lvl3_bytes = Counter()
    sample_paths = defaultdict(list)

    # Index by dataset group ('dataset' vs 'dataset_augment')
    groups = {
        "dataset": {
            "rtl": {},
            "netlist": {},
            "final": defaultdict(dict),
            "other": Counter(),
        },
        "dataset_augment": {
            "rtl": {},
            "netlist": {},
            "final": defaultdict(dict),
            "other": Counter(),
        },
    }

    for e in files:
        parts = e["name"].split("/")
        # parts[0] = 'circuitNetv3', parts[1] = 'dataset' | 'dataset_augment', parts[2] = sub
        prefix3 = "/".join(parts[:3]) if len(parts) >= 3 else "/".join(parts)
        lvl3_counts[prefix3] += 1
        lvl3_bytes[prefix3] += e["uncomp_size"]
        if len(sample_paths[prefix3]) < 3:
            sample_paths[prefix3].append(e["name"])

        if len(parts) < 4 or parts[1] not in groups:
            continue
        grp = groups[parts[1]]
        sub = parts[2]
        sub_l = sub.lower()
        if sub_l == "rtl" and e["name"].lower().endswith((".v", ".sv")):
            did = Path(e["name"]).stem
            grp["rtl"][did] = e
        elif sub_l == "netlist" and e["name"].lower().endswith(".v"):
            did = Path(e["name"]).stem
            grp["netlist"][did] = e
        elif sub_l == "final":
            # Expect circuitNetv3/dataset/Final/<design_id>/<artifact>
            did = parts[3]
            fname = parts[-1]
            grp["final"][did][fname] = e
        else:
            grp["other"][sub] += 1

    group_stats = {}
    sample_manifest = []
    total_extracted_bytes = 0
    sample_dir = RAW_DIR / "circuitnet3_sample"

    for gname, gdata in groups.items():
        rtl_ids = set(gdata["rtl"].keys())
        net_ids = set(gdata["netlist"].keys())
        final_ids = set(gdata["final"].keys())
        has_feat = {d for d, fm in gdata["final"].items() if "feature.json" in fm}
        has_pwr = {d for d, fm in gdata["final"].items() if "power_summary.txt" in fm}
        has_fnet = {d for d, fm in gdata["final"].items() if "final_netlist.v" in fm}
        complete = sorted(rtl_ids & has_feat & has_pwr)

        # Also check fuzzy/prefix match if exact fails
        artifact_counts = Counter()
        for did, fm in gdata["final"].items():
            for fn in fm:
                artifact_counts[fn] += 1

        # Extract small representative sample (RTL + feature.json + power_summary.txt)
        picks = []
        if complete:
            step = max(1, len(complete) // sample_per_split)
            picks = complete[::step][:sample_per_split]

        for did in picks:
            d_out = sample_dir / gname / did
            d_out.mkdir(parents=True, exist_ok=True)
            rec = {"group": gname, "design_id": did, "files": {}}
            try:
                rtl_e = gdata["rtl"][did]
                rec["rtl_zip_path"] = rtl_e["name"]
                rec["rtl_uncomp_size"] = rtl_e["uncomp_size"]
                if rtl_e["uncomp_size"] <= 500_000:
                    rtl_p = d_out / Path(rtl_e["name"]).name
                    if not rtl_p.exists():
                        data = extract_remote_zip_entry(final_url, rtl_e)
                        rtl_p.write_bytes(data)
                        total_extracted_bytes += len(data)
                    rec["files"]["rtl"] = str(rtl_p.relative_to(ROOT))
                else:
                    rec["files"]["rtl"] = "skipped_large"

                for fn in ("feature.json", "power_summary.txt"):
                    fe = gdata["final"][did][fn]
                    rec[f"{fn}_size"] = fe["uncomp_size"]
                    if fe["uncomp_size"] <= 1_000_000:
                        fp = d_out / fn
                        if not fp.exists():
                            data = extract_remote_zip_entry(final_url, fe)
                            fp.write_bytes(data)
                            total_extracted_bytes += len(data)
                        rec["files"][fn] = str(fp.relative_to(ROOT))
                    else:
                        rec["files"][fn] = "skipped_large"
                if "final_netlist.v" in gdata["final"][did]:
                    rec["final_netlist_size"] = gdata["final"][did]["final_netlist.v"]["uncomp_size"]
                rec["status"] = "ok"
            except Exception as exc:
                rec["status"] = f"error: {exc}"
            sample_manifest.append(rec)

        group_stats[gname] = {
            "rtl_files": len(rtl_ids),
            "netlist_files": len(net_ids),
            "final_design_dirs": len(final_ids),
            "final_artifact_counts": dict(artifact_counts.most_common(15)),
            "other_subdirs": dict(gdata["other"]),
            "exact_rtl_netlist_overlap": len(rtl_ids & net_ids),
            "exact_rtl_final_overlap": len(rtl_ids & final_ids),
            "designs_with_feature_json": len(has_feat),
            "designs_with_power_summary": len(has_pwr),
            "designs_with_final_netlist": len(has_fnet),
            "complete_exact_rtl_feature_power": len(complete),
            "sample_rtl_names": sorted(list(rtl_ids))[:10],
            "sample_final_names": sorted(list(final_ids))[:10],
            "unmatched_rtl_examples": sorted(list(rtl_ids - final_ids))[:10],
            "unmatched_final_examples": sorted(list(final_ids - rtl_ids))[:10],
        }

    report = {
        "source_url": "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0",
        "archive_size_bytes": total_size,
        "entries_reported_eocd": entries_total,
        "file_count": len(files),
        "total_uncompressed_bytes": sum(e["uncomp_size"] for e in files),
        "level3_file_counts": dict(lvl3_counts.most_common(30)),
        "level3_uncompressed_bytes": dict(lvl3_bytes.most_common(30)),
        "sample_paths_by_level3": dict(sample_paths),
        "groups": group_stats,
        "sample_extracted_count": len(sample_manifest),
        "sample_extracted_bytes": total_extracted_bytes,
        "sample_manifest": sample_manifest,
    }
    INSPECTED_DIR.mkdir(parents=True, exist_ok=True)
    out = INSPECTED_DIR / "circuitnet3_detailed_inventory.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    for g, st in group_stats.items():
        print(f"  [{g}] rtl={st['rtl_files']}, net={st['netlist_files']}, final={st['final_design_dirs']}, exact_complete={st['complete_exact_rtl_feature_power']}")
    print(f"  Sampled {len(sample_manifest)} designs, extracted {total_extracted_bytes/1024:.1f} KB")
    return report


if __name__ == "__main__":
    run_circuitnet3_audit(sample_per_split=25)
