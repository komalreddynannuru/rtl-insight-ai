"""Reproducible remote metadata probe and lightweight representative sampler.

Follows RTL Insight AI constraints:
- Never downloads huge archives blindly (uses HTTP Range for CircuitNet3.0 zip CD).
- Never modifies or overwrites files in datasets/raw/ once fetched.
- Stores measured inventory metadata in datasets/inspected/.
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets" / "raw"
INSPECTED_DIR = ROOT / "datasets" / "inspected"

UA = {"User-Agent": "rtl-insight-ai-data-audit/1.0"}


def http_get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def http_download(url: str, dest: Path, timeout: int = 120) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        total = 0
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    return total


def http_range(url: str, start: int, end: int, timeout: int = 60) -> bytes:
    headers = {**UA, "Range": f"bytes={start}-{end}"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_zip_central_directory(cd_bytes: bytes) -> list[dict]:
    """Parse ZIP central directory records from raw bytes."""
    entries = []
    pos = 0
    n = len(cd_bytes)
    while pos + 46 <= n:
        sig = struct.unpack_from("<I", cd_bytes, pos)[0]
        if sig != 0x02014B50:
            break
        (
            _ver_made,
            _ver_need,
            flags,
            comp_method,
            _mod_time,
            _mod_date,
            crc32,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            _disk_start,
            _int_attr,
            ext_attr,
            local_off,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_bytes, pos + 4)
        name_start = pos + 46
        name_end = name_start + fname_len
        fname = cd_bytes[name_start:name_end].decode("utf-8", errors="replace")
        extra = cd_bytes[name_end : name_end + extra_len]
        # Parse ZIP64 extra field if needed
        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or local_off == 0xFFFFFFFF:
            epos = 0
            while epos + 4 <= len(extra):
                hid, hsz = struct.unpack_from("<HH", extra, epos)
                epos += 4
                if hid == 0x0001:
                    fpos = epos
                    if uncomp_size == 0xFFFFFFFF and fpos + 8 <= epos + hsz:
                        uncomp_size = struct.unpack_from("<Q", extra, fpos)[0]
                        fpos += 8
                    if comp_size == 0xFFFFFFFF and fpos + 8 <= epos + hsz:
                        comp_size = struct.unpack_from("<Q", extra, fpos)[0]
                        fpos += 8
                    if local_off == 0xFFFFFFFF and fpos + 8 <= epos + hsz:
                        local_off = struct.unpack_from("<Q", extra, fpos)[0]
                        fpos += 8
                    break
                epos += hsz
        entries.append(
            {
                "name": fname,
                "comp_method": comp_method,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_off,
                "crc32": crc32,
                "flags": flags,
                "is_dir": fname.endswith("/"),
            }
        )
        pos = name_end + extra_len + comment_len
    return entries


def extract_remote_zip_entry(final_url: str, entry: dict) -> bytes:
    """Fetch and decompress a single entry from a remote ZIP via HTTP Range."""
    lh_off = entry["local_offset"]
    # Fetch local header + generous margin for filename/extra
    hdr_buf = http_range(final_url, lh_off, lh_off + 255)
    sig = struct.unpack_from("<I", hdr_buf, 0)[0]
    if sig != 0x04034B50:
        raise ValueError(f"Bad local header sig {hex(sig)} for {entry['name']}")
    fname_len, extra_len = struct.unpack_from("<HH", hdr_buf, 26)
    data_off = lh_off + 30 + fname_len + extra_len
    comp_size = entry["comp_size"]
    if comp_size == 0:
        return b""
    comp_data = http_range(final_url, data_off, data_off + comp_size - 1)
    if entry["comp_method"] == 0:
        return comp_data
    if entry["comp_method"] == 8:
        return zlib.decompress(comp_data, -zlib.MAX_WBITS)
    raise ValueError(f"Unsupported compression method {entry['comp_method']} for {entry['name']}")


def inspect_circuitnet3(sample_count: int = 40) -> dict:
    print("[CircuitNet3.0] Probing remote zip central directory...")
    url = "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0/resolve/main/circuitNetv3.zip"
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.url
        total_size = int(r.headers["Content-Length"])

    tail_size = min(65536, total_size)
    tail = http_range(final_url, total_size - tail_size, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError("Could not find ZIP EOCD")
    _, _, _, _, entries_total, cd_size, cd_offset, _ = struct.unpack_from(
        "<IHHHHIIH", tail, eocd_pos
    )
    cd_bytes = http_range(final_url, cd_offset, cd_offset + cd_size - 1, timeout=120)
    entries = parse_zip_central_directory(cd_bytes)
    files = [e for e in entries if not e["is_dir"]]

    # Analyze structure
    top_dirs = Counter()
    ext_counts = Counter()
    total_uncomp = 0
    rtl_files = {}
    netlist_files = {}
    final_by_design = defaultdict(set)
    final_entries_by_design = defaultdict(list)

    for e in files:
        parts = e["name"].split("/")
        prefix = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
        top_dirs[prefix] += 1
        ext = Path(e["name"]).suffix.lower() or "<noext>"
        ext_counts[ext] += 1
        total_uncomp += e["uncomp_size"]

        # Map designs
        if e["name"].startswith("dataset/RTL/") and ext in (".v", ".sv"):
            design_id = Path(e["name"]).stem
            rtl_files[design_id] = e
        elif e["name"].startswith("dataset/Netlist/") and ext == ".v":
            design_id = Path(e["name"]).stem
            netlist_files[design_id] = e
        elif e["name"].startswith("dataset/Final/") and len(parts) >= 4:
            design_id = parts[2]
            fname = parts[-1]
            final_by_design[design_id].add(fname)
            final_entries_by_design[design_id].append(e)

    # Compute exact matching statistics
    rtl_ids = set(rtl_files.keys())
    net_ids = set(netlist_files.keys())
    final_ids = set(final_by_design.keys())
    final_artifact_counts = Counter()
    for did, fset in final_by_design.items():
        for fn in fset:
            final_artifact_counts[fn] += 1

    # Also check how many final designs share RTL stems (e.g. augmented variants)
    all_matched_exact = rtl_ids & final_ids
    has_feature = {d for d, fs in final_by_design.items() if "feature.json" in fs}
    has_power = {d for d, fs in final_by_design.items() if "power_summary.txt" in fs}
    has_final_net = {d for d, fs in final_by_design.items() if "final_netlist.v" in fs}
    complete_designs = sorted(rtl_ids & has_feature & has_power)

    # Sample up to sample_count entries spanning alphabetically & evenly
    sample_ids = []
    if complete_designs:
        step = max(1, len(complete_designs) // sample_count)
        sample_ids = complete_designs[::step][:sample_count]

    # Sample extraction (RTL + feature.json + power_summary.txt only, skip large netlists unless small)
    sample_dir = RAW_DIR / "circuitnet3_sample"
    sample_manifest = []
    extracted_bytes = 0
    for did in sample_ids:
        design_out = sample_dir / did
        design_out.mkdir(parents=True, exist_ok=True)
        rec = {"design_id": did, "files": {}}
        try:
            rtl_e = rtl_files[did]
            rtl_out = design_out / Path(rtl_e["name"]).name
            if not rtl_out.exists() and rtl_e["uncomp_size"] <= 2_000_000:
                data = extract_remote_zip_entry(final_url, rtl_e)
                rtl_out.write_bytes(data)
                extracted_bytes += len(data)
            rec["files"]["rtl"] = str(rtl_out.relative_to(ROOT)) if rtl_out.exists() else "skipped_large"
            rec["rtl_zip_path"] = rtl_e["name"]
            rec["rtl_uncomp_size"] = rtl_e["uncomp_size"]

            for fe in final_entries_by_design[did]:
                bn = Path(fe["name"]).name
                if bn in ("feature.json", "power_summary.txt"):
                    out_p = design_out / bn
                    if not out_p.exists() and fe["uncomp_size"] <= 5_000_000:
                        data = extract_remote_zip_entry(final_url, fe)
                        out_p.write_bytes(data)
                        extracted_bytes += len(data)
                    rec["files"][bn] = str(out_p.relative_to(ROOT)) if out_p.exists() else "skipped_large"
                    rec[f"{bn}_size"] = fe["uncomp_size"]
                elif bn == "final_netlist.v":
                    rec["final_netlist_size"] = fe["uncomp_size"]
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = f"error: {exc}"
        sample_manifest.append(rec)

    summary = {
        "source_url": "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0",
        "archive_name": "circuitNetv3.zip",
        "archive_size_bytes": total_size,
        "entries_reported_eocd": entries_total,
        "entries_parsed": len(entries),
        "file_count": len(files),
        "total_uncompressed_bytes": total_uncomp,
        "top_dirs": dict(top_dirs.most_common(20)),
        "extensions": dict(ext_counts.most_common(20)),
        "rtl_unique_stems": len(rtl_ids),
        "netlist_unique_stems": len(net_ids),
        "final_design_dirs": len(final_ids),
        "final_artifact_counts": dict(final_artifact_counts.most_common(15)),
        "exact_rtl_and_final_overlap": len(all_matched_exact),
        "exact_rtl_and_netlist_overlap": len(rtl_ids & net_ids),
        "designs_with_feature_json": len(has_feature),
        "designs_with_power_summary": len(has_power),
        "designs_with_final_netlist": len(has_final_net),
        "complete_exact_stem_matches_rtl_feature_power": len(complete_designs),
        "sample_rtl_examples": sorted(list(rtl_ids))[:15],
        "sample_final_examples": sorted(list(final_ids))[:15],
        "sample_unmatched_final_examples": sorted(list(final_ids - rtl_ids))[:15],
        "sample_unmatched_rtl_examples": sorted(list(rtl_ids - final_ids))[:15],
        "sample_extracted_count": len(sample_manifest),
        "sample_extracted_bytes": extracted_bytes,
        "sample_manifest": sample_manifest,
    }
    INSPECTED_DIR.mkdir(parents=True, exist_ok=True)
    out_json = INSPECTED_DIR / "circuitnet3_zip_inventory.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CircuitNet3.0] Done. files={len(files)}, rtl={len(rtl_ids)}, final={len(final_ids)}, exact_complete={len(complete_designs)}, sampled={len(sample_manifest)} ({extracted_bytes} bytes)")
    return summary


def inspect_hwebench() -> dict:
    print("[HWE-bench] Downloading full JSONL metadata (14.7 MB)...")
    raw_dir = RAW_DIR / "hwe_bench"
    jsonl_path = raw_dir / "hwe_bench_full.jsonl"
    url = "https://huggingface.co/datasets/henryen/hwe-bench/resolve/main/hwe_bench_full.jsonl"
    size = http_download(url, jsonl_path, timeout=120)
    rows = []
    parse_errors = 0
    with open(jsonl_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors += 1

    keys = Counter()
    repos = Counter()
    missing = Counter()
    ids = []
    for r in rows:
        for k, v in r.items():
            keys[k] += 1
            if v is None or (isinstance(v, str) and not v.strip()):
                missing[k] += 1
        repos[str(r.get("repo", r.get("repository", "<unknown>")))] += 1
        ids.append(str(r.get("instance_id", r.get("id", ""))))

    # Inspect language mentions in fix_patch filenames
    patch_exts = Counter()
    for r in rows:
        patch = str(r.get("fix_patch", ""))
        for m in re.findall(r"^\+\+\+ b/([^\s]+)", patch, flags=re.MULTILINE):
            patch_exts[Path(m).suffix.lower() or "<noext>"] += 1

    dup_ids = len(ids) - len(set(ids))
    summary = {
        "source_url": "https://huggingface.co/datasets/henryen/hwe-bench",
        "file_size_bytes": size,
        "total_rows": len(rows),
        "json_parse_errors": parse_errors,
        "duplicate_ids": dup_ids,
        "fields": dict(keys),
        "missing_counts": dict(missing),
        "repo_distribution": dict(repos.most_common()),
        "fix_patch_file_extensions": dict(patch_exts.most_common(20)),
        "sample_record_keys_and_lengths": {
            k: (len(str(v)) if not isinstance(v, (int, float, bool)) else v)
            for k, v in (rows[0].items() if rows else [])
        },
        "sample_instance_ids": ids[:10],
    }
    (INSPECTED_DIR / "hwe_bench_inventory.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[HWE-bench] Done. rows={len(rows)}, dups={dup_ids}, repos={len(repos)}")
    return summary


def inspect_verimm_and_deepcircuitx() -> dict:
    print("[VeriMM & DeepCircuitX] Probing remote docs/metadata...")
    out = {"verimm": {}, "deepcircuitx": {}}
    # VeriMM README + annotations dir
    try:
        readme = http_get_text("https://raw.githubusercontent.com/WAVE-AT-IDEA/VeriMM-Dataset/main/README.md")
        ann_raw = http_get_text("https://api.github.com/repos/WAVE-AT-IDEA/VeriMM-Dataset/contents/annotations")
        ann = json.loads(ann_raw)
        lic_idx = readme.lower().find("## license")
        org_idx = readme.lower().find("## dataset organization")
        stat_idx = readme.lower().find("## dataset statistics")
        out["verimm"] = {
            "source_url": "https://github.com/WAVE-AT-IDEA/VeriMM-Dataset",
            "annotations_dir": [(x["name"], x["type"], x["size"]) for x in ann] if isinstance(ann, list) else str(ann)[:300],
            "statistics_snippet": readme[stat_idx : stat_idx + 1200] if stat_idx != -1 else "Not found",
            "organization_snippet": readme[org_idx : org_idx + 1200] if org_idx != -1 else "Not found",
            "license_snippet": readme[lic_idx : lic_idx + 600] if lic_idx != -1 else "Not found",
        }
    except Exception as e:
        out["verimm"] = {"error": str(e)}

    # DeepCircuitX GitBook
    try:
        html = http_get_text("https://zeju.gitbook.io/lcm-team/deepcircuitx/introduction-of-our-dataset")
        links = sorted(
            set(
                re.findall(
                    r'https?://[^\s"\'<>\\]*(?:huggingface|github|zenodo|drive\.google|modelscope|pan\.baidu)[^\s"\'<>\\]*',
                    html,
                )
            )
        )
        text = re.sub(r"<script.*?</script>", " ", html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        out["deepcircuitx"] = {
            "source_url": "https://zeju.gitbook.io/lcm-team/deepcircuitx/introduction-of-our-dataset",
            "github_umbrella": "https://github.com/cure-lab/LCM-Dataset",
            "paper": "https://arxiv.org/abs/2502.18297",
            "external_links_found": links[:25],
            "page_text_excerpt": text[:2500],
        }
    except Exception as e:
        out["deepcircuitx"] = {"error": str(e)}

    (INSPECTED_DIR / "verimm_deepcircuitx_probe.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("[VeriMM & DeepCircuitX] Done.")
    return out


def clone_veribugbench() -> dict:
    print("[VeriBugBench] Shallow cloning wndif/VeriBugBench (~51 MB)...")
    dest = RAW_DIR / "veribugbench"
    if not (dest / ".git").exists():
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/wndif/VeriBugBench.git", str(dest)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed: {res.stderr}")
    total_files = 0
    total_bytes = 0
    for root, dirs, files in os.walk(dest):
        if ".git" in dirs:
            dirs.remove(".git")
        for fn in files:
            p = Path(root) / fn
            total_files += 1
            total_bytes += p.stat().st_size
    info = {
        "source_url": "https://github.com/wndif/VeriBugBench",
        "local_path": str(dest.relative_to(ROOT)),
        "total_files_excl_git": total_files,
        "total_bytes_excl_git": total_bytes,
    }
    (INSPECTED_DIR / "veribugbench_clone_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(f"[VeriBugBench] Done. files={total_files}, size={total_bytes/1024/1024:.2f} MB")
    return info


if __name__ == "__main__":
    import sys
    targets = set(sys.argv[1:]) or {"circuitnet3", "hwebench", "verimm_dcx", "veribugbench"}
    if "circuitnet3" in targets:
        inspect_circuitnet3(sample_count=40)
    if "hwebench" in targets:
        inspect_hwebench()
    if "verimm_dcx" in targets:
        inspect_verimm_and_deepcircuitx()
    if "veribugbench" in targets:
        clone_veribugbench()
