"""Extract and audit real-world bug/fix .v/.sv pairs from local HWE-bench JSONL."""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rtl_parser import parse_rtl_source

HWE_JSONL = ROOT / "datasets" / "raw" / "hwe_bench" / "hwe_bench_full.jsonl"
OUT_JSONL = ROOT / "datasets" / "raw" / "hwe_bench" / "extracted_pairs.jsonl"

_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _split_patch_by_file(patch_text: str) -> dict[str, str]:
    files: dict[str, list[str]] = {}
    cur_file: str | None = None
    for line in patch_text.splitlines(keepends=True):
        if line.startswith("diff --git "):
            m = re.search(r" b/(.+)$", line.rstrip("\r\n"))
            cur_file = m.group(1) if m else None
            if cur_file:
                files[cur_file] = [line]
        elif cur_file is not None:
            files[cur_file].append(line)
    return {k: "".join(v) for k, v in files.items()}


def _apply_unified_diff(orig_text: str, file_patch: str) -> str | None:
    orig_lines = orig_text.splitlines(keepends=True)
    patch_lines = file_patch.splitlines(keepends=True)
    out: list[str] = []
    orig_idx = 0
    i = 0
    # Skip header lines until first @@
    while i < len(patch_lines) and not patch_lines[i].startswith("@@ "):
        i += 1
    if i >= len(patch_lines):
        return None

    while i < len(patch_lines):
        hdr = patch_lines[i]
        m = _HUNK_RE.match(hdr)
        if not m:
            i += 1
            continue
        start_old = max(0, int(m.group(1)) - 1)
        if start_old < orig_idx or start_old > len(orig_lines):
            return None
        out.extend(orig_lines[orig_idx:start_old])
        orig_idx = start_old
        i += 1
        while i < len(patch_lines) and not patch_lines[i].startswith("@@ ") and not patch_lines[i].startswith("diff --git "):
            pl = patch_lines[i]
            if pl.startswith("\\ No newline"):
                i += 1
                continue
            if pl.startswith(" "):
                if orig_idx >= len(orig_lines):
                    return None
                # Tolerate minor trailing whitespace mismatch
                if orig_lines[orig_idx].rstrip("\r\n") != pl[1:].rstrip("\r\n"):
                    return None
                out.append(orig_lines[orig_idx])
                orig_idx += 1
            elif pl.startswith("-"):
                if orig_idx >= len(orig_lines):
                    return None
                if orig_lines[orig_idx].rstrip("\r\n") != pl[1:].rstrip("\r\n"):
                    return None
                orig_idx += 1
            elif pl.startswith("+"):
                out.append(pl[1:])
            else:
                return None
            i += 1

    out.extend(orig_lines[orig_idx:])
    return "".join(out)


def _fetch_one(task: tuple[dict[str, Any], str, str]) -> dict[str, Any] | None:
    row, fpath, fpatch = task
    sha = (row.get("base") or {}).get("sha")
    if not sha:
        return None
    url = f"https://raw.githubusercontent.com/{row['org']}/{row['repo']}/{sha}/{fpath}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            before_src = r.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    after_src = _apply_unified_diff(before_src, fpatch)
    if not after_src or before_src == after_src:
        return None
    if len(before_src) > 400_000 or len(after_src) > 400_000:
        return None

    pr_b = parse_rtl_source(before_src, Path(fpath).name)
    pr_a = parse_rtl_source(after_src, Path(fpath).name)
    return {
        "instance_id": f"{row['org']}__{row['repo']}__{row['number']}",
        "org": row["org"],
        "repo": row["repo"],
        "pr_number": row["number"],
        "file_path": fpath,
        "before_parse": pr_b.parse_status,
        "after_parse": pr_a.parse_status,
        "before_norm_sha": pr_b.normalized_sha256,
        "after_norm_sha": pr_a.normalized_sha256,
        "distinct_code": pr_b.normalized_sha256 != pr_a.normalized_sha256,
        "before_code": before_src,
        "after_code": after_src,
    }


def extract_all() -> dict[str, Any]:
    rows = [json.loads(l) for l in HWE_JSONL.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    tasks = []
    for r in rows:
        fmap = _split_patch_by_file(str(r.get("fix_patch") or ""))
        for fp, fpatch in fmap.items():
            # Skip verification testbenches / dv dirs; keep RTL source files
            low = fp.lower()
            if not low.endswith((".v", ".sv")):
                continue
            if "/dv/" in low or "/tb/" in low or low.startswith("dv/") or low.startswith("tb/") or "_tb." in low:
                continue
            tasks.append((r, fp, fpatch))

    print(f"[HWE-bench] Fetching & patching {len(tasks)} RTL files from GitHub Raw...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_fetch_one, tasks):
            if res is not None:
                results.append(res)

    distinct_ok = [
        r for r in results
        if r["distinct_code"]
        and r["before_parse"] in ("ok", "partial_unsupported")
        and r["after_parse"] in ("ok", "partial_unsupported")
    ]
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    summary = {
        "tasks_attempted": len(tasks),
        "fetched_and_patched": len(results),
        "valid_distinct_rtl_pairs": len(distinct_ok),
    }
    print("[HWE-bench] Summary:", summary)
    return summary


if __name__ == "__main__":
    extract_all()
