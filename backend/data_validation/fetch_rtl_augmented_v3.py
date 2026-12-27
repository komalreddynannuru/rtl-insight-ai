"""Selectively fetch source .v files & bug diff.patch files from architect-ubc-capstone/rtl-augmented-v3 (MIT)."""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.data_validation.fetch_hwe_pairs import _apply_unified_diff
from backend.rtl_parser import parse_rtl_source

OUT_JSONL = ROOT / "datasets" / "raw" / "rtl_augmented_v3" / "extracted_pairs.jsonl"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()


def fetch_all() -> dict[str, Any]:
    info = json.loads(_get("https://huggingface.co/api/datasets/architect-ubc-capstone/rtl-augmented-v3").decode("utf-8"))
    sibs = [s["rfilename"] for s in (info.get("siblings") or [])]

    # Map design_folder -> list of source .v paths
    src_by_proj: dict[str, list[str]] = {}
    patches_by_proj: dict[str, list[str]] = {}
    for p in sibs:
        proj = p.split("/")[0]
        if "/source/" in p and p.endswith((".v", ".sv")) and not p.endswith(("_tb.v", "_tb.sv")):
            src_by_proj.setdefault(proj, []).append(p)
        elif "/bugs/" in p and p.endswith("/diff.patch"):
            patches_by_proj.setdefault(proj, []).append(p)

    # Fetch source files per project (only projects that have patches or up to 200 standalone sources)
    target_projs = sorted(set(src_by_proj.keys()))
    src_cache: dict[str, str] = {}

    def _fetch_file(rel: str) -> tuple[str, str | None]:
        url = f"https://huggingface.co/datasets/architect-ubc-capstone/rtl-augmented-v3/resolve/main/{urllib.parse.quote(rel)}"
        try:
            txt = _get(url).decode("utf-8", errors="replace")
            return rel, txt
        except Exception:
            return rel, None

    src_tasks = []
    for proj in target_projs:
        for sp in src_by_proj.get(proj, [])[:5]:
            src_tasks.append(sp)
    patch_tasks = []
    for proj, plist in patches_by_proj.items():
        patch_tasks.extend(plist)

    print(f"[rtl-augmented-v3] Fetching {len(src_tasks)} source files & {len(patch_tasks)} bug patches...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for rel, txt in ex.map(_fetch_file, src_tasks + patch_tasks):
            if txt is not None:
                src_cache[rel] = txt

    records: list[dict[str, Any]] = []
    # 1. Clean sources
    for sp in src_tasks:
        code = src_cache.get(sp)
        if not code:
            continue
        proj = sp.split("/")[0]
        records.append(
            {
                "kind": "source_clean",
                "project": proj,
                "file": sp,
                "bug_category": None,
                "clean_code": code,
                "buggy_code": None,
            }
        )

    # 2. Apply diff.patch against matching source .v file
    patched_ok = 0
    for pp in patch_tasks:
        patch_txt = src_cache.get(pp)
        if not patch_txt:
            continue
        parts = pp.split("/")
        proj = parts[0]
        bug_cat = parts[parts.index("bugs") + 1] if "bugs" in parts else "unknown"
        # Match patched file name from patch header (--- a/... or --- .../file.v)
        m_file = re.search(r"^---\s+(?:a/)?([^\s\t\r\n]+)", patch_txt, flags=re.M)
        cand_name = Path(m_file.group(1)).name if m_file else None
        matched_src = None
        for sp in src_by_proj.get(proj, []):
            if cand_name and Path(sp).name == cand_name and sp in src_cache:
                matched_src = src_cache[sp]
                break
        if matched_src is None and src_by_proj.get(proj):
            sp0 = src_by_proj[proj][0]
            matched_src = src_cache.get(sp0)
        if not matched_src:
            continue
        buggy = _apply_unified_diff(matched_src, patch_txt)
        if not buggy or buggy == matched_src:
            # Try reversing if patch was buggy->clean
            continue
        patched_ok += 1
        records.append(
            {
                "kind": "bug_pair",
                "project": proj,
                "file": pp,
                "bug_category": bug_cat,
                "clean_code": matched_src,
                "buggy_code": buggy,
            }
        )

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary = {"clean_sources": len([r for r in records if r["kind"] == "source_clean"]), "bug_pairs": patched_ok}
    print("[rtl-augmented-v3] Summary:", summary)
    return summary


if __name__ == "__main__":
    fetch_all()
