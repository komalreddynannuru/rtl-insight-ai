# Data Quality Report: HWE-bench (v1.1)

- **Role / Candidate Engine:** Engine 1 — RTL Defect Detection
- **Official Sources:**
  - Dataset: `https://huggingface.co/datasets/henryen/hwe-bench` (`hwe_bench_full.jsonl`, 14.73 MB)
  - Code/harness: `https://github.com/pku-liang/hwe-bench`
- **License:** Apache-2.0 (inherits upstream repository licenses for referenced hardware projects)
- **Audit Mode:** Full JSONL metadata inspection (no cloning of the 6 upstream hardware repositories or Docker images)
- **Suitability Verdict:** **NOT DIRECTLY SUITABLE for standalone RTL-file classification** (strong future source for *real-world bug taxonomy* or patch-diff analysis, but lacks bundled standalone RTL files and requires Docker + huge upstream repos for fail-to-pass reproduction)

## 1. Actual Measured Counts

| Metric | Measured Value |
| --- | ---: |
| Original JSONL rows | 417 |
| JSON parse errors | 0 |
| Duplicate IDs | 0 |
| Missing `test_patch` | 330 |
| Missing `prepare_script` | 128 |
| Missing `body` (PR description) | 19 |
| Standalone RTL files bundled in dataset | **0** (contains git diffs / `fix_patch` + `tb_script` only) |
| Corrupted / unreadable RTL count | Not Evaluated (no standalone RTL files bundled) |
| RTL parsing success rate | Not Evaluated (no standalone RTL files bundled) |
| RTL-to-report matching rate | Not Applicable |
| Outlier statistics | Not Evaluated |
| Final training-eligible sample count (direct RTL classifier) | **0** |

## 2. Repository & File-Type Breakdown

**Repositories (6 total, 417 real-world bug-fix PRs):**
- `opentitan`: 245
- `XiangShan`: 54
- `ibex`: 35
- `cva6`: 35
- `rocket-chip`: 32
- `caliptra-rtl`: 16

**File extensions modified in `fix_patch` (count of patch file entries):**
`.sv`: 1,118 | `.scala`: 285 | `.hjson`: 143 | `.md`: 69 | `.tpl`: 66 | `<noext>`: 54 | `.core`: 35 | `.svh`: 33 | `.c`: 32 | `.h`: 26 | `.rst`: 25 | `.patch`: 24 | `.py`: 17 | `.waiver`: 16 | `.yml`: 7 | `.rdl`: 6 | `.vlt`: 5 | `.sh`: 4 | `.v`: 4 | `.s`: 3.

## 3. Classification & Limitations

- **Record Status:** All 417 records classified as **Unverified / Excluded for standalone RTL-file ML training** (rich real-world defect provenance, but not standalone Verilog/SystemVerilog files).
- **Key Limitations:**
  1. Multi-language hardware repos: significant share is Chisel/Scala (`XiangShan`, `rocket-chip`) and SystemVerilog (`opentitan`, `ibex`, `cva6`, `caliptra-rtl`), plus non-RTL metadata files.
  2. Reconstructing pre-fix and post-fix full RTL files requires cloning 6 large upstream git repositories at historical commits (impractical within 7.66 GB free disk space on this laptop).
  3. Only 4 `.v` patch entries vs. 1,118 `.sv` entries; SystemVerilog features (interfaces, packages, assertions, structs) exceed pure Verilog-2001 parsing.
  4. Reproducing fail-to-pass tests requires Docker and commercial/heavyweight simulators (Docker is not installed).

*Generated artifact:* [hwe_bench_inventory.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/inspected/hwe_bench_inventory.json)
