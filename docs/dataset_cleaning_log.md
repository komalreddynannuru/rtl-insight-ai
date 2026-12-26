# Dataset Cleaning Log

Chronological log of all data-quality actions, exclusions, and discoveries executed during Stage 1. All raw artifacts remain untouched in `datasets/raw/`.

| Timestamp (UTC) | Dataset | Action / Finding | Counts / Impact | Reason |
| --- | --- | --- | --- | --- |
| 2026-12-26 | Environment | Pre-download system check | RAM: 16 GB (~3.6 GB free), Disk free: 8.59 GB (7.66 GB after sampling), no `iverilog`/`yosys`/`docker` | Enforced lightweight sampling & pure-Python parser |
| 2026-12-26 | CircuitNet 3.0 | Probed `circuitNetv3.zip` Central Directory via HTTP Range (8.29 MB) | 47,661 files; **13.55 GiB uncompressed** | Avoided downloading/unzipping archive larger than free disk space |
| 2026-12-26 | CircuitNet 3.0 | Fixed canonical RTL-to-Final filename mapping (`<id>.<mod>.<clk>.v` ↔ `<id>_<mod>`) | `union_rtl` ∩ `dataset/Final` = **2,004 / 2,004 (100%)** | Initial exact-stem match gave 0 due to `.` vs `_` and clock-port suffix |
| 2026-12-26 | CircuitNet 3.0 | Excluded `.eN` augmented `Final/` dirs from direct RTL pairing | 8,301 `.eN` dirs excluded | Mutated `.eN` RTL sources are not stored separately in `dataset_augment/RTL/` |
| 2026-12-26 | CircuitNet 3.0 | Sampled 40 canonical designs (9.26 MB) & audited `feature.json` + `power_summary.txt` | **38 Validated**, 2 Unverified (`partial_unsupported`), 0 Excluded | Verified `total_power`, `cell_count`, `max_at`, `wns`, `tns`, `max/mean_cell_delay`; confirmed NO `area` field and NO embedded unit strings |
| 2026-12-26 | VeriBugBench v1.0 | Initial heuristic audit of `buggy_versions/` (`vfiles[:1]`) | 799 files → caught **265 exact duplicates** and **13 conflicting-label hashes** | Multi-file projects caused naive `vfiles[:1]` to grab unmodified files labeled `buggy` — discarded that scan in favor of authoritative `metadata/instances.csv` |
| 2026-12-26 | VeriBugBench v1.0 | Switched to authoritative `metadata/instances.csv` (2,608 rows) + deduplicated `*_origin.v` baselines | 2,535 audited → **2,518 Validated** (`2,427` mutants, `91` clean), **2 Unverified**, **15 Excluded** | 165 mutant paths missing from checkout (`len <= 242`); 15 exact duplicates excluded; 1 conflicting hash pair (`sram_controller_AssignN2B_673_181::origin` vs `sram_controller_EdgeDelete_1166_0::mutant`) marked `Unverified` |
| 2026-12-26 | HWE-bench v1.1 | Downloaded & audited `hwe_bench_full.jsonl` (14.73 MB) | 417 rows, 0 parse errors, 0 dup IDs, **0 standalone RTL files** | Patch-diff benchmark spanning 6 large repos (`opentitan`, `XiangShan`, `ibex`, `cva6`, `rocket-chip`, `caliptra-rtl`) |
| 2026-12-26 | VeriMM | Remote README + GitHub API inspection | 57,304 documented designs; 200 JSONL chunks; 735.4 MB repo (not cloned) | Code-generation dataset with no bug labels |
| 2026-12-26 | DeepCircuitX | Remote GitBook + `cure-lab/LCM-Dataset` inspection | Umbrella repo contains only `README.md`; no direct PPA archive URL found | Marked Blocked / Not Currently Usable |
| 2026-12-26 | TRACE | Web search verification | No verified standalone RTL-to-PPA dataset located | Marked Unverified / Not Suitable |

## 2026-12-27 — MetRex Pre-Synthesis Dataset Audit

- User requested switching Engine 2 from post-P&R (`CircuitNet 3.0`) to true **pre-synthesis** metrics.
- Researched candidates (`scale-lab/MetRex`, `makyash/RTL-PP`, `weiber2002/ICRTL`, `hkust-zhiyao/RTL-Timer`, `CircuitNet 3.0 dataset/Netlist/`):
  - `RTL-PP` (`makyash/RTL-PP`) contained code/graph/instruction text without numeric PPA targets.
  - `scale-lab/MetRex` (BSD-3-Clause, `136.7 MB`) contained `25,868` Verilog modules with Yosys + Skywater 130nm pre-layout synthesis labels (`cell_count`, `area_um2`, `delay_ns`, `static_power_nw`).
- Streamed & audited all `25,868` rows in `189.1s`: **`24,029` Validated**, `1,075` Unverified (`794` unsupported SV/macros, `281` degenerate single-cell synthesis), `764` Excluded (`748` near-duplicate normalized RTL, `16` syntax errors); `0` missing/non-positive targets; `0` split leakage.
- Free disk remaining: `5.60 GB`.
- **Status:** Stopped at Training Approval Gate for MetRex Engine 2 retraining.
