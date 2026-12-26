# Data Quality Audit Report — Engine 1 Multi-Dataset Defect Detection Pool

- **Combined Validated Records:** **`6,687`** (`3,126` clean `label=0`, `3,561` defect/bug `label=1`)
- **Unique Leakage-Free Design Groups (`group_id`):** **`2,342`** (`0` normalized SHA-256 duplicates; conflicting cross-source hashes automatically excluded)

## Per-Source Cleaning & Validation Breakdown

| Source Dataset | Raw Audited | Validated Total | Validated Clean (0) | Validated Bug/Mutant (1) | Excluded Reasons |
| --- | ---: | ---: | ---: | ---: | --- |
| `VeriBugBench_v1` (MIT) | 2,518 | **2,518** | 91 | 2,427 | Deduplicated synthetic mutations + origins |
| `HWE_Bench_RealWorld` (Apache-2.0) | 1,854 | **1,376** | 670 | 706 | `344` syntax_error, `75` conflicting hash, `51` dupes, `8` empty/oversized |
| `VeriDebug` (`generative` + `embedding`) | 742 | **719** | 350 | 369 | `19` dupes, `4` syntax_error |
| `CirFix_Benchmarks` | 114 | **101** | 42 | 59 | `8` VeriBugBench dupes, `3` syntax_error, `2` conflicting |
| `Pluto_Train_Clean` (capped diverse subset) | 1,021 | **1,000** | 1,000 | 0 | `21` dupes |
| `PyraNet_Clean` (4 MB sample) | 640 | **500** | 500 | 0 | `140` dupes |
| `Pluto_Clean` (`yosys-sky130`, BSD-3-Clause) | 232 | **232** | 232 | 0 | Clean verified reference baselines |
| `VerilogEval_v2_Clean` (MIT) | 156 | **155** | 155 | 0 | `1` dupe |
| `RTLLM_Clean` (`verified_*.v`) | 50 | **45** | 45 | 0 | `5` dupes |
| `RTL_PPA_Clean` (`a015kh`, MIT) | 41 | **41** | 41 | 0 | Clean reviewed Verilog |

## Origin & Fault-Family Breakdown
- **Origins:** `generated_mutation` (`2,427`), `clean_reference` (`2,106`), `real_world_commit_bug` (`706`), `real_world_verified_fix` (`670`), `curated_verilog_bug` (`369`), `curated_verilog_fix` (`350`), `benchmark_student_bug` (`59`).
- **Multi-class Fault Families (`2,796` fault-labeled defects):** `expression` (`968`), `statement_branch` (`939`), `pointer_index` (`433`), `clock_edge` (`198`), `assign_io` (`134`), `partselect_slice` (`124`).
