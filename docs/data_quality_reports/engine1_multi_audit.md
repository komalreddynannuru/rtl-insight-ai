# Data Quality Audit Report — Engine 1 Multi-Dataset Defect Detection Pool (`16,322` Validated)

- **Combined Validated Records:** **`16,322`** (`8,565` clean `label=0`, `7,757` defect/bug `label=1`)
- **Unique Leakage-Free Design Groups (`group_id`):** **`6,278`** (`0` normalized SHA-256 duplicates; conflicting cross-source hashes excluded)

## Per-Source Cleaning & Validation Breakdown

| Source Dataset | Raw Audited | Validated Total | Validated Clean (0) | Validated Bug/Mutant (1) | Excluded Reasons |
| --- | ---: | ---: | ---: | ---: | --- |
| `BuggyVerilog_Train` (`WANGNingroci`, Apache-2.0) | 11,108 | **5,813** | 1,917 | 3,896 | `4,886` dupes, `400` syntax_error, `9` conflicting |
| `VeriBugBench_v1` (MIT) | 2,518 | **2,518** | 91 | 2,427 | Deduplicated synthetic mutations + origins |
| `PyraNet_Clean` (24 MB sample) | 3,019 | **2,500** | 2,500 | 0 | `518` dupes, `1` syntax_error |
| `Pluto_Train_Clean` (BSD-3-Clause/Apache) | 2,479 | **2,316** | 2,316 | 0 | `163` dupes |
| `HWE_Bench_RealWorld` (Apache-2.0) | 1,854 | **1,376** | 670 | 706 | `344` syntax_error, `75` conflicting, `51` dupes, `8` size |
| `VeriDebug` (`test` split) | 742 | **719** | 350 | 369 | `19` dupes, `4` syntax_error |
| `RTL_Augmented_v3` (MIT) | 528 | **506** | 206 | 300 | `9` syntax_error, `8` dupes, `3` conflicting, `2` empty |
| `Pluto_Clean` (`yosys-sky130`, BSD-3-Clause) | 232 | **232** | 232 | 0 | Clean reference baselines |
| `VerilogEval_v2_Clean` (MIT) | 156 | **155** | 155 | 0 | `1` dupe |
| `CirFix_Benchmarks` | 114 | **101** | 42 | 59 | `8` dupes, `3` syntax_error, `2` conflicting |
| `RTLLM_Clean` (`verified_*.v`) | 50 | **45** | 45 | 0 | `5` dupes |
| `RTL_PPA_Clean` (`a015kh`, MIT) | 41 | **41** | 41 | 0 | Clean reviewed Verilog |
| *Excluded:* `matthewdelorenzo/dpo_verilog_buggy` (MIT) | 2,774 | **0** | 0 | 0 | `53.1%` syntax errors + `81.2%` `// Bug:` comment leakage |

## Origin & Fault-Family Breakdown
- **Origins:** `clean_reference` (`5,628`), `curated_verilog_bug` (`4,565`), `generated_mutation` (`2,427`), `curated_verilog_fix` (`2,267`), `real_world_commit_bug` (`706`), `real_world_verified_fix` (`670`), `benchmark_student_bug` (`59`).
- **Multi-class Fault Families (`3,096` fault-labeled defects):** `statement_branch` (`1,091`), `expression` (`1,024`), `pointer_index` (`433`), `clock_edge` (`201`), `partselect_slice` (`185`), `assign_io` (`162`).
