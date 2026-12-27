# Data Quality Audit Report — Engine 2 Multi-Dataset Pre-Synthesis Pool (`26,968` Validated)

- **Stage & Technology:** **100% Pre-layout Yosys logic synthesis targeting Skywater 130nm (`sky130_fd_sc_hd__tt_025C_1v80`)** — zero post-P&R data.
- **Combined Validated Records:** **`26,968`** (`train=19,108`, `val=3,938`, `test=3,922`)
- **Cross-Split Hash Overlap (`normalized_sha256`):** **`0`** (MetRex held-out `val` and `test` splits frozen; `412` colliding external designs excluded)

## Per-Source Audit & Open-Source Synthesis Breakdown

| Source Dataset | Raw Checked | Validated Added | Notes / Exclusions |
| --- | ---: | ---: | --- |
| `MetRex` (BSD-3-Clause) | 25,868 | **24,029** | `1,075` unverified, `764` excluded (`748` near-dupes + `16` syntax errors) |
| `Pluto_train_Yosys` | 3,200 | **1,672** | Synthesized via `yowasp-yosys` + Sky130; `1,152` dupes/large/overlap, `292` yosys-fail, `84` degenerate |
| `PyraNet_Clean_Sample_Yosys` | 1,200 | **587** | Synthesized via `yowasp-yosys` + Sky130; `324` dupes/large/overlap, `209` yosys-fail, `80` degenerate |
| `Pluto_yosys_sky130` (BSD-3-Clause) | 464 | **259** | Verified `area_um2` + `delay_ns` + `yowasp-yosys` `cell_count`; `202` dupes/overlap |
| `BuggyVerilog_Fixed_Yosys` (Apache-2.0) | 1,200 | **187** | Reconstructed clean fixes synthesized via `yowasp-yosys` + Sky130; `955` dupes/overlap |
| `VerilogEval_v2_Yosys` (MIT) | 156 | **114** | Synthesized via `yowasp-yosys` + Sky130; `17` yosys-fail, `15` overlap/dupes, `10` degenerate |
| `RTL_PPA_Reviewed_Yosys` (MIT) | 41 | **33** | Synthesized via `yowasp-yosys` + Sky130; `7` dupes/large, `1` yosys-fail |
| `RTLLM_Yosys` (`verified_*.v`) | 50 | **31** | Synthesized via `yowasp-yosys` + Sky130; `14` dupes/large, `5` yosys-fail |
| `VeriBugBench_CleanOrigins_Yosys` (MIT) | 91 | **29** | Synthesized via `yowasp-yosys` + Sky130; `60` dupes/large, `2` yosys-fail |
| `RTL_Augmented_v3_Yosys` (MIT) | 213 | **27** | Synthesized via `yowasp-yosys` + Sky130; `110` dupes/large, `75` yosys-fail |

## Target Coverage (Compatible Pre-Synthesis Units Only)
- `cell_count` (Sky130 standard cells): **`26,968`**
- `area_um2` (`µm²`, Sky130 `sky130_fd_sc_hd`): **`26,968`**
- `delay_ns` (`ns`, MetRex + Pluto `yosys-sky130`): **`24,288`**
- `static_power_nw` (`nW`, MetRex PVT corner only): **`24,029`**
