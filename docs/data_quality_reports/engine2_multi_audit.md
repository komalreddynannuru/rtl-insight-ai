# Data Quality Audit Report — Engine 2 Multi-Dataset Pre-Synthesis Pool (`25,603` Validated)

- **Stage & Technology:** **Pre-layout Yosys logic synthesis targeting Skywater 130nm (`sky130_fd_sc_hd__tt_025C_1v80`)**
- **Combined Validated Records:** **`25,603`** (`train=18,014`, `val=3,805`, `test=3,784`)
- **Cross-Split Hash Overlap (`normalized_sha256`):** **`0`** (MetRex held-out `val` and `test` splits frozen; `209` colliding external designs excluded)

## Per-Source Audit & Open-Source Synthesis Breakdown

| Source Dataset | Raw Checked | Validated Added | Notes / Exclusions |
| --- | ---: | ---: | --- |
| `MetRex` (BSD-3-Clause) | 25,868 | **24,029** | `1,075` unverified, `764` excluded (`748` near-dupes + `16` syntax errors) |
| `Pluto_train_Yosys` | 1,500 | **704** | Synthesized via `yowasp-yosys` + Sky130; `697` dupes/MetRex-overlap, `56` yosys-fail, `43` single-cell |
| `Pluto_yosys_sky130` (BSD-3-Clause) | 464 | **359** | Verified `area_um2` + `delay_ns` + `yowasp-yosys` `cell_count`; `102` dupes/overlap |
| `PyraNet_Clean_Sample_Yosys` | 500 | **251** | Synthesized via `yowasp-yosys` + Sky130; `128` dupes/overlap, `78` yosys-fail, `43` single-cell |
| `VerilogEval_v2_Yosys` (MIT) | 156 | **127** | Synthesized via `yowasp-yosys` + Sky130; `18` SV/yosys-fail, `10` single-cell, `1` dupe |
| `VeriBugBench_CleanOrigins_Yosys` (MIT) | 91 | **53** | Synthesized via `yowasp-yosys` + Sky130; `31` multi-file deps, `6` overlap |
| `RTLLM_Yosys` (`verified_*.v`) | 50 | **42** | Synthesized via `yowasp-yosys` + Sky130; `6` yosys-fail, `2` single-cell |
| `RTL_PPA_Reviewed_Yosys` (MIT) | 41 | **38** | Synthesized via `yowasp-yosys` + Sky130; `3` yosys-fail |

## Target Coverage (Compatible Units Only — Zero Fabrication)
- `cell_count` (Sky130 standard cells): **`25,603`**
- `area_um2` (`µm²`, Sky130 `sky130_fd_sc_hd`): **`25,603`**
- `delay_ns` (`ns`, MetRex + Pluto `yosys-sky130`): **`24,388`**
- `static_power_nw` (`nW`, MetRex PVT corner only): **`24,029`**
