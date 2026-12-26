# Data Quality Report: MetRex (Pre-Layout Logic Synthesis)

- **Role / Candidate Engine:** Engine 2 — Pre-Synthesis Performance Prediction
- **Official Sources:**
  - Dataset: `https://huggingface.co/datasets/scale-lab/MetRex` (`metrex.json`, 136,769,410 bytes / 130.4 MiB)
  - Companion Repo / Paper: `https://github.com/scale-lab/MetRex` (ASP-DAC 2025)
- **License:** BSD-3-Clause
- **Synthesis Technology & Conditions:** **Pre-layout logic synthesis** using open-source **Yosys** mapped to **Skywater 130nm (`sky130`) PDK** standard cells (no place-and-route, no clock-tree buffer inflation).
- **Suitability Verdict:** **HIGHLY SUITABLE (PRIMARY PRE-SYNTHESIS DATASET)** — provides `24,029` validated Verilog designs with **all 4 core pre-synthesis targets** (`cell_count`, `area_um2`, `delay_ns`, `static_power_nw`), including **1,772 counter-like modules**.

## 1. Actual Measured Counts (Full 25,868-Row Streaming Audit)

| Metric | Measured Value |
| --- | ---: |
| Original JSONL record count | 25,868 |
| JSON parse errors | 0 |
| **Validated training-eligible count** | **24,029** |
| **Unverified count** | **1,075** (`794` unsupported SV/macro constructs + `281` degenerate single-cell synthesis) |
| **Excluded count** | **764** (`748` normalized near-duplicates + `16` syntax errors) |
| Corrupted / unreadable RTL count | 0 |
| Exact SHA-256 duplicates | 0 |
| Normalized near-duplicate RTL count | 748 |
| RTL parse status distribution | `ok`: 25,044 | `partial_unsupported`: 807 | `syntax_error`: 17 |
| RTL parsing success rate | **99.93%** |
| RTL-to-report matching rate | **100.00%** (0 missing or non-positive targets) |

## 2. Verified Pre-Synthesis Target Statistics (`n = 24,029` Validated)

| Target | Unit | Missing | Non-Positive | Min | Q1 | Median | Q3 | Max | IQR*3.0 Outliers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cell_count` | standard cells (pre-P&R) | 0 | 0 | 1 | 6 | **28** | 154 | 346,797 | 2,496 |
| `area_um2` | µm² (`sky130`) | 0 | 0 | 3.75 | 60.06 | **258.97** | 1,455.22 | 4,978,792 | 2,505 |
| `delay_ns` | ns (critical path) | 0 | 0 | 0.02 | 0.33 | **0.79** | 2.05 | 58,229.3 | 1,690 |
| `static_power_nw` | nW (leakage power) | 0 | 0 | 0.42 | 23.74 | **99.04** | 554.20 | 1,898,648 | 2,527 |

*Real counter check inside MetRex (`1,772` counter-like modules):* e.g., `sync_load_counter` = `28` cells (`370.30 µm²`, `0.75 ns`, `161.10 nW`), `bcd_counter` = `26` cells (`246.48 µm²`), `binary_counter` = `12`–`15` cells (`128.87`–`163.91 µm²`).

## 3. Leakage-Free Split Preview

Connected-component split on `normalized_sha256`:
- **Train:** 16,801 | **Val:** 3,648 | **Test:** 3,580
- Group overlap across splits: **0** | Normalized-hash overlap across splits: **0**

## 4. Known Limitations & Modeling Considerations

1. **Dynamic switching power is NOT included:** MetRex reports **`static_power_nw`** (cell leakage power from Yosys/Sky130), not dynamic switching power (which requires toggle/activity simulation).
2. **Pre-P&R logic-synthesis only:** Does not include wire RC parasitic delay or CTS clock-tree buffers (matches user requirement for pre-synthesis prediction; CircuitNet 3.0 covered post-P&R).
3. **Heavy 5–6 order-of-magnitude tail:** Targets span `1` to `346,797` cells (`log1p` target transformation required so models optimize across small & large circuits evenly).
4. **Module-level hierarchy:** Single-module or flattened Yosys runs without cross-file `include` resolution (794 files with macros/SV interfaces held out as `Unverified`).

*Generated artifacts:*
- [metrex_audit_report.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/reports/metrex_audit_report.json)
- [metrex_validated_training_eligible.csv](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/processed/metrex_validated_training_eligible.csv)
- [metrex_rejected_or_unverified.csv](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/rejected/metrex_rejected_or_unverified.csv)
