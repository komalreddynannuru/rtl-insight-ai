# Engine 2 Evaluation Report — Pre-Synthesis PPA Prediction (`2.1.0-multi-presynth`)

- **Version:** `2.1.0-multi-presynth` (Random Seed: `42`, Feature Schema: `1.0.0`)
- **Strict Stage Constraint:** **100% Pre-Layout Logic Synthesis (Pre-P&R)** targeting **Yosys + Skywater 130nm PDK**. **Zero post-P&R datasets** (CircuitNet 3.0 remains retired and excluded).
- **Combined Dataset (`26,968` Validated Designs across 10 Audited Sources; `train=19,108`, `val=3,938`, `test=3,922`, `0` hash overlap):**
  - `scale-lab/MetRex` (`24,029` validated; `val=3,648` and `test=3,580` frozen against external overlap; `412` colliding external modules excluded)
  - `Pluto_train_Yosys` (`1,672`), `PyraNet-Clean` (`587`), `Pluto` `yosys-sky130` (`259`), `BuggyVerilog` fixed (`187`), `VerilogEval-v2` (`114`), `RTL_PPA_Reviewed` (`33`), `RTLLM` (`31`), `VeriBugBench` origins (`29`), `RTL_Augmented_v3` (`27`) — synthesized via `yowasp-yosys` + `sky130_fd_sc_hd__tt_025C_1v80.lib`.
- **Evaluation Protocol:** Per-target train-only `TabularPreprocessor`, `log1p`-transformed targets, model selection on `val` (`max(r2_log1p, -mape_pct, -mdae)`), unbiased evaluation on held-out `test`.

## 1. Per-Target Held-Out Test Metrics (`XGBoost_Deep_log1p` Selected Across All 4 Targets)

| Target | Unit (`sky130` pre-P&R) | Train / Val / Test Rows | Best Model | **Test `R²(log1p)`** | **Test `RMSLE`** | **Test `MdAE`** | Test `MAE` | **Test `MAPE`** |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cell_count` | standard cells | 19,108 / 3,938 / 3,922 | **XGBoost_Deep_log1p** | **`+0.8250`** | **`0.9307`** | **`9.06` cells** | `1,162.2` | `124.05%` |
| `area_um2` | µm² | 19,108 / 3,938 / 3,922 | **XGBoost_Deep_log1p** | **`+0.8425`** | **`0.9490`** | **`73.49` µm²** | `14,429.0` | **`117.66%`** |
| `delay_ns` | ns | 17,005 / 3,676 / 3,607 | **XGBoost_Deep_log1p** | **`+0.6118`** | **`0.5331`** | **`0.2528` ns** | `14.05` | **`112.14%`** |
| `static_power_nw` | nW (leakage) | 16,801 / 3,648 / 3,580 | **XGBoost_Deep_log1p** | **`+0.8371`** | **`0.9758`** | **`32.32` nW** | `6,020.4` | `130.19%` |

*Key improvements vs. MetRex-only `2.0.0` baseline:*
- **`cell_count`:** `R²(log1p)` `+0.8146 → +0.8250`, `RMSLE` `0.9718 → 0.9307`, **`MdAE` `11.21 → 9.06` cells** (`-19%` median error)
- **`area_um2`:** `R²(log1p)` `+0.8335 → +0.8425`, `RMSLE` `0.9901 → 0.9490`, **`MdAE` `90.02 → 73.49` µm²** (`-18%` median error)
- **`delay_ns`:** `R²(log1p)` `+0.5878 → +0.6118`, `RMSLE` `0.5486 → 0.5331`, **`MdAE` `0.2766 → 0.2528` ns**, `MAPE` `121.7% → 112.1%`
- **`static_power_nw`:** `R²(log1p)` `+0.8302 → +0.8371`, `RMSLE` `0.9963 → 0.9758`, **`MdAE` `34.29 → 32.32` nW**
- `dynamic_power` remains unavailable and excluded rather than fabricated.
