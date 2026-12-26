# Engine 2 Evaluation Report — Multi-Dataset Pre-Synthesis PPA (`2.1.0-multi-presynth`)

- **Version:** `2.1.0-multi-presynth` (Random Seed: `42`, Feature Schema: `1.0.0`)
- **Strict Stage Constraint:** **100% Pre-Layout Logic Synthesis (Pre-P&R)** targeting **Yosys + Skywater 130nm PDK**. **Zero post-P&R datasets** (CircuitNet 3.0 remains retired and excluded).
- **Combined Dataset (`25,603` Validated Designs; `train=18,014`, `val=3,805`, `test=3,784`, `0` hash overlap):**
  - `scale-lab/MetRex` (`24,029` validated; `val=3,648` and `test=3,580` frozen against external overlap)
  - `scale-lab/Pluto` (`yosys-sky130`, `359` verified `area_um2` + `delay_ns` + `yowasp-yosys` `cell_count`)
  - **Clean Open-Source Benchmarks Synthesized via `yowasp-yosys` + `sky130_fd_sc_hd__tt_025C_1v80.lib` (`1,215`):** `Pluto_train` (`704`), `PyraNet-Clean` sample (`251`), `VerilogEval-v2` (`127`), `VeriBugBench` clean origins (`53`), `RTLLM` (`42`), and `a015kh/rtl-ppa` (`38`) (`cell_count` + `area_um2` only; `delay_ns` and `static_power_nw` kept `NaN` where PVT/STA measurements differ, zero fabrication).
- **Evaluation Protocol:** Per-target train-only `TabularPreprocessor`, `log1p`-transformed targets, model selection on `val` (`max(r2_log1p, -mape_pct, -mdae)`), final unbiased reporting on held-out `test`.

## 1. Per-Target Held-Out Test Metrics (`2.1.0-multi-presynth`)

| Target | Unit (`sky130` pre-P&R) | Train / Val / Test Rows | Best Model | **Test `R²(log1p)`** | Test `RMSLE` | **Test `MdAE`** | Test `MAE` | Test `MAPE` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cell_count` | standard cells | 18,014 / 3,805 / 3,784 | **XGBoost_log1p** | **`+0.8055`** | `0.9870` | **`10.59` cells** | `1,286.0` | `380.95%` |
| `area_um2` | µm² | 18,014 / 3,805 / 3,784 | **XGBoost_log1p** | **`+0.8345`** | `0.9816` | **`89.04` µm²** | `15,683.7` | **`119.10%`** |
| `delay_ns` | ns | 17,057 / 3,687 / 3,644 | **XGBoost_log1p** | **`+0.5849`** | `0.5498` | `0.2833` ns | `14.10` | `125.23%` |
| `static_power_nw` | nW (leakage) | 16,801 / 3,648 / 3,580 | **XGBoost_log1p** | **`+0.8302`** | `0.9963` | **`34.29` nW** | `6,238.5` | `127.00%` |

*Key findings:*
- Adding `1,574` verified pre-synthesis designs reduced median absolute error on `cell_count` (`11.21 → 10.59` cells) and improved `area_um2` across `R²(log1p)` (`+0.8335 → +0.8345`), `RMSLE` (`0.9901 → 0.9816`), `MdAE` (`90.02 → 89.04 µm²`), and `MAPE` (`122.09% → 119.10%`).
- `dynamic_power` remains unavailable and is explicitly excluded rather than fabricated.
- Saved compact `.joblib` models & evaluation plots: `models/synthesis_prediction/` and `experiments/synthesis_prediction/`.
