# Engine 2 Evaluation Report — Pre-Synthesis PPA Prediction (`2.0.0-metrex-presynth`)

- **Version:** `2.0.0-metrex-presynth` (Random Seed: `42`, Feature Schema: `1.0.0`)
- **Dataset:** **`scale-lab/MetRex`** (BSD-3-Clause, Hugging Face) — `25,868` raw Verilog modules synthesized via **Yosys targeting the Skywater 130nm (`sky130`) PDK** at **pre-layout logic synthesis** stage (zero placement/routing/clock-tree buffer inflation).
- **Audit Results:** **`24,029` Validated**, `1,075` **Unverified** (`794` unsupported SV/macro constructs + `281` degenerate 1-cell dummy modules), `764` **Excluded** (`748` near-duplicate normalized RTL + `16` syntax errors). `0` missing values, `0` non-positive targets, `99.93%` parse success rate, `100%` RTL-to-report match rate.
- **Evaluation Protocol:** Strict zero-overlap `normalized_sha256` design splits — **`train=16,801`**, **`val=3,648`**, **`test=3,580`** (`0` group or hash overlap across splits). Train-only `TabularPreprocessor` (`log1p`-transformed strictly positive heavy-tail targets). Model selection criterion on `val`: `max(r2_log1p, -mape_pct, -mdae)`.
- **Technology & Scope Disclaimer:** Models estimate **pre-layout Skywater 130nm standard-cell metrics** (`cell_count`, `area_um2`, `delay_ns`, `static_power_nw`). **`dynamic_power`** is **NOT supported / unavailable** in MetRex, and post-P&R effects (CTS buffers, wire parasitics) are outside pre-synthesis scope. Predictions are **NOT equivalent to actual EDA synthesis or signoff**.
- **Note on Retired Baseline (`1.0.0` CircuitNet 3.0):** CircuitNet 3.0 (`1,780` validated canonical pairs) was retired from Engine 2 after confirming its `total_power` and `cell_count` labels come from post-P&R netlists (producing ~165 cells for `counter8.v` instead of pre-synthesis logic complexity).

## 1. Per-Target Held-Out Test & Baseline Comparison (`n=24,029` Validated)

| Target | Unit | Best Model | Val `R²(log1p)` | **Test `R²(log1p)`** | Test `RMSLE` | Test `MdAE` | Test `MAE` | Test `MAPE` | Val `Dummy_Median` `R²(log1p)` / `MdAE` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cell_count` | cells (`sky130`, pre-P&R) | **XGBoost_log1p** | `+0.7733` | **`+0.8146`** | `0.9718` | `11.21` | `1328.9` | `140.7%` | `-0.0169` / `27.0` |
| `area_um2` | µm² (`sky130`) | **XGBoost_log1p** | `+0.7932` | **`+0.8335`** | `0.9901` | `90.02` | `16105.7` | `122.1%` | `-0.0195` / `241.0` |
| `delay_ns` | ns (`sky130` logic delay) | **XGBoost_log1p** | `+0.5050` | **`+0.5878`** | `0.5486` | `0.2766` | `14.31` | `121.7%` | `-0.0867` / `0.580` |
| `static_power_nw` | nW (`sky130` leakage) | **XGBoost_log1p** | `+0.7951` | **`+0.8302`** | `0.9963` | `34.29` | `6238.5` | `127.0%` | `-0.0072` / `94.0` |

*Key observations:*
- Because RTL module sizes in MetRex span 5+ orders of magnitude (`cell_count` min `1`, median `28`, max `346,797`), mean raw-scale MAE/RMSE is dominated by massive outliers, whereas **log-scale `R²(log1p)` (`0.59–0.83`)**, `RMSLE`, and **median absolute error (`MdAE`: `11.2` cells, `90.0 µm²`, `0.28 ns`, `34.3 nW`)** capture accuracy across typical RTL blocks.
- Note on **gate equivalents (GE) vs. Sky130 standard cells**: For `examples/counter8.v`, Engine 2 predicts **`25.1` Sky130 standard cells** (`p10=8.3, p90=59.2`) and **`238.7 µm²`** (`p10=84.8, p90=545.8`), which corresponds cleanly to multi-input Sky130 library cells (`~60` 2-input NAND gate equivalents at `~3.75–4 µm²/GE`).

## 2. Uncertainty, Explainability & Artifacts

- **Uncertainty Intervals:** Held-out `val+test` empirical relative residual **p10–p90 intervals** (`rel_residual_p10` / `rel_residual_p90`) scaled proportionally per prediction, plus an independent Engine 2 `FeatureOODDetector` (`ood_detector.joblib`).
- **Explainability:** Global permutation importance (`neg_median_absolute_error`) + per-design SHAP `TreeExplainer` (or fallback). Top global drivers across all 4 targets: `op_arithmetic`, `total_declared_port_bits`, `max_declared_width`, `avg_declared_width`, `num_if_stmts`, `has_sequential`, `total_declared_reg_bits`.
- **Saved Model Artifacts (`models/synthesis_prediction/`):** `cell_count_model.joblib`, `area_um2_model.joblib`, `delay_ns_model.joblib`, `static_power_nw_model.joblib`, per-target preprocessors, `ood_detector.joblib`, `metadata.json` (`<= 672 KB` per file, `compress=3`).
- **Saved Evaluation Reports & Plots (`experiments/synthesis_prediction/`):** `evaluation_summary.json`, `all_targets_summary.csv`, per-target comparison CSVs, parity plots, residual histograms, and top-feature bar charts.
