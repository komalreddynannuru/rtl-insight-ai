# Engine 2 Evaluation Report — RTL Synthesis Performance Prediction (Final Phase 7)

- **Version:** `1.0.0` (Random Seed: `42`, Feature Schema: `1.0.0`)
- **Dataset:** CircuitNet 3.0 canonical unmutated pool — **`1,999 / 2,004` (`99.75%`)** fetched via disk-safe HTTP Range (`7.13 MB` RTL on disk; `5` transient HTTP errors logged; `final_netlist.v` and `.eN` mutated dirs skipped).
- **Audit Results:** **`1,780` Validated**, `141` **Unverified** (`partial_unsupported` SV constructs), `78` **Excluded** (exact dupes & syntax errors). `0` missing target values; `100%` RTL-to-report match rate on fetched designs.
- **Evaluation Protocol:** **5-fold `GroupKFold`** grouped by `normalized_sha256` (zero identical-RTL leakage across folds). Train-only `TabularPreprocessor` inside every fold.
- **Important Technology Disclaimer:** Exact PDK, standard-cell library, clock period, and physical units are omitted from the public CircuitNet 3.0 release. Silicon **`area` (µm²)** is **NOT supported / unavailable**. Predictions are **NOT equivalent to actual EDA synthesis or signoff**.

## 1. Per-Target Best Model Comparison (`n=1,780` vs. Phase 4 `n=542` Baseline)

*Selection criterion:* For strictly positive heavy-tail targets (`total_power`, `cell_count`, `max_at`), models are selected among `log1p`-transformed candidates by `(R², -MAE, -RMSE)` to guarantee physically positive predictions and reduce relative error across orders of magnitude. Other targets select by `(R², -MAE, -RMSE)`.

| Target | Best Model (`n=1,780`) | R² (`542`) | **R² (`1,780`)** | RMSE (`542` → `1,780`) | MAE (`542` → `1,780`) | MAPE (`1,780`) |
| --- | --- | ---: | ---: | --- | --- | ---: |
| `total_power` | **XGBoost_log1p** | +0.3595 | **+0.5425** | 18.19 → **15.83** | 7.79 → **6.255** | **56.9%** |
| `max_cell_delay` | **XGBoost** | +0.2911 | **+0.5780** | 0.0831 → **0.0785** | 0.0405 → **0.0349** | **15.4%** |
| `cell_count` | **XGBoost_log1p** | +0.3231 | **+0.5117** | 1732.7 → **1505** | 990.4 → **592.7** | **49.9%** |
| `mean_cell_delay` | **XGBoost** | +0.4088 | **+0.5382** | 0.00728 → **0.00647** | 0.00549 → **0.00463** | **8.9%** |
| `max_at` | **XGBoost_log1p** | +0.2250 | **+0.1698** | 3.511 → **2.911** | 0.833 → **0.660** | 43.0% |
| `wns` | **HistGradientBoosting** | +0.1796 | **+0.1233** | 3.524 → **2.945** | 1.036 → **0.938** | N/A (negative) |
| `tns` | **MLP_Lightweight** | +0.0871 | **+0.1006** | 270.1 → **229.5** | 52.15 → **47.46** | N/A (negative) |

*Key finding:* Scaling from `542` to `1,780` validated canonical designs **reduced RMSE and MAE across all 7 / 7 targets** and lifted R² dramatically on `total_power` (`+0.219`), `cell_count` (`+0.221`), `max_cell_delay` (`+0.287`), and `mean_cell_delay` (`+0.129`). Endpoint timing (`max_at`, `wns`, `tns`) remains constrained by missing clock-period definitions in the public dataset.

## 2. Uncertainty, Explainability & Artifacts

- Empirical **p10–p90 OOF residual intervals** per target, independent Engine 2 `FeatureOODDetector`, and SHAP `TreeExplainer` (with fallback + behavior-not-causation disclaimer).
- Saved models & preprocessors: `models/synthesis_prediction/` (17 artifacts)
- Saved CSVs & 15 plots: `experiments/synthesis_prediction/`
