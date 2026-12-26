# Engine 1 Evaluation Report — Multi-Dataset RTL Defect Detection (`2.0.0-multidataset`)

- **Version:** `2.0.0-multidataset` (Random Seed: `42`, Feature Schema: `1.0.0`)
- **Dataset:** **Engine 1 Multi-Dataset Validated Pool (`6,687` rows across `2,342` unique design groups; `3,126` clean `0` vs. `3,561` defective/buggy `1`)** combining:
  - `VeriBugBench v1.0` (`2,518`: `2,427` synthetic mutants + `91` clean origins)
  - `HWE-bench v1.1` (`1,376`: **`706` real-world open-source commit bugs + `670` real-world verified fixes** across OpenTitan, Ibex, CVA6, Caliptra, Rocket-Chip)
  - `VeriDebug` (`719`: `369` curated bugs + `350` fixes)
  - `CirFix_Benchmarks` (`101`: `59` buggy + `42` clean reference, deduped against VeriBugBench)
  - Verified Clean Reference Baselines (`1,973`: `Pluto_Train_Clean` `1,000`, `PyraNet_Clean` sample `500`, `Pluto_Clean` `232`, `VerilogEval_v2` `155`, `RTLLM_Clean` `45`, `RTL_PPA_Clean` `41`)
  - `matthewdelorenzo/dpo_verilog_buggy` (`2,774` rows): audited and **excluded** (`53.1%` syntax errors + `81.2%` explicit `// Bug:` comments).
- **Important Disclosure:** Flags similarity to real-world commit bugs, curated bugs, and synthetic mutations; predictions are **NOT confirmed functional hardware bugs** without simulation or formal verification.
- **Evaluation Protocol:** 5-fold `StratifiedGroupKFold` grouped by `group_id` (`2,342` design families — zero cross-fold leakage; train-only `TabularPreprocessor` inside every fold).

## 1. Binary Task: Clean Reference (0) vs. Defect / Bug / Mutant (1) (`n = 6,687`)

| Model | Accuracy | Balanced Acc | Prec (Bug) | Rec (Bug) | F1 (Bug) | F1 (Clean) | **Macro F1** | **ROC-AUC** | PR-AUC (Clean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Selected)** | **0.7571** | **0.7640** | 0.8521 | 0.6582 | **0.7427** | **0.7700** | **0.7564** | **0.8719** | **0.8762** |
| HistGradientBoosting | 0.7462 | 0.7545 | 0.8579 | 0.6274 | 0.7247 | 0.7646 | 0.7447 | 0.8705 | 0.8724 |
| MLP_Lightweight | 0.6783 | 0.6855 | 0.7619 | 0.5760 | 0.6560 | 0.6979 | 0.6770 | 0.7854 | 0.7441 |
| RandomForest | 0.6732 | 0.6889 | 0.8784 | 0.4485 | 0.5938 | 0.7267 | 0.6602 | 0.8383 | 0.8565 |
| Dummy_Majority_Baseline | 0.5325 | 0.5000 | 0.5325 | 1.0000 | 0.6950 | 0.0000 | 0.3475 | 0.5000 | 0.4675 |
| SVM_RBF | 0.4800 | 0.4521 | 0.5068 | 0.8812 | 0.6435 | 0.0398 | 0.3416 | 0.4888 | 0.4470 |

*Key finding vs. `1.0.0` (VeriBugBench-only `2,518`):* Expanding to real-world commit bug-fixes and verified clean RTL lifted 5-fold group-CV **`ROC-AUC` from `0.5858` → `0.8719` (`+0.286`)**, **`Macro F1` from `0.5286` → `0.7564` (`+0.228`)**, and **Clean-class F1 from `0.1133` → `0.7700` (`+0.657`)**.

## 2. Multi-Class Task: 6 Fault Families (`2,796` Fault-Labeled Defects)

| Model | Accuracy | Balanced Acc | **Macro F1** | Weighted F1 | Macro Prec | Macro Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Selected)** | **0.4503** | 0.2669 | **0.2542** | **0.4045** | **0.3497** | 0.2669 |
| RandomForest | 0.4417 | **0.2862** | 0.2472 | 0.4008 | 0.3178 | **0.2862** |
| HistGradientBoosting | 0.4388 | 0.2462 | 0.2300 | 0.3906 | 0.3279 | 0.2462 |
| MLP_Lightweight | 0.4235 | 0.2269 | 0.2138 | 0.3765 | 0.2560 | 0.2269 |
| SVM_RBF | 0.2743 | 0.1343 | 0.1085 | 0.2217 | 0.0912 | 0.1343 |

## 3. Artifacts & Explainability
- Saved models & preprocessors: `models/defect_detection/`
- Saved CSVs & plots: `experiments/defect_detection/`
- Includes `FeatureOODDetector`, SHAP `TreeExplainer` (behavior-not-causation), and train-only replay anchor (`replay_anchor.joblib`).
