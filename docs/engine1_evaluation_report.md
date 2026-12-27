# Engine 1 Evaluation Report — 12-Dataset RTL Defect Detection (`2.0.0-multidataset`)

- **Version:** `2.0.0-multidataset` (Random Seed: `42`, Feature Schema: `1.0.0`)
- **Dataset:** **16,322 Validated Designs across 12 Audited Sources & 6,278 Design Groups** (`8,565` clean `0` vs. `7,757` defect/bug `1`):
  - `BuggyVerilog_Train` (`5,813`: `3,896` bugs + `1,917` fixes), `VeriBugBench v1.0` (`2,518`), `PyraNet_Clean` sample (`2,500`), `Pluto_Train_Clean` (`2,316`), `HWE-bench v1.1` (`1,376`: `706` real-world GitHub commit bugs + `670` fixes), `VeriDebug` (`719`), `RTL_Augmented_v3` (`506`: `300` bugs across 15 categories + `206` golden sources), `Pluto_Clean` (`232`), `VerilogEval_v2` (`155`), `CirFix` (`101`), `RTLLM` (`45`), `RTL_PPA_Reviewed` (`41`).
  - `matthewdelorenzo/dpo_verilog_buggy` (`2,774` rows): audited & excluded (`53.1%` syntax failures + `81.2%` `// Bug:` comment leakage).
- **Evaluation Protocol:** 5-fold `StratifiedGroupKFold` grouped by `group_id` (`6,278` design families — zero cross-fold leakage).

## 1. Binary Task: Clean Reference (0) vs. Defect / Bug / Mutant (1) (`n = 16,322`)

| Model | Accuracy | Balanced Acc | Prec (Bug) | **Rec (Bug)** | F1 (Bug) | F1 (Clean) | **Macro F1** | **ROC-AUC** | PR-AUC (Clean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGradientBoosting (Selected)** | **0.7373** | **0.7428** | 0.6779 | **0.8523** | **0.7552** | 0.7167 | **0.7360** | **0.8188** | **0.8669** |
| XGBoost | 0.7366 | 0.7406 | **0.6858** | 0.8224 | 0.7479 | **0.7241** | **0.7360** | 0.8183 | 0.8658 |
| RandomForest | 0.6992 | 0.6989 | 0.6801 | 0.6931 | 0.6865 | 0.7109 | 0.6987 | 0.7778 | 0.8461 |
| MLP_Lightweight | 0.6923 | 0.6935 | 0.6625 | 0.7186 | 0.6894 | 0.6951 | 0.6922 | 0.7635 | 0.7735 |
| Dummy_Majority_Baseline | 0.5248 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.6883 | 0.3442 | 0.5000 | 0.5248 |

## 2. Multi-Class Task: 6 Fault Families (`3,096` Fault-Labeled Defects)

| Model | Accuracy | Balanced Acc | **Macro F1** | Weighted F1 | Macro Prec | Macro Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Selected)** | **0.4406** | 0.2679 | **0.2636** | **0.4030** | **0.3612** | 0.2679 |
| HistGradientBoosting | 0.4247 | 0.2642 | 0.2543 | 0.3877 | 0.3605 | 0.2642 |
| RandomForest | 0.4276 | **0.2723** | 0.2393 | 0.3835 | 0.2833 | **0.2723** |
| MLP_Lightweight | 0.4154 | 0.2212 | 0.2053 | 0.3690 | 0.2170 | 0.2212 |
| SVM_RBF | 0.3178 | 0.1529 | 0.1183 | 0.2446 | 0.1007 | 0.1529 |

*Important Disclosure:* Flagged patterns reflect structural similarity to historical/curated/synthetic bugs and must still be independently verified via simulation or formal checking.
