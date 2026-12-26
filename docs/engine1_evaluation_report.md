# Engine 1 Evaluation Report — RTL Defect Detection (Phase 3)

- **Version:** `1.0.0` (Random Seed: `42`, Feature Schema: `1.0.0` — 62 extracted, 53 non-constant retained)
- **Dataset:** VeriBugBench v1.0 (MIT) — rebuilt with Phase 2 parser: **2,518 validated** (`2,427` synthetic single-fault mutants + `91` deduplicated clean baselines) across **45 projects** (`165` manifest paths absent from checkout; `2` unverified conflicting hash pair; `15` exact duplicates excluded).
- **Important Disclosure:** Training data contains **0 real-world commit bugs**. All positive samples are generated inverse mutations. Model outputs are **NOT confirmed functional hardware bugs**.
- **Evaluation Protocol:** 5-fold `StratifiedGroupKFold` grouped by `project_id` (zero project overlap between train/validation folds; `TabularPreprocessor` fitted strictly inside each training fold).

## 1. Binary Task: Clean Baseline (0) vs. Synthetic Mutant (1)

Class balance: `91` clean vs. `2,427` synthetic mutants (**26.7 : 1** imbalance).

| Model | Accuracy | Balanced Acc | Prec (Mutant) | Rec (Mutant) | F1 (Mutant) | F1 (Clean) | Macro F1 | ROC-AUC | PR-AUC (Clean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGradientBoosting (Selected)** | 0.8944 | **0.5539** | 0.9680 | 0.9209 | 0.9438 | **0.1133** | **0.5286** | 0.5858 | 0.0552 |
| XGBoost | 0.8670 | 0.5343 | 0.9665 | 0.8929 | 0.9283 | 0.0872 | 0.5077 | 0.5353 | 0.0485 |
| RandomForest | 0.8820 | 0.5210 | 0.9655 | 0.9102 | 0.9370 | 0.0748 | 0.5059 | **0.6031** | **0.0587** |
| MLP_Lightweight | 0.9639 | 0.5000 | 0.9639 | 1.0000 | 0.9816 | 0.0000 | 0.4908 | 0.4412 | 0.0310 |
| Dummy_Majority_Baseline | 0.9639 | 0.5000 | 0.9639 | 1.0000 | 0.9816 | 0.0000 | 0.4908 | 0.5000 | 0.0361 |
| SVM_RBF | 0.5346 | 0.5364 | 0.9686 | 0.5344 | 0.6888 | 0.0772 | 0.3830 | 0.4280 | 0.0298 |

*Key finding:* Raw accuracy (`96.39%` for dummy baseline) is completely misleading due to 26.7:1 imbalance. File-level static features yield only **weak discriminative signal** (`ROC-AUC 0.586–0.603`, `clean F1 0.113`) because single-line mutations rarely alter aggregate file counts substantially.

## 2. Multi-Class Task: 6 Grouped Fault Families (2,427 Mutants)

| Model | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | Macro Prec | Macro Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Selected)** | **0.4211** | 0.2727 | **0.2420** | **0.3720** | **0.3162** | 0.2727 |
| RandomForest | 0.4059 | **0.2940** | 0.2395 | 0.3712 | 0.2848 | **0.2940** |
| HistGradientBoosting | 0.4083 | 0.2609 | 0.2216 | 0.3455 | 0.2529 | 0.2609 |
| SVM_RBF | 0.2126 | 0.2325 | 0.1852 | 0.2394 | 0.2609 | 0.2325 |
| MLP_Lightweight | 0.4059 | 0.2092 | 0.1834 | 0.3439 | 0.1805 | 0.2092 |

**Per-class OOF performance (`XGBoost`):**
- `statement_branch` (n=897): Precision 0.451, Recall 0.624, **F1 0.524**
- `expression` (n=688): Precision 0.409, Recall 0.551, **F1 0.469**
- `assign_io` (n=103): Precision 0.211, Recall 0.350, **F1 0.263**
- `pointer_index` (n=433): Precision 0.793, Recall 0.106, **F1 0.187**
- `clock_edge` (n=198): Precision 0.033, Recall 0.005, **F1 0.009**
- `partselect_slice` (n=108): Precision 0.000, Recall 0.000, **F1 0.000**

## 3. Environment & Explainability Notes

- `shap 0.54.1` is installed and active (`TreeExplainer` for tree models; transparent fallback if incompatible).
- `xgboost 3.5.0`: initial standalone import probe hit Windows Application Control (`WinError 4551`), yet succeeded during `train.py` and test inference. Keep `HistGradientBoosting` / `RandomForest` documented as deterministic fallback if policy changes across sessions.
- Saved plots in `experiments/defect_detection/`:
  - `binary_confusion_matrix.png`, `binary_roc_pr_curves.png`, `binary_feature_importance.png`
  - `multiclass_confusion_matrix.png`, `multiclass_model_comparison.png`, `multiclass_feature_importance.png`
- Note on holdout permutation importance: `holdout_test_info` contains only `3` clean samples in the single project-grouped split, so holdout importance is noisy (negative values observed). Global model comparisons rely on **5-fold StratifiedGroupKFold**.

## 4. Scientific Limitations & Future Improvements

1. Aggregate static features cannot see exact token/line edits (`ExprUpdate`, `EdgeFlip`). Line-level AST/diff or lightweight code-sequence representations would be required for stronger defect detection (future Phase 4+/research extension).
2. Class imbalance (`26.7:1`) and synthetic-only positives limit real-world generalization.
3. Engine 1 predictions must ALWAYS be presented alongside rule-based suspicious patterns, OOD warnings, and the explicit synthetic-mutation disclaimer.
