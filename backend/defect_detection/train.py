"""Reproducible training and evaluation pipeline for Engine 1: Defect Detection.

Trains two independent, clearly labeled tasks on validated VeriBugBench v1.0 data:
  1. Binary task: clean_origin (0) vs. synthetic_mutant (1) — severely imbalanced
     (26.7:1); evaluated with Balanced Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC.
  2. Multi-class task: 6 grouped mutation fault families across validated mutants.

Uses:
- Updated Phase 2 parser (schema 1.0.0) so train & inference match identically.
- Leakage-free project-grouped splits + 5-fold StratifiedGroupKFold cross-validation.
- Train-only TabularPreprocessor and FeatureOODDetector.
- Honest comparison tables + confusion matrices + ROC/PR + feature-importance plots.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.data_validation import audit_defect_records, write_pipeline_outputs
from backend.defect_detection.config import (
    BINARY_MODEL_FILE,
    BINARY_OOD_FILE,
    BINARY_PREP_FILE,
    DEFECT_ENGINE_DISCLAIMER,
    EXPERIMENT_DIR,
    FAULT_FAMILY_MAP,
    METADATA_FILE,
    MODEL_DIR,
    MULTICLASS_MODEL_FILE,
    MULTICLASS_OOD_FILE,
    MULTICLASS_PREP_FILE,
    MULTI_DEFECT_AUDIT_JSON,
    MULTI_DEFECT_CSV,
    RANDOM_SEED,
    VERIBUGBENCH_RAW_DIR,
)
from backend.explainability import compute_global_importance
from backend.feature_extraction import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from backend.preprocessing import TabularPreprocessor
from backend.uncertainty import FeatureOODDetector


def _extract_line_no(instance_id: str) -> int | None:
    m = re.search(r"_(\d+)_\d+$", instance_id)
    return int(m.group(1)) if m else None


def rebuild_validated_veribugbench() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rebuild clean VeriBugBench v1.0 feature table using current Phase 2 parser."""
    inst_csv = VERIBUGBENCH_RAW_DIR / "metadata" / "instances.csv"
    if not inst_csv.exists():
        raise FileNotFoundError(f"Missing VeriBugBench metadata: {inst_csv}")

    records: list[dict[str, Any]] = []
    clean_seen: set[tuple[str, bytes | str]] = set()
    missing_mut = 0
    with inst_csv.open("r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        iid = row["instance_id"]
        pid = row["project_id"]
        op = row["operator_id"]
        mut_path = VERIBUGBENCH_RAW_DIR / row["mutant_artifact"]
        if not mut_path.exists():
            missing_mut += 1
            continue
        records.append(
            {
                "record_id": f"{iid}::mutant",
                "project_id": pid,
                "rtl_path": str(mut_path),
                "label": 1,
                "label_type": op,
                "origin": "generated_mutation",
                "line_number": _extract_line_no(iid),
            }
        )
        orig_path = mut_path.with_name(f"{mut_path.stem}_origin{mut_path.suffix}")
        if orig_path.exists():
            key = (pid, orig_path.read_bytes() if orig_path.stat().st_size < 500_000 else orig_path.name)
            if key not in clean_seen:
                clean_seen.add(key)
                records.append(
                    {
                        "record_id": f"{iid}::origin",
                        "project_id": pid,
                        "rtl_path": str(orig_path),
                        "label": 0,
                        "label_type": "clean_origin_baseline",
                        "origin": "clean_reference",
                        "line_number": None,
                    }
                )

    res = audit_defect_records(records, "VeriBugBench v1.0 (Phase 3 Parser 1.0.0 rebuild)")
    res["summary"]["missing_mutant_files"] = missing_mut
    write_pipeline_outputs(res, "veribugbench_v1_phase3")
    df = res["validated_df"].copy()
    df["fault_family"] = df["label_type"].map(FAULT_FAMILY_MAP).fillna("clean")
    return df, res["summary"]


def _build_models(task: str, n_classes: int) -> dict[str, tuple[Any, bool]]:
    """Return {name: (estimator, needs_sample_weight_flag)}."""
    models: dict[str, tuple[Any, bool]] = {
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=1,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.06,
                max_depth=6,
                random_state=RANDOM_SEED,
            ),
            True,
        ),
        "SVM_RBF": (
            CalibratedClassifierCV(
                SVC(
                    kernel="rbf",
                    C=2.0,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
                ensemble=False,
            ),
            False,
        ),
        "MLP_Lightweight": (
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=12,
                random_state=RANDOM_SEED,
            ),
            False,
        ),
    }

    # Include XGBoost if installed cleanly
    try:
        import xgboost as xgb  # type: ignore

        if task == "binary":
            models["XGBoost"] = (
                xgb.XGBClassifier(
                    n_estimators=180,
                    max_depth=5,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                ),
                True,
            )
        else:
            models["XGBoost"] = (
                xgb.XGBClassifier(
                    n_estimators=180,
                    max_depth=5,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="multi:softprob",
                    num_class=n_classes,
                    eval_metric="mlogloss",
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                ),
                True,
            )
    except Exception:
        pass

    if task == "binary":
        models["Dummy_Majority_Baseline"] = (
            DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED),
            False,
        )
    return models


def _fit_model(model: Any, X: pd.DataFrame, y: np.ndarray, use_sw: bool) -> Any:
    if use_sw:
        sw = compute_sample_weight("balanced", y)
        model.fit(X, y, sample_weight=sw)
    else:
        model.fit(X, y)
    return model


def _evaluate_binary(
    df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    """Train, 5-fold StratifiedGroupKFold CV, and evaluate binary defect-vs-clean models."""
    X_all = df[FEATURE_COLUMNS].copy()
    y_all = df["label"].astype(int).to_numpy()
    group_col = "group_id" if "group_id" in df.columns else "project_id"
    groups_all = df[group_col].astype(str).to_numpy()

    cv = StratifiedGroupKFold(n_splits=5)
    first_tr, first_te = next(cv.split(X_all, y_all, groups_all))
    X_train_raw, y_train = X_all.iloc[first_tr], y_all[first_tr]
    X_test_raw, y_test = X_all.iloc[first_te], y_all[first_te]
    models_proto = _build_models("binary", 2)
    if len(X_all) > 8000 and "SVM_RBF" in models_proto:
        models_proto.pop("SVM_RBF")  # O(n^3) kernel SVM is impractical above 8k rows on 16 GB laptop
    results_table: list[dict[str, Any]] = []
    oof_probs: dict[str, np.ndarray] = {}
    oof_preds: dict[str, np.ndarray] = {}

    for mname in models_proto:
        oof_p = np.zeros(len(y_all), dtype=float)
        oof_y = np.zeros(len(y_all), dtype=int)
        for tr_idx, va_idx in cv.split(X_all, y_all, groups_all):
            prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
            X_tr = prep.fit_transform(X_all.iloc[tr_idx])
            X_va = prep.transform(X_all.iloc[va_idx])
            mdl, use_sw = _build_models("binary", 2)[mname]
            _fit_model(mdl, X_tr, y_all[tr_idx], use_sw)
            oof_y[va_idx] = mdl.predict(X_va)
            if hasattr(mdl, "predict_proba"):
                proba = mdl.predict_proba(X_va)
                oof_p[va_idx] = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
            else:
                oof_p[va_idx] = oof_y[va_idx].astype(float)

        oof_probs[mname] = oof_p
        oof_preds[mname] = oof_y
        rec = {
            "model": mname,
            "cv_scheme": "5-fold StratifiedGroupKFold (project-grouped)",
            "accuracy": round(float(accuracy_score(y_all, oof_y)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_all, oof_y)), 4),
            "precision_mutant": round(float(precision_score(y_all, oof_y, pos_label=1, zero_division=0)), 4),
            "recall_mutant": round(float(recall_score(y_all, oof_y, pos_label=1, zero_division=0)), 4),
            "f1_mutant": round(float(f1_score(y_all, oof_y, pos_label=1, zero_division=0)), 4),
            "f1_clean": round(float(f1_score(y_all, oof_y, pos_label=0, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_all, oof_y, average="macro", zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_all, oof_p)), 4),
            "pr_auc_mutant": round(float(average_precision_score(y_all, oof_p)), 4),
            "pr_auc_clean": round(float(average_precision_score(1 - y_all, 1.0 - oof_p)), 4),
        }
        results_table.append(rec)

    # Select best non-dummy model by macro F1 (tie-break ROC-AUC)
    real_models = [r for r in results_table if r["model"] != "Dummy_Majority_Baseline"]
    best_rec = max(real_models, key=lambda r: (r["f1_macro"], r["roc_auc"]))
    best_name = best_rec["model"]

    # Also compute held-out project split score for reference
    holdout_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_htr = holdout_prep.fit_transform(X_train_raw)
    X_hte = holdout_prep.transform(X_test_raw)
    best_holdout, use_sw_b = _build_models("binary", 2)[best_name]
    _fit_model(best_holdout, X_htr, y_train, use_sw_b)
    hy_pred = best_holdout.predict(X_hte)
    global_imp = compute_global_importance(
        best_holdout, X_hte, y_test, holdout_prep.selected_columns_, scoring="f1_macro", random_state=RANDOM_SEED
    )

    # Fit final deployed binary model + preprocessor + OOD on ALL validated data
    final_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_full_t = final_prep.fit_transform(X_all)
    final_model, use_sw_f = _build_models("binary", 2)[best_name]
    _fit_model(final_model, X_full_t, y_all, use_sw_f)
    ood = FeatureOODDetector(contamination=0.05, random_state=RANDOM_SEED).fit(X_full_t)

    # Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / BINARY_MODEL_FILE)
    final_prep.save(MODEL_DIR / BINARY_PREP_FILE)
    ood.save(MODEL_DIR / BINARY_OOD_FILE)

    # Save comparison CSV & plots
    pd.DataFrame(results_table).to_csv(out_dir / "binary_model_comparison.csv", index=False)

    # Plot 1: Confusion Matrix (5-fold OOF best model)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm = confusion_matrix(y_all, oof_preds[best_name], labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Clean (0)", "Mutant (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Binary Defect (OOF 5-Fold CV) — {best_name}")
    fig.tight_layout()
    fig.savefig(out_dir / "binary_confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Plot 2: ROC & PR curves across models
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for r in real_models:
        mn = r["model"]
        fpr, tpr, _ = roc_curve(y_all, oof_probs[mn])
        axes[0].plot(fpr, tpr, label=f"{mn} (AUC={r['roc_auc']:.3f})")
        pr, rc, _ = precision_recall_curve(1 - y_all, 1.0 - oof_probs[mn])
        axes[1].plot(rc, pr, label=f"{mn} (AP={r['pr_auc_clean']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title("Binary ROC Curve (OOF 5-Fold CV)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Clean-Class PR Curve (Minority Class, OOF)")
    axes[1].set_xlabel("Recall (Clean)")
    axes[1].set_ylabel("Precision (Clean)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "binary_roc_pr_curves.png", dpi=140)
    plt.close(fig)

    # Plot 3: Feature Importance
    if global_imp:
        fig, ax = plt.subplots(figsize=(8, 5))
        top = global_imp[:12][::-1]
        ax.barh([t["feature"] for t in top], [t["importance"] for t in top], color="#2c7fb8")
        ax.set_title(f"Binary Top Features ({top[0]['method']})")
        ax.set_xlabel("Importance (permutation macro-F1 drop)")
        fig.tight_layout()
        fig.savefig(out_dir / "binary_feature_importance.png", dpi=140)
        plt.close(fig)

    return {
        "task": "binary_mutant_vs_clean",
        "selected_model": best_name,
        "selected_cv_metrics": best_rec,
        "class_counts": {"clean_0": int((y_all == 0).sum()), "synthetic_mutant_1": int((y_all == 1).sum())},
        "all_models_cv": results_table,
        "holdout_test_info": {
            "test_samples": int(len(y_test)),
            "test_clean": int((y_test == 0).sum()),
            "test_mutant": int((y_test == 1).sum()),
            "f1_macro": round(float(f1_score(y_test, hy_pred, average="macro", zero_division=0)), 4),
            "note": "Small minority count in single project holdout; rely primarily on 5-fold StratifiedGroupKFold CV.",
        },
        "global_feature_importance": global_imp,
        "selected_feature_count": len(final_prep.selected_columns_),
        "dropped_constant_features": final_prep.dropped_constant_columns_,
    }


def _evaluate_multiclass(df: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Train, 5-fold StratifiedGroupKFold CV, and evaluate fault-family classes."""
    mut_df = df[(df["label"] == 1) & (df["fault_family"].notna()) & (df["fault_family"] != "clean")].copy()
    X_all = mut_df[FEATURE_COLUMNS].copy()
    le = LabelEncoder()
    y_all = le.fit_transform(mut_df["fault_family"].astype(str).to_numpy())
    class_names = list(le.classes_)
    group_col = "group_id" if "group_id" in mut_df.columns else "project_id"
    groups_all = mut_df[group_col].astype(str).to_numpy()
    n_classes = len(class_names)

    cv = StratifiedGroupKFold(n_splits=5)
    models_proto = _build_models("multiclass", n_classes)
    results_table: list[dict[str, Any]] = []
    oof_preds: dict[str, np.ndarray] = {}

    for mname in models_proto:
        oof_y = np.zeros(len(y_all), dtype=int)
        for tr_idx, va_idx in cv.split(X_all, y_all, groups_all):
            prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
            X_tr = prep.fit_transform(X_all.iloc[tr_idx])
            X_va = prep.transform(X_all.iloc[va_idx])
            mdl, use_sw = _build_models("multiclass", n_classes)[mname]
            _fit_model(mdl, X_tr, y_all[tr_idx], use_sw)
            oof_y[va_idx] = mdl.predict(X_va)

        oof_preds[mname] = oof_y
        results_table.append(
            {
                "model": mname,
                "cv_scheme": "5-fold StratifiedGroupKFold (project-grouped)",
                "accuracy": round(float(accuracy_score(y_all, oof_y)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_all, oof_y)), 4),
                "f1_macro": round(float(f1_score(y_all, oof_y, average="macro", zero_division=0)), 4),
                "f1_weighted": round(float(f1_score(y_all, oof_y, average="weighted", zero_division=0)), 4),
                "precision_macro": round(float(precision_score(y_all, oof_y, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_all, oof_y, average="macro", zero_division=0)), 4),
            }
        )

    best_rec = max(results_table, key=lambda r: (r["f1_macro"], r["balanced_accuracy"]))
    best_name = best_rec["model"]
    cls_rep = classification_report(
        y_all, oof_preds[best_name], target_names=class_names, output_dict=True, zero_division=0
    )

    # Holdout importance on group-split fold 0
    tr_idx_mc, te_idx_mc = next(cv.split(X_all, y_all, groups_all))
    hprep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_htr = hprep.fit_transform(X_all.iloc[tr_idx_mc])
    X_hte = hprep.transform(X_all.iloc[te_idx_mc])
    hmdl, use_sw_h = _build_models("multiclass", n_classes)[best_name]
    _fit_model(hmdl, X_htr, y_all[tr_idx_mc], use_sw_h)
    global_imp = compute_global_importance(
        hmdl, X_hte, y_all[te_idx_mc], hprep.selected_columns_, scoring="f1_macro", random_state=RANDOM_SEED
    )

    # Fit final deployed multi-class model + preprocessor + OOD on ALL validated mutants
    final_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_full_t = final_prep.fit_transform(X_all)
    final_model, use_sw_f = _build_models("multiclass", n_classes)[best_name]
    _fit_model(final_model, X_full_t, y_all, use_sw_f)
    ood = FeatureOODDetector(contamination=0.05, random_state=RANDOM_SEED).fit(X_full_t)

    joblib.dump({"model": final_model, "label_encoder": le}, MODEL_DIR / MULTICLASS_MODEL_FILE)
    final_prep.save(MODEL_DIR / MULTICLASS_PREP_FILE)
    ood.save(MODEL_DIR / MULTICLASS_OOD_FILE)

    pd.DataFrame(results_table).to_csv(out_dir / "multiclass_model_comparison.csv", index=False)

    # Plot: Confusion matrix
    fig, ax = plt.subplots(figsize=(7.5, 6))
    cm = confusion_matrix(y_all, oof_preds[best_name])
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False
    )
    ax.set_title(f"Fault-Family Classification (OOF 5-Fold CV) — {best_name}")
    fig.tight_layout()
    fig.savefig(out_dir / "multiclass_confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Plot: Model comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(results_table))
    w = 0.28
    ax.bar(x - w, [r["f1_macro"] for r in results_table], width=w, label="Macro F1")
    ax.bar(x, [r["balanced_accuracy"] for r in results_table], width=w, label="Balanced Acc")
    ax.bar(x + w, [r["accuracy"] for r in results_table], width=w, label="Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels([r["model"] for r in results_table], rotation=15)
    ax.set_ylim(0, 1.0)
    ax.set_title("Multi-Class Fault-Family Model Comparison (OOF 5-Fold CV)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "multiclass_model_comparison.png", dpi=140)
    plt.close(fig)

    # Plot: Feature Importance
    if global_imp:
        fig, ax = plt.subplots(figsize=(8, 5))
        top = global_imp[:12][::-1]
        ax.barh([t["feature"] for t in top], [t["importance"] for t in top], color="#31a354")
        ax.set_title(f"Fault-Family Top Features ({top[0]['method']})")
        ax.set_xlabel("Importance (permutation macro-F1 drop)")
        fig.tight_layout()
        fig.savefig(out_dir / "multiclass_feature_importance.png", dpi=140)
        plt.close(fig)

    return {
        "task": "multiclass_fault_family",
        "selected_model": best_name,
        "selected_cv_metrics": best_rec,
        "classes": class_names,
        "class_counts": {k: int(v) for k, v in Counter(mut_df["fault_family"]).items()},
        "all_models_cv": results_table,
        "per_class_report_oof": cls_rep,
        "global_feature_importance": global_imp,
        "selected_feature_count": len(final_prep.selected_columns_),
        "dropped_constant_features": final_prep.dropped_constant_columns_,
    }


def run_training() -> dict[str, Any]:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if MULTI_DEFECT_CSV.exists():
        print(f"[Engine 1] Loading Multi-Dataset Pool from {MULTI_DEFECT_CSV}...")
        df = pd.read_csv(MULTI_DEFECT_CSV)
        audit_summary = json.loads(MULTI_DEFECT_AUDIT_JSON.read_text(encoding="utf-8")) if MULTI_DEFECT_AUDIT_JSON.exists() else {}
        group_col = "group_id"
        ds_desc = (
            f"Multi-Dataset RTL Defect Pool ({len(df):,} validated: VeriBugBench v1.0 + "
            "HWE-bench real-world commit bugs/fixes + VeriDebug + CirFix + Clean Reference RTL)"
        )
        ver = "2.0.0-multidataset"
    else:
        print("[Engine 1] Rebuilding validated VeriBugBench v1.0 dataset with Phase 2 parser...")
        df, audit_summary = rebuild_validated_veribugbench()
        group_col = "project_id"
        ds_desc = "VeriBugBench v1.0 (MIT; synthetic inverse mutations only — 0 real-world commit bugs)"
        ver = "1.0.0"

    print(f"  Validated rows={len(df)}, groups={df[group_col].nunique()}, clean={(df['label']==0).sum()}, bug/mutant={(df['label']==1).sum()}")

    print("[Engine 1] Training & evaluating Binary task (5-fold StratifiedGroupKFold)...")
    bin_res = _evaluate_binary(df, EXPERIMENT_DIR)
    print(f"  Best Binary: {bin_res['selected_model']} | macro-F1={bin_res['selected_cv_metrics']['f1_macro']} | ROC-AUC={bin_res['selected_cv_metrics']['roc_auc']}")

    print("[Engine 1] Training & evaluating Multi-Class fault-family task...")
    mc_res = _evaluate_multiclass(df, EXPERIMENT_DIR)
    print(f"  Best Multi-Class: {mc_res['selected_model']} | macro-F1={mc_res['selected_cv_metrics']['f1_macro']} | bal_acc={mc_res['selected_cv_metrics']['balanced_accuracy']}")

    metadata = {
        "engine": "defect_detection",
        "version": ver,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "dataset": ds_desc,
        "dataset_audit_summary": audit_summary,
        "fault_family_map": FAULT_FAMILY_MAP,
        "disclaimer": DEFECT_ENGINE_DISCLAIMER,
        "binary_task": bin_res,
        "multiclass_task": mc_res,
    }
    (MODEL_DIR / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (EXPERIMENT_DIR / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Engine 1] Saved models to {MODEL_DIR} and reports/plots to {EXPERIMENT_DIR}")
    return metadata


if __name__ == "__main__":
    run_training()
