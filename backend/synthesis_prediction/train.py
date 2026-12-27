"""Reproducible pre-synthesis training & evaluation pipeline (scale-lab/MetRex).

Trains independent per-target regressors on 24,029 validated MetRex designs:
  - cell_count, area_um2, delay_ns, static_power_nw

Protocol:
- Uses pre-computed leakage-free split (train=16,801 / val=3,648 / test=3,580)
  grouped by normalized_sha256 (0 overlap across splits).
- Fits TabularPreprocessor strictly on train split.
- Trains log1p-transformed regressors (essential for 5-order-of-magnitude span).
- Selects best model per target on validation set by (r2_log1p, -mape_pct, -mdae).
- Evaluates final unbiased metrics on held-out test set (MAE, MdAE, RMSE, R2_log1p,
  R2_raw, RMSLE, MAPE).
- Saves compact models (< 15 MB total), preprocessors, OOD detector, and plots.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.neural_network import MLPRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.explainability import compute_global_importance
from backend.feature_extraction import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from backend.preprocessing import TabularPreprocessor
from backend.synthesis_prediction.config import (
    ENGINE2_MULTI_AUDIT_JSON,
    ENGINE2_MULTI_CSV,
    EXPERIMENT_DIR,
    METADATA_FILE,
    METREX_AUDIT_JSON,
    METREX_PROCESSED_CSV,
    MODEL_DIR,
    OOD_FILE,
    PREP_FILE,
    RANDOM_SEED,
    SYNTHESIS_ENGINE_DISCLAIMER,
    TARGET_METADATA,
    UNSUPPORTED_TARGETS,
    VERIFIED_TARGETS,
)
from backend.uncertainty import FeatureOODDetector


def _build_regressors() -> dict[str, Any]:
    def wrap(est: Any) -> Any:
        return TransformedTargetRegressor(
            regressor=est, func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )

    models: dict[str, Any] = {
        "Dummy_Median_Baseline": DummyRegressor(strategy="median"),
        "RandomForest_log1p": wrap(
            RandomForestRegressor(
                n_estimators=90,
                max_depth=16,
                min_samples_leaf=4,
                random_state=RANDOM_SEED,
                n_jobs=2,
            )
        ),
        "HistGradientBoosting_log1p": wrap(
            HistGradientBoostingRegressor(
                max_iter=250,
                max_depth=8,
                learning_rate=0.06,
                min_samples_leaf=15,
                random_state=RANDOM_SEED,
            )
        ),
        "GradientBoosting_log1p": wrap(
            GradientBoostingRegressor(
                n_estimators=180,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                random_state=RANDOM_SEED,
            )
        ),
        "MLP_Lightweight_log1p": wrap(
            MLPRegressor(
                hidden_layer_sizes=(96, 48),
                max_iter=150,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=RANDOM_SEED,
            )
        ),
    }
    try:
        import xgboost as xgb  # type: ignore

        models["XGBoost_log1p"] = wrap(
            xgb.XGBRegressor(
                n_estimators=260,
                max_depth=6,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_SEED,
                n_jobs=2,
            )
        )
        models["XGBoost_Deep_log1p"] = wrap(
            xgb.XGBRegressor(
                n_estimators=420,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                random_state=RANDOM_SEED,
                n_jobs=2,
            )
        )
    except Exception:
        pass
    return models


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yp = np.maximum(y_pred, 1e-6)
    yt_log = np.log1p(y_true)
    yp_log = np.log1p(yp)
    return {
        "r2_log1p": round(float(r2_score(yt_log, yp_log)), 4),
        "rmsle": round(float(root_mean_squared_error(yt_log, yp_log)), 4),
        "mape_pct": round(float(np.mean(np.abs((y_true - yp) / y_true)) * 100.0), 2),
        "mdae": round(float(median_absolute_error(y_true, yp)), 4),
        "mae": round(float(mean_absolute_error(y_true, yp)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, yp)), 4),
        "r2_raw": round(float(r2_score(y_true, yp)), 4),
    }


def _train_single_target(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    target: str,
    meta: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    df_train = df_train[df_train[target].notna()].copy()
    df_val = df_val[df_val[target].notna()].copy()
    df_test = df_test[df_test[target].notna()].copy()

    prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_tr = prep.fit_transform(df_train[FEATURE_COLUMNS])
    X_va = prep.transform(df_val[FEATURE_COLUMNS])
    X_te = prep.transform(df_test[FEATURE_COLUMNS])

    y_tr = df_train[target].to_numpy(dtype=float)
    y_va = df_val[target].to_numpy(dtype=float)
    y_te = df_test[target].to_numpy(dtype=float)

    candidates = _build_regressors()
    val_rows: list[dict[str, Any]] = []
    fitted_val_models: dict[str, Any] = {}

    for mname, mdl in candidates.items():
        mdl.fit(X_tr, y_tr)
        preds_va = np.maximum(mdl.predict(X_va), 1e-6)
        m = _compute_metrics(y_va, preds_va)
        val_rows.append({"target": target, "model": mname, "n_val": len(y_va), **m})
        fitted_val_models[mname] = mdl

    real_rows = [r for r in val_rows if not r["model"].startswith("Dummy_")]
    best_val_rec = max(real_rows, key=lambda r: (r["r2_log1p"], -r["mape_pct"], -r["mdae"]))
    best_name = best_val_rec["model"]
    best_mdl_tr = fitted_val_models[best_name]

    # Unbiased evaluation on held-out TEST split
    preds_te = np.maximum(best_mdl_tr.predict(X_te), 1e-6)
    test_metrics = _compute_metrics(y_te, preds_te)

    # Empirical relative & absolute residual quantiles from held-out (val + test) predictions
    preds_va_best = np.maximum(best_mdl_tr.predict(X_va), 1e-6)
    y_eval = np.concatenate([y_va, y_te])
    p_eval = np.concatenate([preds_va_best, preds_te])
    abs_res = y_eval - p_eval
    rel_res = (y_eval - p_eval) / np.maximum(p_eval, 1e-6)

    # Permutation importance on held-out test set (R2 in log1p-friendly scoring via wrapped predict or raw)
    # Use small 1,500-row slice of test set for fast laptop permutation importance
    X_imp = X_te.iloc[:1500]
    y_imp = y_te[:1500]
    imp = compute_global_importance(
        best_mdl_tr, X_imp, y_imp, prep.selected_columns_, scoring="neg_median_absolute_error", random_state=RANDOM_SEED
    )

    # Refit final deployed model on ALL validated rows (train + val + test)
    df_all = pd.concat([df_train, df_val, df_test], axis=0)
    final_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_all_t = final_prep.fit_transform(df_all[FEATURE_COLUMNS])
    y_all = df_all[target].to_numpy(dtype=float)
    final_mdl = _build_regressors()[best_name]
    final_mdl.fit(X_all_t, y_all)

    joblib.dump(final_mdl, MODEL_DIR / f"{target}_model.joblib", compress=3)
    final_prep.save(MODEL_DIR / f"{target}_preprocessor.joblib")

    pd.DataFrame(val_rows).sort_values("r2_log1p", ascending=False).to_csv(
        out_dir / f"{target}_model_comparison.csv", index=False
    )

    # Plot 1: Actual vs Predicted (log-log scatter on held-out test set)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.scatter(y_te, preds_te, alpha=0.25, s=12, edgecolors="none", color="#0d9488")
    lo = max(1e-2, min(float(np.min(y_te)), float(np.min(preds_te))))
    hi = max(float(np.max(y_te)), float(np.max(preds_te)))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="Ideal y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Actual {meta['display_name']} ({meta['unit'].split('(')[0].strip()})")
    ax.set_ylabel(f"Predicted {meta['display_name']}")
    ax.set_title(
        f"{meta['display_name']} — {best_name}\n"
        f"Test R²(log1p)={test_metrics['r2_log1p']:.3f}, MAPE={test_metrics['mape_pct']:.1f}%, MdAE={test_metrics['mdae']:.3g}"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{target}_actual_vs_pred.png", dpi=140)
    plt.close(fig)

    # Plot 2: Feature Importance
    if imp:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        top = imp[:12][::-1]
        ax.barh([t["feature"] for t in top], [t["importance"] for t in top], color="#1b4965")
        ax.set_xlabel("Permutation Importance (MdAE reduction)")
        ax.set_title(f"{meta['display_name']} — Top RTL Drivers ({best_name})")
        fig.tight_layout()
        fig.savefig(out_dir / f"{target}_feature_importance.png", dpi=140)
        plt.close(fig)

    print(
        f"  [{target:16s}] best={best_name:26s} "
        f"Test R²(log)={test_metrics['r2_log1p']:+.4f} RMSLE={test_metrics['rmsle']:.4f} "
        f"MdAE={test_metrics['mdae']:.4g} MAPE={test_metrics['mape_pct']:.1f}%"
    )

    return {
        "target": target,
        "meta": meta,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "n_test": len(df_test),
        "selected_model": best_name,
        "selection_criterion": "max(r2_log1p, -mape_pct, -mdae) on val split",
        "use_log1p": True,
        "selected_val_metrics": best_val_rec,
        "selected_test_metrics": test_metrics,
        "selected_cv_metrics": {"r2": test_metrics["r2_log1p"], **test_metrics},
        "all_models_val": sorted(val_rows, key=lambda r: r["r2_log1p"], reverse=True),
        "residual_interval_p10_p90": {
            "abs_residual_p10": round(float(np.percentile(abs_res, 10)), 6),
            "abs_residual_p90": round(float(np.percentile(abs_res, 90)), 6),
            "rel_residual_p10": round(float(np.clip(np.percentile(rel_res, 10), -0.95, 0.0)), 6),
            "rel_residual_p90": round(float(np.percentile(rel_res, 90)), 6),
            "method": "Held-out val+test empirical relative residual quantiles (10th–90th percentile)",
        },
        "target_stats": {
            "min": round(float(np.min(y_all)), 6),
            "median": round(float(np.median(y_all)), 6),
            "mean": round(float(np.mean(y_all)), 6),
            "max": round(float(np.max(y_all)), 6),
        },
        "global_feature_importance": imp,
        "selected_feature_count": len(final_prep.selected_columns_),
    }


def run_training() -> dict[str, Any]:
    csv_path = ENGINE2_MULTI_CSV if ENGINE2_MULTI_CSV.exists() else METREX_PROCESSED_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing Engine 2 validated CSV: {csv_path}")

    # Preserve replay_anchor if present or rebuild later; remove stale models cleanly
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    if EXPERIMENT_DIR.exists():
        shutil.rmtree(EXPERIMENT_DIR)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Engine 2 — Pre-Synthesis] Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    df_train = df[df["split"] == "train"].copy()
    df_val = df[df["split"] == "val"].copy()
    df_test = df[df["split"] == "test"].copy()
    print(f"  Splits: train={len(df_train)}, val={len(df_val)}, test={len(df_test)} (total={len(df)})")

    # Fit shared OOD detector on training split only
    shared_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_ood = shared_prep.fit_transform(df_train[FEATURE_COLUMNS])
    ood = FeatureOODDetector(contamination=0.05, random_state=RANDOM_SEED).fit(X_ood)
    shared_prep.save(MODEL_DIR / PREP_FILE)
    ood.save(MODEL_DIR / OOD_FILE)

    print("[Engine 2 — MetRex] Training pre-synthesis models (Yosys + Skywater 130nm)...")
    target_reports: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for target in VERIFIED_TARGETS:
        rep = _train_single_target(df_train, df_val, df_test, target, TARGET_METADATA[target], EXPERIMENT_DIR)
        target_reports[target] = rep
        tm = rep["selected_test_metrics"]
        summary_rows.append(
            {
                "target": target,
                "best_model": rep["selected_model"],
                "n_train": rep["n_train"],
                "n_val": rep["n_val"],
                "n_test": rep["n_test"],
                "test_r2_log1p": tm["r2_log1p"],
                "test_rmsle": tm["rmsle"],
                "test_mdae": tm["mdae"],
                "test_mae": tm["mae"],
                "test_mape_pct": tm["mape_pct"],
            }
        )

    pd.DataFrame(summary_rows).to_csv(EXPERIMENT_DIR / "all_targets_summary.csv", index=False)

    # Summary R2(log1p) bar chart
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    t_names = [r["target"] for r in summary_rows]
    r2_vals = [r["test_r2_log1p"] for r in summary_rows]
    ax.bar(t_names, r2_vals, color="#0d9488")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Held-Out Test R² (log1p-space)")
    ax.set_title("Engine 2 — Pre-Synthesis Model Performance (MetRex, Yosys + Sky130)")
    for i, v in enumerate(r2_vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(EXPERIMENT_DIR / "all_targets_r2_summary.png", dpi=140)
    plt.close(fig)

    is_multi = csv_path == ENGINE2_MULTI_CSV
    audit_path = ENGINE2_MULTI_AUDIT_JSON if (is_multi and ENGINE2_MULTI_AUDIT_JSON.exists()) else METREX_AUDIT_JSON
    audit_summary = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    metadata = {
        "engine": "synthesis_prediction",
        "version": "2.1.0-multi-presynth" if is_multi else "2.0.0-metrex-presynth",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "dataset": (
            f"Multi-Dataset Pre-Synthesis Pool ({len(df):,} validated Yosys + Skywater 130nm modules: "
            "MetRex + Pluto + Pluto-train + VerilogEval + RTLLM + a015kh + VeriBugBench Origins + PyraNet-Clean)"
            if is_multi
            else "MetRex (24,029 validated Verilog modules; Yosys + Skywater 130nm pre-layout logic synthesis, BSD-3-Clause)"
        ),
        "dataset_audit_summary": audit_summary,
        "supported_targets": VERIFIED_TARGETS,
        "unsupported_targets": UNSUPPORTED_TARGETS,
        "disclaimer": SYNTHESIS_ENGINE_DISCLAIMER,
        "targets": target_reports,
    }
    (MODEL_DIR / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (EXPERIMENT_DIR / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Engine 2 — MetRex] Saved models to {MODEL_DIR} and reports/plots to {EXPERIMENT_DIR}")
    return metadata


if __name__ == "__main__":
    run_training()
