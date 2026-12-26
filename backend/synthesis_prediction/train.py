"""Reproducible training and evaluation pipeline for Engine 2: Synthesis Prediction.

Independently trains & evaluates regressors for every verified CircuitNet 3.0 target:
  - total_power, cell_count, max_at, wns, tns, max_cell_delay, mean_cell_delay
(Silicon 'area' is INTENTIONALLY excluded — unavailable in CircuitNet 3.0 release.)

Evaluation protocol:
- 5-fold GroupKFold grouped by normalized RTL hash / design key (zero leakage).
- Train-only TabularPreprocessor inside each fold.
- Reports MAE, RMSE, R^2, and MAPE (strictly positive targets only).
- Computes empirical OOF residual quantiles (p10/p90) for prediction intervals.
- Saves comparison tables, actual-vs-predicted plots, feature importance plots,
  models, preprocessor, and OOD detector.
"""
from __future__ import annotations

import json
import math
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
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.data_validation import audit_synthesis_records, write_pipeline_outputs
from backend.explainability import compute_global_importance
from backend.feature_extraction import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from backend.preprocessing import TabularPreprocessor
from backend.synthesis_prediction.config import (
    EXPERIMENT_DIR,
    METADATA_FILE,
    MODEL_DIR,
    OOD_FILE,
    PREP_FILE,
    RANDOM_SEED,
    SYNTHESIS_ENGINE_DISCLAIMER,
    TARGET_METADATA,
    TARGETS_CSV,
    UNSUPPORTED_TARGETS,
    VERIFIED_TARGETS,
)
from backend.uncertainty import FeatureOODDetector


def _build_regressors(use_log: bool) -> dict[str, Any]:
    def wrap(est: Any) -> Any:
        if use_log:
            return TransformedTargetRegressor(
                regressor=est, func=np.log1p, inverse_func=np.expm1, check_inverse=False
            )
        return est

    models: dict[str, Any] = {
        "Dummy_Median_Baseline": DummyRegressor(strategy="median"),
        "RandomForest": wrap(
            RandomForestRegressor(
                n_estimators=220,
                max_depth=16,
                min_samples_leaf=2,
                random_state=RANDOM_SEED,
                n_jobs=1,
            )
        ),
        "GradientBoosting": wrap(
            GradientBoostingRegressor(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                random_state=RANDOM_SEED,
            )
        ),
        "HistGradientBoosting": wrap(
            HistGradientBoostingRegressor(
                max_iter=180,
                max_depth=6,
                learning_rate=0.05,
                random_state=RANDOM_SEED,
            )
        ),
        "MLP_Lightweight": wrap(
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=350,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=RANDOM_SEED,
            )
        ),
    }
    try:
        import xgboost as xgb  # type: ignore

        models["XGBoost"] = wrap(
            xgb.XGBRegressor(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_SEED,
                n_jobs=1,
            )
        )
    except Exception:
        pass
    return models


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if np.any(y_true <= 0):
        return None
    return round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0), 3)


def _train_single_target(
    df_val: pd.DataFrame,
    target: str,
    meta: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    sub = df_val[df_val[target].notna()].copy()
    if meta["strictly_positive"]:
        sub = sub[sub[target] > 0].copy()

    X_all = sub[FEATURE_COLUMNS].copy()
    y_all = sub[target].to_numpy(dtype=float)
    # Group by normalized RTL hash so identical designs never leak across folds
    groups = sub["normalized_sha256"].astype(str).to_numpy()
    n_samples = len(sub)

    gkf = GroupKFold(n_splits=5)
    candidates: list[tuple[str, bool]] = []
    proto_raw = _build_regressors(False)
    for mname in proto_raw:
        candidates.append((mname, False))
        if meta["allow_log_transform"] and mname != "Dummy_Median_Baseline":
            candidates.append((f"{mname}_log1p", True))

    results: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}

    for label_name, use_log in candidates:
        base_name = label_name.replace("_log1p", "")
        oof_pred = np.zeros(n_samples, dtype=float)
        for tr_idx, va_idx in gkf.split(X_all, y_all, groups):
            prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
            X_tr = prep.fit_transform(X_all.iloc[tr_idx])
            X_va = prep.transform(X_all.iloc[va_idx])
            mdl = _build_regressors(use_log)[base_name]
            mdl.fit(X_tr, y_all[tr_idx])
            preds = mdl.predict(X_va)
            if meta["strictly_positive"]:
                preds = np.maximum(preds, 1e-6)
            oof_pred[va_idx] = preds

        oof_store[label_name] = oof_pred
        mae = float(mean_absolute_error(y_all, oof_pred))
        rmse = float(root_mean_squared_error(y_all, oof_pred))
        r2 = float(r2_score(y_all, oof_pred))
        mape = _safe_mape(y_all, oof_pred) if meta["mape_appropriate"] else None
        results.append(
            {
                "target": target,
                "model": label_name,
                "n_samples": n_samples,
                "mae": round(mae, 6),
                "rmse": round(rmse, 6),
                "r2": round(r2, 4),
                "mape_pct": mape,
                "use_log1p": use_log,
            }
        )

    real_results = [r for r in results if not r["model"].startswith("Dummy_")]
    if meta.get("allow_log_transform", False):
        log_pool = [r for r in real_results if r["use_log1p"] and r["r2"] > -1.0]
        pool = log_pool if log_pool else real_results
        selection_rule = "max(r2, -mae) among log1p strictly-positive models"
    else:
        pool = real_results
        selection_rule = "max(r2, -rmse)"
    best_rec = max(pool, key=lambda r: (r["r2"], -r["mae"], -r["rmse"]))
    best_label = best_rec["model"]
    best_base = best_label.replace("_log1p", "")
    best_log = best_rec["use_log1p"]
    best_oof = oof_store[best_label]

    # Empirical OOF residual quantiles (p10, p90) for honest uncertainty interval
    residuals = y_all - best_oof
    res_p10 = float(np.percentile(residuals, 10))
    res_p90 = float(np.percentile(residuals, 90))
    # Also compute relative residuals for strictly positive heavy-tail targets
    rel_p10 = float(np.percentile((y_all - best_oof) / np.maximum(best_oof, 1e-6), 10)) if meta["strictly_positive"] else None
    rel_p90 = float(np.percentile((y_all - best_oof) / np.maximum(best_oof, 1e-6), 90)) if meta["strictly_positive"] else None

    # Holdout-style permutation importance on last CV fold
    last_tr, last_va = list(gkf.split(X_all, y_all, groups))[-1]
    iprep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_itr = iprep.fit_transform(X_all.iloc[last_tr])
    X_iva = iprep.transform(X_all.iloc[last_va])
    imdl = _build_regressors(best_log)[best_base]
    imdl.fit(X_itr, y_all[last_tr])
    imp = compute_global_importance(
        imdl, X_iva, y_all[last_va], iprep.selected_columns_, scoring="r2", random_state=RANDOM_SEED
    )

    # Fit final deployed model on all validated rows for this target
    final_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_full_t = final_prep.fit_transform(X_all)
    final_mdl = _build_regressors(best_log)[best_base]
    final_mdl.fit(X_full_t, y_all)

    # Save target-specific artifacts (keeps each target's preprocessor independent!)
    joblib.dump(final_mdl, MODEL_DIR / f"{target}_model.joblib")
    final_prep.save(MODEL_DIR / f"{target}_preprocessor.joblib")

    # Save CSV + plots
    pd.DataFrame(results).sort_values("r2", ascending=False).to_csv(
        out_dir / f"{target}_model_comparison.csv", index=False
    )

    # Plot: Actual vs Predicted (OOF 5-Fold GroupKFold)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.scatter(y_all, best_oof, alpha=0.55, s=24, edgecolors="none", color="#2c7fb8")
    lo = min(float(np.min(y_all)), float(np.min(best_oof)))
    hi = max(float(np.max(y_all)), float(np.max(best_oof)))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="Ideal y = x")
    ax.set_xlabel(f"Actual {meta['display_name']}")
    ax.set_ylabel(f"Predicted {meta['display_name']} (OOF)")
    ax.set_title(
        f"{meta['display_name']} — {best_label}\n"
        f"R²={best_rec['r2']:.3f}, RMSE={best_rec['rmse']:.4g}, MAE={best_rec['mae']:.4g} (n={n_samples})"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{target}_actual_vs_pred.png", dpi=140)
    plt.close(fig)

    # Plot: Feature Importance
    if imp:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        top = imp[:12][::-1]
        ax.barh([t["feature"] for t in top], [t["importance"] for t in top], color="#d95f0e")
        ax.set_xlabel("Permutation Importance (R² drop)")
        ax.set_title(f"{meta['display_name']} — Top Features ({best_label})")
        fig.tight_layout()
        fig.savefig(out_dir / f"{target}_feature_importance.png", dpi=140)
        plt.close(fig)

    print(
        f"  [{target:16s}] n={n_samples} best={best_label:28s} "
        f"R²={best_rec['r2']:+.4f} RMSE={best_rec['rmse']:.4g} MAE={best_rec['mae']:.4g}"
        + (f" MAPE={best_rec['mape_pct']:.1f}%" if best_rec["mape_pct"] is not None else "")
    )

    return {
        "target": target,
        "meta": meta,
        "n_samples": n_samples,
        "selected_model": best_label,
        "selection_criterion": selection_rule,
        "use_log1p": best_log,
        "selected_cv_metrics": best_rec,
        "all_models_cv": sorted(results, key=lambda r: r["r2"], reverse=True),
        "residual_interval_p10_p90": {
            "abs_residual_p10": round(res_p10, 6),
            "abs_residual_p90": round(res_p90, 6),
            "rel_residual_p10": round(rel_p10, 6) if rel_p10 is not None else None,
            "rel_residual_p90": round(rel_p90, 6) if rel_p90 is not None else None,
            "method": "5-fold OOF empirical residual quantiles (10th–90th percentile)",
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
    if not TARGETS_CSV.exists():
        raise FileNotFoundError(
            f"Missing extracted targets CSV: {TARGETS_CSV}. Run fetch_dataset.py first."
        )

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(TARGETS_CSV)
    records = []
    for r in raw_df.to_dict(orient="records"):
        if r.get("fetch_status") != "ok" or not r.get("rtl_path"):
            continue
        records.append(
            {
                "record_id": r["design_key"],
                "design_family": r["design_key"],
                "rtl_path": r["rtl_path"],
                "report_matched": any(
                    r.get(t) is not None and not (isinstance(r.get(t), float) and math.isnan(r.get(t)))
                    for t in VERIFIED_TARGETS
                ),
                "is_augmented": False,
                "technology_node": "unspecified_excluded_pdk",
                **{t: r.get(t) for t in VERIFIED_TARGETS},
            }
        )

    print(f"[Engine 2] Auditing {len(records)} fetched canonical CircuitNet 3.0 designs...")
    audit_res = audit_synthesis_records(
        records,
        dataset_name="CircuitNet 3.0 (canonical unmutated subset)",
        target_cols=VERIFIED_TARGETS,
    )
    write_pipeline_outputs(audit_res, "circuitnet3_canon600")
    df_val = audit_res["validated_df"].copy()
    print(
        f"  Validated={len(df_val)} | Unverified={audit_res['summary']['unverified_count']} | "
        f"Excluded={audit_res['summary']['excluded_count']}"
    )

    # Fit shared Engine-2 OOD detector (separate from Engine 1!)
    shared_prep = TabularPreprocessor(FEATURE_COLUMNS, scaler_type="robust")
    X_ood = shared_prep.fit_transform(df_val[FEATURE_COLUMNS])
    ood = FeatureOODDetector(contamination=0.05, random_state=RANDOM_SEED).fit(X_ood)
    shared_prep.save(MODEL_DIR / PREP_FILE)
    ood.save(MODEL_DIR / OOD_FILE)

    print("[Engine 2] Training per-target regressors (5-fold GroupKFold)...")
    target_reports: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for target in VERIFIED_TARGETS:
        rep = _train_single_target(df_val, target, TARGET_METADATA[target], EXPERIMENT_DIR)
        target_reports[target] = rep
        m = rep["selected_cv_metrics"]
        summary_rows.append(
            {
                "target": target,
                "best_model": rep["selected_model"],
                "n_samples": rep["n_samples"],
                "r2": m["r2"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "mape_pct": m["mape_pct"],
            }
        )

    pd.DataFrame(summary_rows).to_csv(EXPERIMENT_DIR / "all_targets_summary.csv", index=False)

    # Overall summary bar chart of R^2 across targets
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    t_names = [r["target"] for r in summary_rows]
    r2_vals = [r["r2"] for r in summary_rows]
    colors = ["#2c7fb8" if v >= 0.5 else ("#feb24c" if v >= 0.2 else "#de2d26") for v in r2_vals]
    ax.bar(t_names, r2_vals, color=colors)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("5-Fold GroupKFold OOF R²")
    ax.set_title("Engine 2 — Best Model R² by Verified Target (CircuitNet 3.0)")
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(r2_vals):
        ax.text(i, v + 0.02 if v >= 0 else v - 0.05, f"{v:.2f}", ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(EXPERIMENT_DIR / "all_targets_r2_summary.png", dpi=140)
    plt.close(fig)

    metadata = {
        "engine": "synthesis_prediction",
        "version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "dataset": "CircuitNet 3.0 canonical unmutated subset (Apache-2.0; PDK/.lib & units omitted)",
        "dataset_audit_summary": audit_res["summary"],
        "supported_targets": VERIFIED_TARGETS,
        "unsupported_targets": UNSUPPORTED_TARGETS,
        "disclaimer": SYNTHESIS_ENGINE_DISCLAIMER,
        "targets": target_reports,
    }
    (MODEL_DIR / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (EXPERIMENT_DIR / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Engine 2] Saved models to {MODEL_DIR} and reports/plots to {EXPERIMENT_DIR}")
    return metadata


if __name__ == "__main__":
    run_training()
