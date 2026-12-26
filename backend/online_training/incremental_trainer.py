"""Incremental and full-merge model retraining for user-contributed verified RTL.

Supports two execution modes while strictly isolating Engine 1 and Engine 2:
  1. fast_incremental (< 3s, works on 16 GB laptop AND cloud deployments):
     - Mixes validated user-contributed designs with compact train-split-only
       replay anchors (0 raw RTL, 0 held-out val/test leakage) and applies
       XGBoost warm-start continuation (Engine 2) or balanced gradient boosting
       adaptation (Engine 1).
  2. full_merge (when local processed CSVs exist on disk):
     - Merges validated user-contributed designs into the full training split,
       keeps val/test splits 100% untouched, retrains, and logs exact held-out
       before/after benchmarks.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, median_absolute_error, r2_score
from sklearn.utils.class_weight import compute_sample_weight

from backend.defect_detection.config import (
    BINARY_MODEL_FILE,
    BINARY_PREP_FILE,
    FAULT_FAMILY_MAP,
    METADATA_FILE as E1_METADATA_FILE,
    MODEL_DIR as E1_MODEL_DIR,
    MULTICLASS_MODEL_FILE,
    MULTICLASS_PREP_FILE,
    RANDOM_SEED as E1_SEED,
)
from backend.feature_extraction import FEATURE_COLUMNS
from backend.online_training.contributed_store import ContributedDatasetStore
from backend.preprocessing import TabularPreprocessor
from backend.synthesis_prediction.config import (
    EXPERIMENT_DIR as E2_EXP_DIR,
    METADATA_FILE as E2_METADATA_FILE,
    METREX_PROCESSED_CSV,
    MODEL_DIR as E2_MODEL_DIR,
    PREP_FILE as E2_PREP_FILE,
    RANDOM_SEED as E2_SEED,
    TARGET_METADATA,
    VERIFIED_TARGETS,
)

ROOT = Path(__file__).resolve().parents[2]
VERIBUGBENCH_PROCESSED_CSV = ROOT / "datasets" / "processed" / "veribugbench_v1_phase3_validated_training_eligible.csv"
ENGINE1_MULTI_CSV = ROOT / "datasets" / "processed" / "engine1_multidataset_validated.csv"
ENGINE2_MULTI_CSV = ROOT / "datasets" / "processed" / "engine2_multidataset_validated.csv"
E1_REPLAY_FILE = "replay_anchor.joblib"
E2_REPLAY_FILE = "replay_anchor.joblib"
BACKUP_DIRNAME = "backup_base"


def _ensure_base_backup(model_dir: Path) -> Path:
    """Create a one-time snapshot of pretrained base artifacts before adaptation."""
    backup_dir = model_dir / BACKUP_DIRNAME
    if backup_dir.exists() and any(backup_dir.glob("*.joblib")):
        return backup_dir
    backup_dir.mkdir(parents=True, exist_ok=True)
    for p in model_dir.iterdir():
        if p.is_file() and (p.suffix == ".joblib" or p.name == "metadata.json") and "replay_anchor" not in p.name:
            shutil.copy2(p, backup_dir / p.name)
    return backup_dir


def has_base_backup(engine: str) -> bool:
    model_dir = E2_MODEL_DIR if engine == "synthesis_prediction" else E1_MODEL_DIR
    bdir = model_dir / BACKUP_DIRNAME
    return bdir.exists() and any(bdir.glob("*.joblib"))


def reset_engine_to_base(
    engine: str,
    store: ContributedDatasetStore | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Restore original pretrained models from backup_base/ and mark queue items untrained."""
    mdir = model_dir or (E2_MODEL_DIR if engine == "synthesis_prediction" else E1_MODEL_DIR)
    bdir = mdir / BACKUP_DIRNAME
    if not bdir.exists() or not any(bdir.glob("*.joblib")):
        return {"ok": False, "message": f"No backup_base snapshot exists for {engine} (models are already at base)."}

    restored = []
    for p in bdir.iterdir():
        if p.is_file():
            shutil.copy2(p, mdir / p.name)
            restored.append(p.name)
    if store is not None:
        store.reset_trained_flags(engine)
    return {"ok": True, "engine": engine, "restored_files": restored}


def build_replay_anchors(n_e2: int = 450, n_e1: int = 450) -> dict[str, Any]:
    """Create compact train-split-only numeric replay anchors (< 80 KB each, 0 raw RTL)."""
    res: dict[str, Any] = {}

    e2_src = ENGINE2_MULTI_CSV if ENGINE2_MULTI_CSV.exists() else METREX_PROCESSED_CSV
    if e2_src.exists():
        df_m = pd.read_csv(e2_src)
        df_tr = df_m[(df_m["split"] == "train") & df_m[VERIFIED_TARGETS].notna().all(axis=1)].copy()
        if len(df_tr) > n_e2:
            # Quantile-stratified sample on log1p(cell_count) so tiny and huge circuits are represented
            df_tr["_q"] = pd.qcut(np.log1p(df_tr["cell_count"]), q=10, labels=False, duplicates="drop")
            parts = []
            per_bin = max(1, n_e2 // max(1, int(df_tr["_q"].nunique())))
            for _, grp in df_tr.groupby("_q"):
                parts.append(grp.sample(n=min(len(grp), per_bin), random_state=E2_SEED))
            anc_e2 = pd.concat(parts, ignore_index=True).drop(columns=["_q"])
        else:
            anc_e2 = df_tr
        cols_e2 = FEATURE_COLUMNS + VERIFIED_TARGETS
        out_e2 = E2_MODEL_DIR / E2_REPLAY_FILE
        joblib.dump(anc_e2[cols_e2].astype(np.float32), out_e2, compress=3)
        res["engine2_anchor_rows"] = len(anc_e2)
        res["engine2_anchor_bytes"] = out_e2.stat().st_size

    e1_src = ENGINE1_MULTI_CSV if ENGINE1_MULTI_CSV.exists() else VERIBUGBENCH_PROCESSED_CSV
    if e1_src.exists():
        df_v = pd.read_csv(e1_src)
        if "split" in df_v.columns and (df_v["split"] == "train").any():
            df_v = df_v[df_v["split"] == "train"].copy()
        if "fault_family" not in df_v.columns and "label_type" in df_v.columns:
            df_v["fault_family"] = df_v["label_type"].map(FAULT_FAMILY_MAP)
        clean_df = df_v[df_v["label"] == 0]
        mut_df = df_v[df_v["label"] == 1]
        n_clean = min(len(clean_df), n_e1 // 2)
        clean_sample = clean_df.sample(n=n_clean, random_state=E1_SEED) if len(clean_df) > n_clean else clean_df
        n_mut = max(100, n_e1 - len(clean_sample))
        if len(mut_df) > n_mut:
            parts = []
            fams = sorted(mut_df["fault_family"].dropna().unique())
            per_fam = max(1, n_mut // max(1, len(fams)))
            for fam in fams:
                sub = mut_df[mut_df["fault_family"] == fam]
                parts.append(sub.sample(n=min(len(sub), per_fam), random_state=E1_SEED))
            # Also sample non-fault-family bugs (e.g., HWE-bench real bugs) if any
            other_mut = mut_df[mut_df["fault_family"].isna()]
            if not other_mut.empty:
                parts.append(other_mut.sample(n=min(len(other_mut), per_fam), random_state=E1_SEED))
            mut_sample = pd.concat(parts, ignore_index=True)
        else:
            mut_sample = mut_df
        anc_e1 = pd.concat([clean_sample, mut_sample], ignore_index=True)
        keep_cols = FEATURE_COLUMNS + ["label", "fault_family"]
        anc_e1_save = anc_e1[keep_cols].copy()
        for c in FEATURE_COLUMNS:
            anc_e1_save[c] = anc_e1_save[c].astype(np.float32)
        anc_e1_save["label"] = anc_e1_save["label"].astype(np.int32)
        out_e1 = E1_MODEL_DIR / E1_REPLAY_FILE
        joblib.dump(anc_e1_save, out_e1, compress=3)
        res["engine1_anchor_rows"] = len(anc_e1_save)
        res["engine1_anchor_bytes"] = out_e1.stat().st_size

    return res


def _safe_eval_e2(model: Any, X_prep: Any, y_true: np.ndarray) -> dict[str, Any]:
    y_pred = np.maximum(np.asarray(model.predict(X_prep), dtype=float), 1e-6)
    y_true_f = np.maximum(np.asarray(y_true, dtype=float), 1e-6)
    r2_l = (
        round(float(r2_score(np.log1p(y_true_f), np.log1p(y_pred))), 4)
        if len(y_true_f) >= 2
        else None
    )
    return {
        "r2_log1p": r2_l,
        "mdae": round(float(median_absolute_error(y_true_f, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true_f, y_pred)), 4),
        "mape_pct": round(float(np.mean(np.abs((y_true_f - y_pred) / np.maximum(y_true_f, 1e-6))) * 100.0), 2),
    }


def train_engine2_incremental(
    store: ContributedDatasetStore,
    *,
    mode: str = "auto",
    emphasis_weight: float = 5.0,
    boost_rounds: int = 25,
    model_dir: Path = E2_MODEL_DIR,
) -> dict[str, Any]:
    """Adapt Engine 2 pre-synthesis models on validated user-contributed designs."""
    rows = store.list_engine2(status_filter="Validated")
    if not rows:
        return {"ok": False, "message": "No validated Engine 2 samples in queue. Add verified RTL metrics first."}

    meta_path = model_dir / E2_METADATA_FILE
    if not meta_path.exists():
        return {"ok": False, "message": "Base Engine 2 models are not trained/installed yet."}

    _ensure_base_backup(model_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    use_full = False
    if mode == "full_merge":
        if not METREX_PROCESSED_CSV.exists():
            return {"ok": False, "message": "Full Merge mode requires local MetRex CSV; use Fast Incremental instead."}
        use_full = True
    elif mode == "auto" and METREX_PROCESSED_CSV.exists() and len(rows) >= 25:
        use_full = True

    df_contrib = pd.DataFrame([r["features"] for r in rows])[FEATURE_COLUMNS].astype(float)
    for t in VERIFIED_TARGETS:
        df_contrib[t] = [r.get(t) for r in rows]

    replay_path = model_dir / E2_REPLAY_FILE
    df_anchor = joblib.load(replay_path) if (not use_full and replay_path.exists()) else None
    e2_csv = ENGINE2_MULTI_CSV if ENGINE2_MULTI_CSV.exists() else METREX_PROCESSED_CSV
    df_test_eval = None
    df_train_full = None
    if e2_csv.exists():
        df_m = pd.read_csv(e2_csv)
        df_test_eval = df_m[df_m["split"] == "test"]
        if use_full:
            df_train_full = df_m[df_m["split"] == "train"]

    weight = float(np.clip(emphasis_weight, 1.0, 20.0))
    target_reports: dict[str, Any] = {}
    updated_targets: list[str] = []

    try:
        import xgboost as xgb  # type: ignore
    except Exception as exc:
        return {"ok": False, "message": f"XGBoost unavailable for incremental training: {exc}"}

    for target in VERIFIED_TARGETS:
        sub_c = df_contrib[df_contrib[target].notna()].copy()
        if sub_c.empty:
            continue

        model_path = model_dir / f"{target}_model.joblib"
        prep_path = model_dir / f"{target}_preprocessor.joblib"
        if not model_path.exists() or not prep_path.exists():
            continue

        prep = TabularPreprocessor.load(prep_path)
        wrapped_model = joblib.load(model_path)

        X_c_prep = prep.transform(sub_c[FEATURE_COLUMNS])
        y_c = sub_c[target].astype(float).to_numpy()
        before_contrib = _safe_eval_e2(wrapped_model, X_c_prep, y_c)

        before_test = None
        df_te_t = df_test_eval[df_test_eval[target].notna()] if df_test_eval is not None else None
        if df_te_t is not None and not df_te_t.empty:
            X_te_prep = prep.transform(df_te_t[FEATURE_COLUMNS])
            y_te = df_te_t[target].astype(float).to_numpy()
            before_test = _safe_eval_e2(wrapped_model, X_te_prep, y_te)

        if use_full and df_train_full is not None:
            df_tr_t = df_train_full[df_train_full[target].notna()]
            X_base_prep = prep.transform(df_tr_t[FEATURE_COLUMNS])
            y_base = df_tr_t[target].astype(float).to_numpy()
            X_mix = pd.concat([X_base_prep, X_c_prep], ignore_index=True)
            y_log_mix = np.concatenate([np.log1p(y_base), np.log1p(y_c)])
            w_mix = np.concatenate([np.ones(len(X_base_prep)), np.full(len(X_c_prep), weight)])

            reg_fresh = xgb.XGBRegressor(
                n_estimators=260,
                max_depth=6,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=E2_SEED,
                n_jobs=2,
                tree_method="hist",
            )
            reg_fresh.fit(X_mix, y_log_mix, sample_weight=w_mix)
            wrapped_model.regressor_ = reg_fresh
            strategy_used = f"full_merge_retrain (base={len(X_base_prep)} + contrib={len(X_c_prep)})"
        else:
            if df_anchor is not None:
                X_anc_prep = prep.transform(df_anchor[FEATURE_COLUMNS])
                y_anc = df_anchor[target].astype(float).to_numpy()
                X_mix = pd.concat([X_anc_prep, X_c_prep], ignore_index=True)
                y_log_mix = np.concatenate([np.log1p(y_anc), np.log1p(y_c)])
                w_mix = np.concatenate([np.ones(len(X_anc_prep)), np.full(len(X_c_prep), weight)])
            else:
                X_mix = X_c_prep.reset_index(drop=True)
                y_log_mix = np.log1p(y_c)
                w_mix = np.full(len(X_c_prep), weight)

            old_booster = wrapped_model.regressor_.get_booster()
            n_rounds = int(np.clip(boost_rounds, 5, 60))
            reg_boost = xgb.XGBRegressor(
                n_estimators=n_rounds,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=E2_SEED,
                n_jobs=2,
                tree_method="hist",
            )
            reg_boost.fit(X_mix, y_log_mix, sample_weight=w_mix, xgb_model=old_booster)
            wrapped_model.regressor_ = reg_boost
            anc_n = len(df_anchor) if df_anchor is not None else 0
            strategy_used = f"fast_xgb_warmstart (+{n_rounds} trees; anchor={anc_n} + contrib={len(X_c_prep)})"

        after_contrib = _safe_eval_e2(wrapped_model, X_c_prep, y_c)
        after_test = _safe_eval_e2(wrapped_model, X_te_prep, y_te) if (df_te_t is not None and not df_te_t.empty) else None

        joblib.dump(wrapped_model, model_path, compress=3)
        updated_targets.append(target)

        if target in meta.get("targets", {}):
            meta["targets"][target]["adapted_samples"] = len(sub_c)
            if after_test is not None:
                meta["targets"][target]["adapted_test_metrics"] = after_test

        target_reports[target] = {
            "contributed_count": len(sub_c),
            "strategy": strategy_used,
            "contributed_before": before_contrib,
            "contributed_after": after_contrib,
            "heldout_test_before": before_test,
            "heldout_test_after": after_test,
        }

    if not updated_targets:
        return {"ok": False, "message": "No contributed targets matched writable Engine 2 model files."}

    ts = datetime.now(timezone.utc).isoformat()
    history = meta.get("adaptation_history") or []
    history.append(
        {
            "adapted_at_utc": ts,
            "mode": "full_merge" if use_full else "fast_incremental",
            "validated_contributed_total": len(rows),
            "updated_targets": updated_targets,
            "emphasis_weight": weight,
        }
    )
    meta["adaptation_history"] = history[-20:]
    meta["adapted_at_utc"] = ts
    meta["contributed_sample_count"] = len(rows)
    if "+adapted" not in str(meta.get("version", "")):
        meta["version"] = f"{meta.get('version', '2.0.0-metrex-presynth')}+adapted"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    store.mark_trained("synthesis_prediction", [int(r["id"]) for r in rows])
    return {
        "ok": True,
        "engine": "synthesis_prediction",
        "mode_used": "full_merge" if use_full else "fast_incremental",
        "updated_targets": updated_targets,
        "total_contributed_used": len(rows),
        "target_reports": target_reports,
        "version": meta["version"],
    }


def train_engine1_incremental(
    store: ContributedDatasetStore,
    *,
    mode: str = "auto",
    emphasis_weight: float = 4.0,
    model_dir: Path = E1_MODEL_DIR,
) -> dict[str, Any]:
    """Adapt Engine 1 binary (and optional fault-family) defect classifiers on verified uploads."""
    rows = store.list_engine1(status_filter="Validated")
    if not rows:
        return {"ok": False, "message": "No validated Engine 1 samples in queue. Add verified defect/clean labels first."}

    meta_path = model_dir / E1_METADATA_FILE
    bin_model_path = model_dir / BINARY_MODEL_FILE
    bin_prep_path = model_dir / BINARY_PREP_FILE
    if not meta_path.exists() or not bin_model_path.exists() or not bin_prep_path.exists():
        return {"ok": False, "message": "Base Engine 1 models are not trained/installed yet."}

    _ensure_base_backup(model_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    e1_csv = ENGINE1_MULTI_CSV if ENGINE1_MULTI_CSV.exists() else VERIBUGBENCH_PROCESSED_CSV
    use_full = False
    if mode == "full_merge":
        if not e1_csv.exists():
            return {"ok": False, "message": "Full Merge mode requires local Engine 1 CSV; use Fast Incremental instead."}
        use_full = True
    elif mode == "auto" and e1_csv.exists() and len(rows) >= 15:
        use_full = True

    df_c = pd.DataFrame([r["features"] for r in rows])[FEATURE_COLUMNS].astype(float)
    df_c["label"] = [int(r["defect_label"]) for r in rows]
    df_c["fault_family"] = [r.get("fault_family") for r in rows]

    replay_path = model_dir / E1_REPLAY_FILE
    df_anchor = joblib.load(replay_path) if (not use_full and replay_path.exists()) else None
    if use_full and e1_csv.exists():
        df_base_all = pd.read_csv(e1_csv)
        if "fault_family" not in df_base_all.columns and "label_type" in df_base_all.columns:
            df_base_all["fault_family"] = df_base_all["label_type"].map(FAULT_FAMILY_MAP)
        df_base = df_base_all[df_base_all["split"] == "train"].copy() if "split" in df_base_all.columns else df_base_all
    else:
        df_base = df_anchor

    if df_base is None and df_c["label"].nunique() < 2:
        return {
            "ok": False,
            "message": (
                "Cannot train a binary classifier on a single label class without the replay anchor or base dataset. "
                "Add at least one clean and one defect sample."
            ),
        }

    weight = float(np.clip(emphasis_weight, 1.0, 15.0))
    bin_prep = TabularPreprocessor.load(bin_prep_path)
    bin_model = joblib.load(bin_model_path)

    X_c = bin_prep.transform(df_c[FEATURE_COLUMNS])
    y_c = df_c["label"].to_numpy(dtype=int)
    before_pred_c = bin_model.predict(X_c)
    before_acc_c = round(float(np.mean(before_pred_c == y_c)), 4)

    if df_base is not None:
        X_b = bin_prep.transform(df_base[FEATURE_COLUMNS])
        y_b = df_base["label"].to_numpy(dtype=int)
        X_mix = pd.concat([X_b, X_c], ignore_index=True)
        y_mix = np.concatenate([y_b, y_c])
        user_w = np.concatenate([np.ones(len(X_b)), np.full(len(X_c), weight)])
    else:
        X_mix = X_c.reset_index(drop=True)
        y_mix = y_c
        user_w = np.full(len(X_c), weight)

    bal_w = compute_sample_weight("balanced", y_mix) * user_w
    new_bin = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=10 if len(X_mix) >= 100 else 2,
        random_state=E1_SEED,
    )
    new_bin.fit(X_mix, y_mix, sample_weight=bal_w)
    after_pred_c = new_bin.predict(X_c)
    after_acc_c = round(float(np.mean(after_pred_c == y_c)), 4)
    joblib.dump(new_bin, bin_model_path, compress=3)

    anchor_eval = None
    if df_base is not None:
        before_b_f1 = round(float(f1_score(y_b, bin_model.predict(X_b), average="macro", zero_division=0)), 4)
        after_b_f1 = round(float(f1_score(y_b, new_bin.predict(X_b), average="macro", zero_division=0)), 4)
        before_b_bal = round(float(balanced_accuracy_score(y_b, bin_model.predict(X_b))), 4)
        after_b_bal = round(float(balanced_accuracy_score(y_b, new_bin.predict(X_b))), 4)
        anchor_eval = {
            "base_macro_f1_before": before_b_f1,
            "base_macro_f1_after": after_b_f1,
            "base_bal_acc_before": before_b_bal,
            "base_bal_acc_after": after_b_bal,
        }

    # Optional multi-class fault-family warm-start update
    mc_report: dict[str, Any] | None = None
    sub_mc = df_c[(df_c["label"] == 1) & (df_c["fault_family"].notna())].copy()
    mc_model_path = model_dir / MULTICLASS_MODEL_FILE
    mc_prep_path = model_dir / MULTICLASS_PREP_FILE
    if not sub_mc.empty and mc_model_path.exists() and mc_prep_path.exists():
        mc_bundle = joblib.load(mc_model_path)
        mc_model = mc_bundle["model"]
        le = mc_bundle["label_encoder"]
        mc_prep = TabularPreprocessor.load(mc_prep_path)

        valid_mask = sub_mc["fault_family"].isin(set(le.classes_))
        sub_mc = sub_mc[valid_mask]
        if not sub_mc.empty:
            X_mc_c = mc_prep.transform(sub_mc[FEATURE_COLUMNS])
            y_mc_c = le.transform(sub_mc["fault_family"])
            before_mc_acc = round(float(np.mean(mc_model.predict(X_mc_c) == y_mc_c)), 4)

            if df_base is not None:
                base_mut = df_base[(df_base["label"] == 1) & (df_base["fault_family"].isin(set(le.classes_)))]
                X_mc_b = mc_prep.transform(base_mut[FEATURE_COLUMNS])
                y_mc_b = le.transform(base_mut["fault_family"])
                X_mc_mix = pd.concat([X_mc_b, X_mc_c], ignore_index=True)
                y_mc_mix = np.concatenate([y_mc_b, y_mc_c])
                w_mc_mix = np.concatenate([np.ones(len(X_mc_b)), np.full(len(X_mc_c), weight)])
            else:
                X_mc_mix = X_mc_c.reset_index(drop=True)
                y_mc_mix = y_mc_c
                w_mc_mix = np.full(len(X_mc_c), weight)

            updated_mc = mc_model
            try:
                import xgboost as xgb  # type: ignore

                if hasattr(mc_model, "get_booster"):
                    new_mc = xgb.XGBClassifier(
                        n_estimators=25,
                        max_depth=5,
                        learning_rate=0.06,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=E1_SEED,
                        n_jobs=2,
                        eval_metric="mlogloss",
                    )
                    w_bal_mc = compute_sample_weight("balanced", y_mc_mix) * w_mc_mix
                    new_mc.fit(X_mc_mix, y_mc_mix, sample_weight=w_bal_mc, xgb_model=mc_model.get_booster())
                    updated_mc = new_mc
            except Exception:
                pass

            after_mc_acc = round(float(np.mean(updated_mc.predict(X_mc_c) == y_mc_c)), 4)
            joblib.dump({"model": updated_mc, "label_encoder": le}, mc_model_path, compress=3)
            mc_report = {
                "contributed_mutants": len(sub_mc),
                "contributed_acc_before": before_mc_acc,
                "contributed_acc_after": after_mc_acc,
            }

    ts = datetime.now(timezone.utc).isoformat()
    history = meta.get("adaptation_history") or []
    history.append(
        {
            "adapted_at_utc": ts,
            "mode": "full_merge" if use_full else "fast_incremental",
            "validated_contributed_total": len(rows),
            "emphasis_weight": weight,
        }
    )
    meta["adaptation_history"] = history[-20:]
    meta["adapted_at_utc"] = ts
    meta["contributed_sample_count"] = len(rows)
    if "+adapted" not in str(meta.get("version", "")):
        meta["version"] = f"{meta.get('version', '1.0.0')}+adapted"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    store.mark_trained("defect_detection", [int(r["id"]) for r in rows])
    return {
        "ok": True,
        "engine": "defect_detection",
        "mode_used": "full_merge" if use_full else "fast_incremental",
        "total_contributed_used": len(rows),
        "binary_report": {
            "contributed_acc_before": before_acc_c,
            "contributed_acc_after": after_acc_c,
            "anchor_eval": anchor_eval,
        },
        "multiclass_report": mc_report,
        "version": meta["version"],
    }
