"""
Baseline model comparison utilities.
"""

from __future__ import annotations

import os
import time
import json
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import xgboost as xgb

from src.training.evaluate import full_risk_report
from src.training.preprocessing import (
    build_train_matrix,
    build_infer_matrix,
    get_feature_names,
    build_monotone_constraints,
)
from src.common.constants import TARGET_ENCODE_FEATURES
from src.training.calibration import fit_isotonic_calibrator, apply_calibration
from src.training.evaluate import compute_ece
from src.training.thresholding import find_optimal_threshold
from src.training.evaluate import compute_psi

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


def build_shared_matrices(X_train, y_train, X_val, X_test):
    X_train_mat, pp, kfte = build_train_matrix(X_train, y_train)
    X_val_mat = build_infer_matrix(X_val, pp, kfte)
    X_test_mat = build_infer_matrix(X_test, pp, kfte)

    te_cols_used = [c for c in TARGET_ENCODE_FEATURES if c in X_train.columns]
    feat_names = get_feature_names(pp, te_cols_used)

    return {
        "X_train_mat": X_train_mat,
        "X_val_mat": X_val_mat,
        "X_test_mat": X_test_mat,
        "preprocessor": pp,
        "target_encoder": kfte,
        "feature_names": feat_names,
    }


def train_logistic_regression(X_train_mat, X_val_mat, X_test_mat, y_train):
    scaler = StandardScaler()
    X_train_lr = scaler.fit_transform(X_train_mat)
    X_val_lr = scaler.transform(X_val_mat)
    X_test_lr = scaler.transform(X_test_mat)

    t0 = time.time()
    lr_model = LogisticRegression(
        C=0.1,
        class_weight="balanced",
        solver="saga",
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    )
    lr_model.fit(X_train_lr, y_train)

    return {
        "model": lr_model,
        "scaler": scaler,
        "train_time": time.time() - t0,
        "proba_val": lr_model.predict_proba(X_val_lr)[:, 1],
        "proba_test": lr_model.predict_proba(X_test_lr)[:, 1],
    }


def train_random_forest(X_train_mat, X_val_mat, X_test_mat, y_train):
    t0 = time.time()
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
        oob_score=True,
    )
    rf_model.fit(X_train_mat, y_train)

    return {
        "model": rf_model,
        "train_time": time.time() - t0,
        "oob_score": getattr(rf_model, "oob_score_", None),
        "proba_val": rf_model.predict_proba(X_val_mat)[:, 1],
        "proba_test": rf_model.predict_proba(X_test_mat)[:, 1],
    }


def train_xgb_baseline(X_train_mat, y_train, X_val_mat, y_val, X_test_mat, spw: float, monotone):
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        min_child_weight=30,
        gamma=1.0,
        subsample=0.80,
        colsample_bytree=0.70,
        colsample_bylevel=0.70,
        reg_alpha=0.5,
        reg_lambda=2.0,
        learning_rate=0.05,
        scale_pos_weight=spw,
        monotone_constraints=monotone,
        tree_method="hist",
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_mat, y_train, eval_set=[(X_val_mat, y_val)], verbose=False)

    return {
        "model": xgb_model,
        "train_time": time.time() - t0,
        "proba_val": xgb_model.predict_proba(X_val_mat)[:, 1],
        "proba_test": xgb_model.predict_proba(X_test_mat)[:, 1],
    }


def train_lgb_baseline(X_train_mat, y_train, X_val_mat, y_val, X_test_mat, spw: float, monotone):
    if not HAS_LGBM:
        raise ImportError("lightgbm is not installed")

    t0 = time.time()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=500,
        num_leaves=63,
        min_child_samples=100,
        learning_rate=0.05,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=0.5,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        monotone_constraints=list(monotone),
        device_type="cpu",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train_mat,
        y_train,
        eval_set=[(X_val_mat, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=False),
            lgb.log_evaluation(period=50),
        ],
    )

    return {
        "model": lgb_model,
        "train_time": time.time() - t0,
        "proba_val": lgb_model.predict_proba(X_val_mat)[:, 1],
        "proba_test": lgb_model.predict_proba(X_test_mat)[:, 1],
    }


def build_reports(y_val, y_test, model_outputs: dict):
    val_rows = []
    test_rows = []
    for name, out in model_outputs.items():
        val_rows.append(full_risk_report(name, y_val, out["proba_val"]))
        test_rows.append(full_risk_report(name, y_test, out["proba_test"]))

    val_df = pd.DataFrame(val_rows).set_index("model")
    test_df = pd.DataFrame(test_rows).set_index("model")
    return val_df, test_df


def calibrate_models(y_val, y_test, model_outputs: dict):
    results = {}
    for name, out in model_outputs.items():
        iso = fit_isotonic_calibrator(out["proba_val"], y_val)
        pd_cal = apply_calibration(iso, out["proba_test"])
        results[name] = {
            "iso": iso,
            "pd_cal": pd_cal,
            "brier_raw": float(((out["proba_test"] - np.asarray(y_test)) ** 2).mean()),
            "brier_cal": float(((pd_cal - np.asarray(y_test)) ** 2).mean()),
            "ece_raw": compute_ece(y_test, out["proba_test"]),
            "ece_cal": compute_ece(y_test, pd_cal),
        }
    return results


def business_metrics(y_val, y_test, model_outputs: dict, precision_floor: float = 0.30):
    rows = []
    for name, out in model_outputs.items():
        thr, _ = find_optimal_threshold(y_val, out["proba_val"], precision_floor)
        y_pred = (out["proba_test"] >= thr).astype(int)
        rec = (y_pred & (np.asarray(y_test) == 1)).sum() / max((np.asarray(y_test) == 1).sum(), 1)
        prec = (y_pred & (np.asarray(y_test) == 1)).sum() / max(y_pred.sum(), 1)
        appr = (y_pred == 0).mean()
        approved_mask = y_pred == 0
        bad_in_appr = np.asarray(y_test)[approved_mask].mean() if approved_mask.any() else np.nan
        rows.append(
            {
                "model": name,
                "threshold": round(thr, 4),
                "recall": round(rec, 4),
                "precision": round(prec, 4),
                "approval_rate": round(appr, 4),
                "bad_rate_approved": round(bad_in_appr, 4),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def psi_table(train_probas: dict, test_probas: dict):
    rows = []
    for name, train_p in train_probas.items():
        test_p = test_probas[name]
        rows.append({"model": name, "psi": compute_psi(train_p, test_p)})
    return pd.DataFrame(rows).set_index("model")


def delta_vs_reference(df: pd.DataFrame, reference_key: str, invert_cols=None):
    invert_cols = invert_cols or []
    ref = df.loc[reference_key]
    delta = df.sub(ref)
    for col in invert_cols:
        delta[col] = -delta[col]
    return delta


def save_baseline_artifacts(
    base_dir: str,
    model_outputs: dict,
    preprocessor,
    target_encoder,
    scaler,
    calibrators: dict,
    metrics: dict,
):
    models_dir = os.path.join(base_dir, "models")
    preproc_dir = os.path.join(base_dir, "preprocessors")
    metrics_dir = os.path.join(base_dir, "metrics")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preproc_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    import joblib

    saved = []

    for name, out in model_outputs.items():
        fname = f"{name.lower()}_model.pkl"
        joblib.dump(out["model"], os.path.join(models_dir, fname))
        saved.append(os.path.join("models", fname))

    joblib.dump(preprocessor, os.path.join(preproc_dir, "preprocessor.pkl"))
    saved.append(os.path.join("preprocessors", "preprocessor.pkl"))

    joblib.dump(target_encoder, os.path.join(preproc_dir, "kfold_target_encoder.pkl"))
    saved.append(os.path.join("preprocessors", "kfold_target_encoder.pkl"))

    if scaler is not None:
        joblib.dump(scaler, os.path.join(preproc_dir, "lr_scaler.pkl"))
        saved.append(os.path.join("preprocessors", "lr_scaler.pkl"))

    for name, cal in calibrators.items():
        fname = f"iso_{name.lower()}.pkl"
        joblib.dump(cal["iso"], os.path.join(models_dir, fname))
        saved.append(os.path.join("models", fname))

    with open(os.path.join(metrics_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    saved.append(os.path.join("metrics", "metrics.json"))

    return sorted(saved)
