"""Train XGBoost pipeline and export artefacts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np

# Ensure src/ is on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.common.constants import FEATURE_MANIFEST, TARGET_ENCODE_FEATURES, RISK_BANDS
from src.data.feature_enginnering import apply_feature_engineering
from src.inference.predictor import CreditRiskModel
from src.training.dataset import (
    load_lendingclub_data,
    build_target,
    drop_all_nan_columns,
    compute_spw,
)
from src.training.feature_selection import build_drop_cols, get_feature_groups
from src.training.validation import time_based_split
from src.training.optuna_search import build_cv_windows, risk_objective_cv
from src.training.train_xgb import train_xgb_model, predict_with_model
from src.training.thresholding import find_optimal_threshold
from src.training.calibration import fit_isotonic_calibrator, apply_calibration


def parse_args():
    parser = argparse.ArgumentParser(description="Train credit risk model pipeline")
    parser.add_argument("--data", required=True, help="Path to raw LendingClub CSV")
    parser.add_argument("--out-dir", default="artefacts", help="Output artefacts directory")
    parser.add_argument("--use-optuna", action="store_true", help="Run Optuna search")
    return parser.parse_args()


def default_params(spw, monotone):
    return {
        "n_estimators": 2000,
        "max_depth": 8,
        "min_child_weight": 20,
        "gamma": 0.5,
        "subsample": 0.80,
        "colsample_bytree": 0.70,
        "colsample_bylevel": 0.70,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "learning_rate": 0.04,
        "scale_pos_weight": spw,
        "monotone_constraints": monotone,
        "tree_method": "hist",
        "eval_metric": ["auc", "aucpr"],
        "early_stopping_rounds": 40,
        "random_state": 42,
        "n_jobs": -1,
    }


def run():
    args = parse_args()
    base_dir = args.out_dir
    models_dir = os.path.join(base_dir, "models")
    preproc_dir = os.path.join(base_dir, "preprocessors")
    metrics_dir = os.path.join(base_dir, "metrics")
    plots_dir = os.path.join(base_dir, "plots")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preproc_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    df = load_lendingclub_data(args.data)
    df = apply_feature_engineering(df)
    df = build_target(df)

    train, val, test = time_based_split(df)
    drop_cols = build_drop_cols()

    X_train = train.drop(columns=drop_cols, errors="ignore")
    y_train = train["target"]
    X_val = val.drop(columns=drop_cols, errors="ignore")
    y_val = val["target"]
    X_test = test.drop(columns=drop_cols, errors="ignore")
    y_test = test["target"]

    X_train, X_val, X_test, _ = drop_all_nan_columns(X_train, X_val, X_test)

    groups = get_feature_groups(X_train)
    financial_features = groups["financial"]
    count_features = groups["count"]
    time_features = groups["time"]
    ratio_features = groups["ratio"]
    bucket_features = groups["bucket"]
    credit_score_features = groups["credit_score"]
    target_encode_features = groups["target_encode"]
    ohe_features = groups["ohe"]
    interaction_features = groups["interaction"]

    spw = compute_spw(train)

    best_params = None
    if args.use_optuna:
        try:
            import optuna

            cv_windows = build_cv_windows(df, drop_cols)
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
            )
            study.optimize(
                lambda trial: risk_objective_cv(trial, cv_windows, None, has_optuna=True),
                n_trials=60,
                show_progress_bar=True,
            )
            best_params = study.best_params
        except Exception as exc:
            print(f"Optuna unavailable, using default params: {exc}")

    if best_params is None:
        best_params = default_params(spw, ())

    train_out = train_xgb_model(X_train, y_train, X_val, y_val, best_params, spw)
    xgb_model = train_out["model"]
    pp = train_out["preprocessor"]
    kfte = train_out["target_encoder"]
    X_test_proba, X_test_xgb = predict_with_model(xgb_model, pp, kfte, X_test)

    thr, rec_at_thr = find_optimal_threshold(y_val, train_out["val_proba"], 0.30)
    iso_cal = fit_isotonic_calibrator(train_out["val_proba"], y_val)
    pd_tree = apply_calibration(iso_cal, X_test_proba)

    # Save artefacts
    joblib.dump(pp, os.path.join(preproc_dir, "pp_xgb.pkl"))
    joblib.dump(kfte, os.path.join(preproc_dir, "kfold_target_encoder.pkl"))
    joblib.dump(xgb_model, os.path.join(models_dir, "xgb_model.pkl"))
    joblib.dump(iso_cal, os.path.join(models_dir, "isotonic_calibrator.pkl"))

    te_cols_used = [c for c in target_encode_features if c in X_train.columns]
    feature_manifest = (
        financial_features
        + count_features
        + time_features
        + ratio_features
        + bucket_features
        + credit_score_features
        + ohe_features
        + interaction_features
        + te_cols_used
    )
    json.dump(feature_manifest, open(os.path.join(preproc_dir, "feature_manifest.json"), "w"), indent=2)
    json.dump(te_cols_used, open(os.path.join(preproc_dir, "target_encode_features.json"), "w"), indent=2)

    json.dump(
        {
            "threshold": float(thr),
            "precision_floor": 0.30,
            "tuned_on": "val_set",
            "recall_at_floor": float(rec_at_thr),
        },
        open(os.path.join(models_dir, "threshold.json"), "w"),
        indent=2,
    )

    np.save(os.path.join(metrics_dir, "pd_tree_raw_test.npy"), X_test_proba)
    np.save(os.path.join(metrics_dir, "pd_tree_cal_test.npy"), pd_tree)
    np.save(os.path.join(metrics_dir, "y_test.npy"), np.asarray(y_test))

    json.dump(RISK_BANDS, open(os.path.join(models_dir, "risk_bands.json"), "w"), indent=2)

    credit_model = CreditRiskModel().fit(
        preprocessor=pp,
        target_encoder=kfte,
        model=xgb_model,
        calibrator=iso_cal,
        threshold=thr,
        feature_manifest=list(FEATURE_MANIFEST),
        target_encode_features=list(TARGET_ENCODE_FEATURES),
    )
    credit_model.save(os.path.join(models_dir, "credit_risk_model.pkl"))

    print("Artefacts saved to", base_dir)


if __name__ == "__main__":
    run()
