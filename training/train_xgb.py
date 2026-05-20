"""
Train final XGBoost model and generate probabilities.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.training.evaluate import compute_ks
from src.training.preprocessing import (
    build_train_matrix,
    build_infer_matrix,
    get_feature_names,
    build_monotone_constraints,
)
from src.common.constants import TARGET_ENCODE_FEATURES


def train_xgb_model(X_train, y_train, X_val, y_val, best_params: dict, spw: float):
    X_train_xgb, pp, kfte = build_train_matrix(X_train, y_train)
    X_val_xgb = build_infer_matrix(X_val, pp, kfte)

    te_cols_used = [c for c in TARGET_ENCODE_FEATURES if c in X_train.columns]
    feat_names = get_feature_names(pp, te_cols_used)
    monotone = build_monotone_constraints(feat_names)

    optuna_keys = {
        "monotone_constraints",
        "eval_metric",
        "early_stopping_rounds",
        "scale_pos_weight",
        "tree_method",
        "n_estimators",
        "random_state",
        "n_jobs",
    }
    tuned = {k: v for k, v in best_params.items() if k not in optuna_keys}

    params = {
        **tuned,
        "n_estimators": 2000,
        "scale_pos_weight": spw,
        "monotone_constraints": monotone,
        "tree_method": "hist",
        "eval_metric": "auc",
        "early_stopping_rounds": 50,
        "random_state": 42,
        "n_jobs": -1,
    }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train_xgb, y_train, eval_set=[(X_val_xgb, y_val)], verbose=False)

    val_proba = model.predict_proba(X_val_xgb)[:, 1]
    val_auc = roc_auc_score(y_val, val_proba)
    val_ks = compute_ks(y_val, val_proba)

    return {
        "model": model,
        "preprocessor": pp,
        "target_encoder": kfte,
        "val_proba": val_proba,
        "val_auc": val_auc,
        "val_ks": val_ks,
        "feature_names": feat_names,
        "monotone_constraints": monotone,
        "X_train_xgb": X_train_xgb,
        "X_val_xgb": X_val_xgb,
    }


def predict_with_model(model, pp, kfte, X_test):
    X_test_xgb = build_infer_matrix(X_test, pp, kfte)
    proba = model.predict_proba(X_test_xgb)[:, 1]
    return proba, X_test_xgb
