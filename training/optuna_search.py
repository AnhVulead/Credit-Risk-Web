"""
Optuna walk-forward search.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.training.evaluate import compute_ks
from src.training.preprocessing import (
    KFoldTargetEncoder,
    build_xgb_preprocessor_no_te,
)
from src.common.constants import TARGET_ENCODE_FEATURES
from src.training.validation import create_validation_windows


def make_window_data(df_full, train_end, val_end, drop_cols):
    tr = df_full[df_full["issue_d"] <= train_end].copy()
    vl = df_full[(df_full["issue_d"] > train_end) & (df_full["issue_d"] <= val_end)].copy()

    Xtr = tr.drop(columns=drop_cols, errors="ignore")
    ytr = tr["target"]
    Xvl = vl.drop(columns=drop_cols, errors="ignore")
    yvl = vl["target"]

    local_kfte = KFoldTargetEncoder(n_splits=5, smoothing=30, min_samples_leaf=5, random_state=42)
    te_cols = [c for c in TARGET_ENCODE_FEATURES if c in Xtr.columns]
    te_train = local_kfte.fit_transform(Xtr[te_cols], ytr) if te_cols else np.empty((len(Xtr), 0))

    local_pp = build_xgb_preprocessor_no_te()
    Xtr_other = local_pp.fit_transform(Xtr)
    Xtr_p = np.hstack([Xtr_other, te_train])

    Xvl_other = local_pp.transform(Xvl)
    Xvl_te = local_kfte.transform(Xvl[te_cols]) if te_cols else np.empty((len(Xvl), 0))
    Xvl_p = np.hstack([Xvl_other, Xvl_te])

    n_features = Xtr_p.shape[1]
    spw_window = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    return Xtr_p, ytr, Xvl_p, yvl, n_features, spw_window


def build_cv_windows(df_full, drop_cols):
    windows = []
    for train_end, val_end in create_validation_windows():
        Xtr_p, ytr, Xvl_p, yvl, n_feat, spw_w = make_window_data(
            df_full, train_end, val_end, drop_cols
        )
        windows.append((Xtr_p, ytr, Xvl_p, yvl, n_feat, spw_w))
    return windows


def risk_objective_cv(trial, cv_windows, monotone_constraints=None, has_optuna=True):
    mc = monotone_constraints if monotone_constraints is not None else ()
    base_params = {
        "n_estimators": 2000,
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 100),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "tree_method": "hist",
        "eval_metric": "auc",
        "early_stopping_rounds": 40,
        "random_state": 42,
        "n_jobs": -1,
    }

    window_scores = []
    for Xtr_p, ytr, Xvl_p, yvl, n_feat, spw_w in cv_windows:
        mc_window = mc[:n_feat] if len(mc) > n_feat else mc
        params = {
            **base_params,
            "scale_pos_weight": spw_w,
            "monotone_constraints": mc_window,
        }

        min_es = 10_000
        cut = max(len(Xtr_p) - min_es, int(len(Xtr_p) * 0.85))
        X_fit, y_fit = Xtr_p[:cut], ytr.iloc[:cut]
        X_es, y_es = Xtr_p[cut:], ytr.iloc[cut:]

        callbacks = []
        if has_optuna:
            try:
                import optuna

                callbacks.append(optuna.integration.XGBoostPruningCallback(trial, "validation_0-auc"))
            except Exception:
                callbacks = []

        model = xgb.XGBClassifier(**params, callbacks=callbacks)
        model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        proba = model.predict_proba(Xvl_p)[:, 1]
        auc = roc_auc_score(yvl, proba)
        ks = compute_ks(yvl, proba)
        window_scores.append(0.6 * auc + 0.4 * ks)

    return float(np.mean(window_scores))
