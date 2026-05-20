"""
Adversarial validation to detect drift between train and test.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.training.preprocessing import get_feature_names
from src.common.constants import TARGET_ENCODE_FEATURES


def run_adversarial_validation(X_train_xgb, X_test_xgb, pp, X_train, random_state: int = 42):
    n_adv = min(len(X_train_xgb), len(X_test_xgb), 50000)
    rng = np.random.default_rng(random_state)
    train_idx = rng.choice(len(X_train_xgb), size=n_adv, replace=False)
    test_idx = rng.choice(len(X_test_xgb), size=n_adv, replace=False)

    X_adv = np.vstack([X_train_xgb[train_idx], X_test_xgb[test_idx]])
    y_adv = np.array([0] * n_adv + [1] * n_adv)

    shuf = rng.permutation(len(X_adv))
    X_adv, y_adv = X_adv[shuf], y_adv[shuf]

    split = int(0.8 * len(X_adv))
    adv_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        eval_metric="auc",
        early_stopping_rounds=20,
    )
    adv_model.fit(
        X_adv[:split],
        y_adv[:split],
        eval_set=[(X_adv[split:], y_adv[split:])],
        verbose=False,
    )

    adv_proba = adv_model.predict_proba(X_adv[split:])[:, 1]
    adv_auc = roc_auc_score(y_adv[split:], adv_proba)

    te_cols = [c for c in TARGET_ENCODE_FEATURES if c in X_train.columns]
    feat_names = get_feature_names(pp, te_cols)
    fi = (
        np.array(adv_model.feature_importances_)
        if hasattr(adv_model, "feature_importances_")
        else np.zeros(len(feat_names))
    )

    feature_importance = sorted(
        zip(feat_names[: len(fi)], fi), key=lambda x: x[1], reverse=True
    )

    return {
        "auc": float(adv_auc),
        "top_features": feature_importance[:15],
    }
