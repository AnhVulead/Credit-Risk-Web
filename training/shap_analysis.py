"""
SHAP explainability utilities.
"""

from __future__ import annotations

import json
import numpy as np
import joblib


def compute_shap_values(model, X_train_xgb, X_test_xgb, feature_names):
    import shap

    rng = np.random.default_rng(0)
    bg_idx = rng.choice(len(X_train_xgb), size=min(200, len(X_train_xgb)), replace=False)
    bg_sample = X_train_xgb[bg_idx]

    explainer = shap.TreeExplainer(
        model,
        data=bg_sample,
        model_output="probability",
    )

    rng2 = np.random.default_rng(42)
    idx_sample = rng2.choice(len(X_test_xgb), size=min(2000, len(X_test_xgb)), replace=False)
    X_shap_sample = X_test_xgb[idx_sample]

    explanation = explainer(X_shap_sample)
    if explanation.values.ndim == 3:
        shap_values = explanation.values[:, :, 1]
    else:
        shap_values = explanation.values

    if shap_values.shape[1] != len(feature_names):
        raise ValueError("SHAP feature name count does not match matrix width.")

    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_rank = list(zip(feature_names, mean_abs))
    shap_rank.sort(key=lambda x: x[1], reverse=True)

    return explainer, shap_values, shap_rank, idx_sample, X_shap_sample


def save_shap_artifacts(explainer, feature_names, display_names, out_dir: str):
    joblib.dump(explainer, f"{out_dir}/shap_explainer.pkl")
    with open(f"{out_dir}/shap_feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    with open(f"{out_dir}/shap_display_names.json", "w", encoding="utf-8") as f:
        json.dump(display_names, f, indent=2)
