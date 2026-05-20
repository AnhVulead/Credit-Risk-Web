# src/inference/model_loader.py
"""
Loads all artefacts once and caches them.
Backend calls get_assets() on every request.
"""

import json
import joblib
from pathlib import Path
from src.config.setting import MODELS_DIR, PREPROC_DIR, METRICS_DIR 
from src.inference.predictor import CreditRiskModel

try:
    import shap as _shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False


_CACHE: dict = {}


def get_assets() -> tuple:
    """
    Returns: (model, explainer, feat_names, threshold)
    Loads once, cached for subsequent calls.
    """
    if _CACHE:
        return (
            _CACHE["model"],
            _CACHE.get("explainer"),
            _CACHE["feat_names"],
            _CACHE["threshold"],
        )

    print("Loading artefacts...")

    model: CreditRiskModel = joblib.load(Path(MODELS_DIR) / "credit_risk_model.pkl")

    feat_names = json.loads(
        (Path(PREPROC_DIR) / "shap_feature_names.json").read_text(encoding="utf-8")
    )
    thr_data = json.loads(
        (Path(MODELS_DIR) / "threshold.json").read_text(encoding="utf-8")
    )
    threshold = float(thr_data["threshold"])

    explainer = None
    if SHAP_OK:
        explainer = joblib.load(Path(MODELS_DIR) / "shap_explainer.pkl")
        print("  SHAP explainer loaded ✓")

    _CACHE["model"]     = model
    _CACHE["explainer"] = explainer
    _CACHE["feat_names"]= feat_names
    _CACHE["threshold"] = threshold

    print(f"  Threshold: {threshold:.4f}")
    print("Artefacts ready ✓")

    return model, explainer, feat_names, threshold