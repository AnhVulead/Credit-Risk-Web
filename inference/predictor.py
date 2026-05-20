# src/inference/predictor.py
"""
CreditRiskModel — production inference wrapper.
"""

import numpy as np
import pandas as pd
from src.common.constants import FEATURE_MANIFEST, TARGET_ENCODE_FEATURES, LEAKED_FEATURES


class CreditRiskModel:
    """
    Encapsulates preprocessor + target encoder + XGBoost + calibrator.
    Call .predict_proba(X) for calibrated PD scores.
    """

    def __init__(self):
        self.preprocessor           = None
        self.target_encoder         = None
        self.model                  = None
        self.calibrator             = None
        self.threshold              = None
        self.feature_manifest       = list(FEATURE_MANIFEST)
        self.target_encode_features = list(TARGET_ENCODE_FEATURES)

    def fit(self, preprocessor, target_encoder, model, calibrator,
            threshold, feature_manifest=None, target_encode_features=None):
        self.preprocessor           = preprocessor
        self.target_encoder         = target_encoder
        self.model                  = model
        self.calibrator             = calibrator
        self.threshold              = float(threshold)
        if feature_manifest is not None:
            self.feature_manifest = list(feature_manifest)
        if target_encode_features is not None:
            self.target_encode_features = list(target_encode_features)
        return self

    # ── Validation ─────────────────────────────────────────────────────
    def _validate(self, X: pd.DataFrame):
        missing = set(self.feature_manifest) - set(X.columns)
        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")
        leaked = LEAKED_FEATURES & set(X.columns)
        if leaked:
            raise ValueError(f"Leakage features detected: {sorted(leaked)}")

    # ── Transform ──────────────────────────────────────────────────────
    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        X_ct = self.preprocessor.transform(X)
        te   = [c for c in self.target_encode_features if c in X.columns]
        X_te = self.target_encoder.transform(X[te]) if te else np.empty((len(X), 0))
        return np.hstack([X_ct, X_te])

    # ── Public API ─────────────────────────────────────────────────────
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated PD in [0, 1]."""
        self._validate(X)
        raw = self.model.predict_proba(self._transform(X))[:, 1]
        return self.calibrator.predict(raw)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary decision: 1=reject, 0=approve."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def explain(self, X: pd.DataFrame, explainer,
                feature_names: list, display_names: dict = None,
                top_n: int = 5) -> dict:
        """Return top SHAP drivers for a single applicant."""
        self._validate(X)
        X_proc = self._transform(X)

        exp = explainer(X_proc)
        sv  = exp.values[0, :, 1] if exp.values.ndim == 3 else exp.values[0, :]
        _ev = exp.base_values[0]
        ev  = float(_ev[1] if hasattr(_ev, "__len__") else _ev)

        if len(sv) != len(feature_names):
            raise ValueError(
                f"SHAP length {len(sv)} != feature_names length {len(feature_names)}"
            )

        pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
        dn    = display_names or {}
        label = lambda n: dn.get(n, n.replace("__", " - ").replace("_", " ").title())

        return {
            "increase_risk": [
                {"feature": f, "display": label(f), "shap_value": round(float(v), 4)}
                for f, v in pairs if v > 0
            ][:top_n],
            "decrease_risk": [
                {"feature": f, "display": label(f), "shap_value": round(float(v), 4)}
                for f, v in pairs if v < 0
            ][:top_n],
            "base_value": round(ev, 4),
            "shap_space": "probability",
        }

    def save(self, path: str):
        import joblib
        joblib.dump(self, path)
        print(f"Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "CreditRiskModel":
        import joblib
        return joblib.load(path)