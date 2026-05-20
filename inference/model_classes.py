"""
src/model_classes.py
====================
Custom classes + helper functions required by joblib to load pkl files.

Shared between notebook AND backend — single source of truth.
Both import from here via sys.path pointing to src/.

Classes:
  - KFoldTargetEncoder  : OOF-safe target encoder
  - FinancialCapper     : p99.9 outlier capper, clone-safe
  - CreditRiskModel     : production inference wrapper

Helper functions (used inside ColumnTransformer pipelines):
  - to_numeric_np, clip_ratio_np, clip_interaction_np, clean_term_np
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


# ── Helper transforms (dùng trong ColumnTransformer) ─────────────────────────

def to_numeric_np(X):
    return pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").values

def clip_ratio_np(X):
    return np.clip(pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").values, -10, 100)

def clip_interaction_np(X):
    return np.clip(pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").values, -5, 5)

def clean_term_np(X):
    df_ = pd.DataFrame(X).copy()
    for col in df_.columns:
        if df_[col].astype(str).str.contains(r"month", na=False).any():
            df_[col] = df_[col].astype(str).str.extract(r"(\d+)")[0]
        df_[col] = df_[col].where(pd.notna(df_[col]), "missing").astype(str)
    return df_.values


# ── KFoldTargetEncoder ────────────────────────────────────────────────────────

class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """
    OOF Target Encoder — used OUTSIDE ColumnTransformer for training data.
    For val/test, call transform() directly (no cloning issue).
    """
    def __init__(self, n_splits=5, smoothing=30, random_state=42, min_samples_leaf=5):
        self.n_splits         = n_splits
        self.smoothing        = smoothing
        self.random_state     = random_state
        self.min_samples_leaf = min_samples_leaf
        self.encodings_       = {}
        self.global_mean_     = None

    def _smooth(self, group_mean, group_count):
        if group_count < self.min_samples_leaf:
            return self.global_mean_
        return (group_count * group_mean + self.smoothing * self.global_mean_) / (
            group_count + self.smoothing)

    def fit(self, X, y):
        X_df  = pd.DataFrame(X).reset_index(drop=True)
        y_arr = np.asarray(y, dtype=float)
        self.global_mean_ = float(y_arr.mean())
        for col in X_df.columns:
            tmp = pd.DataFrame({"cat": X_df[col].astype(str), "y": y_arr})
            agg = tmp.groupby("cat")["y"].agg(["mean", "count"])
            self.encodings_[col] = {
                cat: self._smooth(row["mean"], row["count"])
                for cat, row in agg.iterrows()
            }
        return self

    def fit_transform(self, X, y=None):
        X_df  = pd.DataFrame(X).reset_index(drop=True)
        y_arr = np.asarray(y, dtype=float)
        self.global_mean_ = float(y_arr.mean())

        result = pd.DataFrame(
            np.full((len(X_df), X_df.shape[1]), self.global_mean_),
            columns=X_df.columns, index=X_df.index,
        )

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in kf.split(X_df):
            X_tr = X_df.iloc[train_idx]; y_tr = y_arr[train_idx]
            X_vl = X_df.iloc[val_idx]
            for col in X_df.columns:
                tmp = pd.DataFrame({"cat": X_tr[col].astype(str), "y": y_tr})
                agg = tmp.groupby("cat")["y"].agg(["mean", "count"])
                mapping = {cat: self._smooth(row["mean"], row["count"])
                           for cat, row in agg.iterrows()}
                result.iloc[val_idx, X_df.columns.get_loc(col)] = (
                    X_vl[col].astype(str).map(mapping).fillna(self.global_mean_).values)

        self.fit(X, y)
        return result.values.astype(float)

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col in X_df.columns:
            X_df[col] = (X_df[col].astype(str)
                         .map(self.encodings_.get(col, {}))
                         .fillna(self.global_mean_))
        return X_df.values.astype(float)


# ── FinancialCapper ───────────────────────────────────────────────────────────

class FinancialCapper(BaseEstimator, TransformerMixin):
    """p99.9 outlier capper. Caps stored as instance state — clone-safe."""
    def __init__(self, quantile=0.999):
        self.quantile = quantile

    def fit(self, X, y=None):
        arr = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce")
        self.caps_ = {c: float(arr[c].quantile(self.quantile)) for c in arr.columns}
        self.feature_names_in_ = list(arr.columns)
        return self

    def transform(self, X):
        arr = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").copy()
        for c in arr.columns:
            if c in self.caps_:
                arr[c] = arr[c].clip(upper=self.caps_[c])
        return arr.values

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.feature_names_in_, dtype=object)


# ── CreditRiskModel ───────────────────────────────────────────────────────────

class CreditRiskModel:
    """
    Production-ready credit risk scoring wrapper (XGBoost-only).
    """

    LEAKED_FEATURES = frozenset([
        'int_rate', 'sub_grade', 'installment',
        'monthly_payment_burden', 'total_debt_to_income', 'payment_to_limit_ratio',
    ])

    def __init__(self):
        self.preprocessor           = None
        self.target_encoder         = None
        self.model                  = None
        self.calibrator             = None
        self.feature_manifest       = None
        self.target_encode_features = None
        self.threshold              = None

    def fit(self, preprocessor, target_encoder, model, calibrator, threshold,
            feature_manifest, target_encode_features):
        self.preprocessor           = preprocessor
        self.target_encoder         = target_encoder
        self.model                  = model
        self.calibrator             = calibrator
        self.threshold              = float(threshold)
        self.feature_manifest       = list(feature_manifest)
        self.target_encode_features = list(target_encode_features)
        return self

    def _validate_features(self, X: pd.DataFrame):
        missing = set(self.feature_manifest) - set(X.columns)
        if missing:
            raise ValueError(f'Missing features at inference: {sorted(missing)}')
        leaked = self.LEAKED_FEATURES & set(X.columns)
        if leaked:
            raise ValueError(f'Leakage features present: {sorted(leaked)}')

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        X_other = self.preprocessor.transform(X)
        te_cols = [c for c in self.target_encode_features if c in X.columns]
        if te_cols:
            te = self.target_encoder.transform(X[te_cols])
        else:
            te = np.empty((len(X), 0))
        return np.hstack([X_other, te])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._validate_features(X)
        X_proc = self._transform(X)
        raw    = self.model.predict_proba(X_proc)[:, 1]
        return self.calibrator.predict(raw)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def explain(self, X: pd.DataFrame, explainer, feature_names: list,
                display_names: dict = None, top_n: int = 5) -> dict:
        self._validate_features(X)
        X_proc = self._transform(X)

        explanation = explainer(X_proc)

        # Handle both 2D (n_rows, n_features) and 3D (n_rows, n_features, 2)
        # SHAP with model_output="probability" returns 2D; log-odds returns 3D
        if explanation.values.ndim == 3:
            sv  = explanation.values[0, :, 1]   # positive class
            _ev = explanation.base_values[0]
            ev  = float(_ev[1]) if hasattr(_ev, '__len__') else float(_ev)
        else:
            sv  = explanation.values[0, :]      # already 2D probability space
            _ev = explanation.base_values[0]
            ev  = float(_ev) if not hasattr(_ev, '__len__') else float(_ev[0])

        if len(sv) != len(feature_names):
            raise ValueError(
                f"SHAP value length {len(sv)} != feature_names length {len(feature_names)}. "
                f"Check that feature_manifest and shap_feature_names are in sync."
            )

        pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
        dn    = display_names or {}

        def _label(name: str) -> str:
            return dn.get(name, name.replace("__", " - ").replace("_", " ").title())

        return {
            "increase_risk": [
                {"feature": f, "display": _label(f), "shap_value": round(float(v), 4)}
                for f, v in pairs if v > 0
            ][:top_n],
            "decrease_risk": [
                {"feature": f, "display": _label(f), "shap_value": round(float(v), 4)}
                for f, v in pairs if v < 0
            ][:top_n],
            "base_value": round(float(ev), 4),
            "shap_space": "probability",
        }

    def save(self, path: str):
        import joblib
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> 'CreditRiskModel':
        import joblib
        return joblib.load(path)
