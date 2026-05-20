"""
Preprocessing and matrix assembly for training and inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.common.constants import (
    FINANCIAL_FEATURES,
    COUNT_FEATURES,
    TIME_FEATURES,
    RATIO_FEATURES,
    BUCKET_FEATURES,
    CREDIT_SCORE_FEATURES,
    TARGET_ENCODE_FEATURES,
    OHE_FEATURES,
    INTERACTION_FEATURES,
)


class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """OOF target encoder used outside ColumnTransformer."""

    def __init__(self, n_splits=5, smoothing=30, random_state=42, min_samples_leaf=5):
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state
        self.min_samples_leaf = min_samples_leaf
        self.encodings_ = {}
        self.global_mean_ = None

    def _smooth(self, group_mean, group_count):
        if group_count < self.min_samples_leaf:
            return self.global_mean_
        return (group_count * group_mean + self.smoothing * self.global_mean_) / (
            group_count + self.smoothing
        )

    def fit(self, X, y):
        X_df = pd.DataFrame(X).reset_index(drop=True)
        y_arr = np.asarray(y, dtype=float)
        self.global_mean_ = float(y_arr.mean())
        for col in X_df.columns:
            tmp = pd.DataFrame({"cat": X_df[col].astype(str), "y": y_arr})
            agg = tmp.groupby("cat")["y"].agg(["mean", "count"])
            self.encodings_[col] = {
                cat: self._smooth(row["mean"], row["count"]) for cat, row in agg.iterrows()
            }
        return self

    def fit_transform(self, X, y=None):
        X_df = pd.DataFrame(X).reset_index(drop=True)
        y_arr = np.asarray(y, dtype=float)
        self.global_mean_ = float(y_arr.mean())
        result = pd.DataFrame(
            np.full((len(X_df), X_df.shape[1]), self.global_mean_),
            columns=X_df.columns,
            index=X_df.index,
        )

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in kf.split(X_df):
            X_tr = X_df.iloc[train_idx]
            y_tr = y_arr[train_idx]
            X_vl = X_df.iloc[val_idx]
            for col in X_df.columns:
                tmp = pd.DataFrame({"cat": X_tr[col].astype(str), "y": y_tr})
                agg = tmp.groupby("cat")["y"].agg(["mean", "count"])
                mapping = {
                    cat: self._smooth(row["mean"], row["count"]) for cat, row in agg.iterrows()
                }
                result.iloc[val_idx, X_df.columns.get_loc(col)] = (
                    X_vl[col].astype(str).map(mapping).fillna(self.global_mean_).values
                )

        self.fit(X, y)
        return result.values.astype(float)

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col in X_df.columns:
            X_df[col] = (
                X_df[col]
                .astype(str)
                .map(self.encodings_.get(col, {}))
                .fillna(self.global_mean_)
            )
        return X_df.values.astype(float)


class FinancialCapper(BaseEstimator, TransformerMixin):
    """Quantile outlier capper with instance state."""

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


# Helper transforms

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


def build_xgb_preprocessor_no_te():
    return ColumnTransformer(
        [
            (
                "financial",
                Pipeline(
                    [
                        ("cap", FinancialCapper(quantile=0.999)),
                        ("imp", SimpleImputer(strategy="median")),
                    ]
                ),
                FINANCIAL_FEATURES,
            ),
            (
                "count",
                Pipeline(
                    [
                        (
                            "num",
                            FunctionTransformer(
                                to_numeric_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        ("imp", SimpleImputer(strategy="constant", fill_value=0)),
                    ]
                ),
                COUNT_FEATURES,
            ),
            (
                "time",
                Pipeline(
                    [
                        (
                            "num",
                            FunctionTransformer(
                                to_numeric_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        ("imp", SimpleImputer(strategy="constant", fill_value=999)),
                    ]
                ),
                TIME_FEATURES,
            ),
            (
                "ratio",
                Pipeline(
                    [
                        (
                            "num",
                            FunctionTransformer(
                                to_numeric_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        (
                            "clip",
                            FunctionTransformer(
                                clip_ratio_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        ("imp", SimpleImputer(strategy="median")),
                    ]
                ),
                RATIO_FEATURES,
            ),
            (
                "bucket",
                Pipeline(
                    [
                        (
                            "num",
                            FunctionTransformer(
                                to_numeric_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        ("imp", SimpleImputer(strategy="constant", fill_value=0)),
                    ]
                ),
                BUCKET_FEATURES,
            ),
            (
                "credit",
                Pipeline(
                    [
                        (
                            "num",
                            FunctionTransformer(
                                to_numeric_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        ("imp", SimpleImputer(strategy="median")),
                    ]
                ),
                CREDIT_SCORE_FEATURES,
            ),
            (
                "ohe",
                Pipeline(
                    [
                        (
                            "clean",
                            FunctionTransformer(
                                clean_term_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                OHE_FEATURES,
            ),
            (
                "interaction",
                Pipeline(
                    [
                        (
                            "num",
                            FunctionTransformer(
                                to_numeric_np, validate=False, feature_names_out="one-to-one"
                            ),
                        ),
                        (
                            "clip",
                            FunctionTransformer(
                                clip_interaction_np,
                                validate=False,
                                feature_names_out="one-to-one",
                            ),
                        ),
                        ("imp", SimpleImputer(strategy="median")),
                    ]
                ),
                INTERACTION_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_train_matrix(X: pd.DataFrame, y, kfte: KFoldTargetEncoder | None = None):
    te_cols = [c for c in TARGET_ENCODE_FEATURES if c in X.columns]
    kfte = kfte or KFoldTargetEncoder(n_splits=5, smoothing=30, random_state=42, min_samples_leaf=5)
    te_matrix = kfte.fit_transform(X[te_cols], y) if te_cols else None

    pp = build_xgb_preprocessor_no_te()
    ct_matrix = pp.fit_transform(X)

    parts = [ct_matrix]
    if te_matrix is not None:
        parts.append(te_matrix)

    return np.hstack(parts), pp, kfte


def build_infer_matrix(X: pd.DataFrame, pp, kfte: KFoldTargetEncoder):
    te_cols = [c for c in TARGET_ENCODE_FEATURES if c in X.columns]
    te_matrix = kfte.transform(X[te_cols]) if te_cols else None
    ct_matrix = pp.transform(X)

    parts = [ct_matrix]
    if te_matrix is not None:
        parts.append(te_matrix)

    return np.hstack(parts)


def get_feature_names(pp, te_cols):
    names = list(pp.get_feature_names_out())
    names += [f"target_enc__{c}" for c in te_cols]
    return names


def build_monotone_constraints(feature_names):
    rules = [
        ("delinq_2yrs", +1),
        ("num_accts_ever_120_pd", +1),
        ("num_tl_90g_dpd_24m", +1),
        ("num_tl_30dpd", +1),
        ("pub_rec_bankruptcies", +1),
        ("pub_rec", +1),
        ("tax_liens", +1),
        ("delinq_amnt", +1),
        ("delinq_recency_score", +1),
        ("derog_density", +1),
        ("inq_delinq_pressure", +1),
        ("subprime_distress", +1),
        ("maxed_high_dti", +1),
        ("high_lti_unverified", +1),
        ("util_dti_product", +1),
        ("dti", +1),
        ("revol_util", +1),
        ("acc_open_past_24mths", +1),
        ("num_tl_op_past_12m", +1),
        ("fico_mean", -1),
        ("pct_tl_nvr_dlq", -1),
        ("emp_len_num", -1),
        ("clean_prime_flag", -1),
        ("credit_maturity_score", -1),
        ("mo_sin_old_rev_tl_op", -1),
        ("mo_sin_old_il_acct", -1),
        ("mort_acc", -1),
        ("open_acc", 0),
        ("fico_risk_bucket", +1),
        ("revol_stress_tier", +1),
        ("loan_amnt", +1),
        ("bc_util", +1),
        ("percent_bc_gt_75", +1),
        ("delinq_velocity", +1),
        ("monthly_burden_ratio", +1),
        ("lti_missing", +1),
        ("dti_missing", +1),
        ("credit_age_months", -1),
        ("bc_open_to_buy", -1),
        ("total_acc", -1),
        ("purpose_risk", +1),
        ("home_risk", +1),
        ("initial_list_risk", +1),
    ]

    def get_constraint(name: str):
        clean = name.split("__")[-1] if "__" in name else name
        for substring, direction in rules:
            if substring in clean:
                return direction
        return 0

    constraints = tuple(get_constraint(n) for n in feature_names)
    return constraints
