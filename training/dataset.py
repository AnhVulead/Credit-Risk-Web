"""
Dataset loading and preparation helpers.
"""

from __future__ import annotations

import pandas as pd


def load_lendingclub_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["earliest_cr_line"] = pd.to_datetime(
        df["earliest_cr_line"], format="%b-%Y", errors="coerce"
    )
    return df


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    status_map = {
        "Fully Paid": 0,
        "Does not meet the credit policy. Status:Fully Paid": 0,
        "Charged Off": 1,
        "Default": 1,
        "Does not meet the credit policy. Status:Charged Off": 1,
    }
    df = df.sort_values("issue_d")
    df["target"] = df["loan_status"].map(status_map)
    df = df.dropna(subset=["target"]).copy()
    df["target"] = df["target"].astype(int)
    df["year"] = df["issue_d"].dt.year
    return df


def drop_all_nan_columns(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    all_nan_cols = X_train.columns[X_train.isna().all()].tolist()
    if all_nan_cols:
        X_train = X_train.drop(columns=all_nan_cols)
        X_val = X_val.drop(columns=all_nan_cols, errors="ignore")
        X_test = X_test.drop(columns=all_nan_cols, errors="ignore")
    return X_train, X_val, X_test, all_nan_cols


def compute_spw(train: pd.DataFrame) -> float:
    neg = (train["target"] == 0).sum()
    pos = (train["target"] == 1).sum()
    return float(neg / max(pos, 1))
