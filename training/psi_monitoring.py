"""
PSI monitoring utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.training.evaluate import compute_psi
from src.training.preprocessing import build_infer_matrix


def psi_overall(train_scores, val_scores, test_scores):
    return {
        "train_val": compute_psi(train_scores, val_scores),
        "train_test": compute_psi(train_scores, test_scores),
    }


def psi_vintage(df, model, pp, kfte, X_full):
    df_diag = df[["issue_d", "target", "fico_mean", "purpose"]].copy()
    X_full_mat = build_infer_matrix(X_full, pp, kfte)
    df_diag["score"] = model.predict_proba(X_full_mat)[:, 1]
    df_diag["year"] = df["issue_d"].dt.year

    train_scores = df_diag.loc[df["issue_d"] <= "2014-12-31", "score"].values
    rows = []
    for yr in sorted(df_diag["year"].unique()):
        yr_scores = df_diag.loc[df_diag["year"] == yr, "score"].values
        if len(yr_scores) < 100:
            continue
        rows.append({"year": yr, "psi": compute_psi(train_scores, yr_scores)})

    return pd.DataFrame(rows)


def fico_band_auc(df, model, pp, kfte, X_full):
    df_diag = df[["issue_d", "target", "fico_mean"]].copy()
    X_full_mat = build_infer_matrix(X_full, pp, kfte)
    df_diag["score"] = model.predict_proba(X_full_mat)[:, 1]
    df_test = df_diag.loc[df["issue_d"] > "2015-12-31"].copy()

    bins = [0, 620, 650, 680, 720, 750, 900]
    labels = ["<620", "620-650", "650-680", "680-720", "720-750", "750+"]
    df_test["fico_band"] = pd.cut(df["fico_mean"].loc[df["issue_d"] > "2015-12-31"], bins=bins, labels=labels)

    rows = []
    for band, grp in df_test.groupby("fico_band", observed=True):
        if grp["target"].sum() < 20 or grp["target"].nunique() < 2:
            continue
        auc = roc_auc_score(grp["target"], grp["score"])
        rows.append(
            {
                "band": str(band),
                "auc": auc,
                "n": len(grp),
                "bad_rate": grp["target"].mean(),
            }
        )
    return pd.DataFrame(rows)
