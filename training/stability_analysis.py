"""
Vintage stability analysis.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.training.evaluate import compute_ks
from src.training.preprocessing import build_infer_matrix


def compute_vintage_metrics(df, model, pp, kfte, X_full, score_cols=None):
    score_cols = score_cols or ["issue_d", "target"]
    df_score = df[score_cols].copy().reset_index(drop=True)

    X_full_mat = build_infer_matrix(X_full, pp, kfte)
    proba = model.predict_proba(X_full_mat)[:, 1]

    df_score["score"] = proba
    df_score["year"] = df["issue_d"].dt.year.values

    rows = []
    for yr, grp in df_score.groupby("year"):
        if grp["target"].sum() < 30:
            continue
        auc = roc_auc_score(grp["target"], grp["score"])
        ks = compute_ks(grp["target"], grp["score"])
        rows.append(
            {
                "year": yr,
                "n": len(grp),
                "bad_rate": grp["target"].mean(),
                "auc": auc,
                "ks": ks,
            }
        )

    return pd.DataFrame(rows)
