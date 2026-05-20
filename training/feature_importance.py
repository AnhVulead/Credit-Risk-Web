"""
Feature importance utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def print_booster_importance(booster, feature_names):
    booster.feature_names = list(feature_names)
    results = {}
    for imp_type in ["gain", "weight", "cover"]:
        scores = booster.get_score(importance_type=imp_type)
        fi = (
            pd.DataFrame.from_dict(scores, orient="index", columns=[imp_type])
            .reindex(feature_names)
            .fillna(0)
            .sort_values(imp_type, ascending=False)
        )
        results[imp_type] = fi
    return results


def cluster_importance(feature_names, gain_scores, cluster_map):
    gain_series = pd.Series(gain_scores).reindex(feature_names).fillna(0)
    rows = []
    for cluster_name, feats in cluster_map.items():
        matched = [
            score
            for fname, score in zip(feature_names, gain_series.values)
            if any(f in fname for f in feats)
        ]
        if matched:
            rows.append(
                {
                    "cluster": cluster_name,
                    "mean_gain": float(np.mean(matched)),
                    "max_gain": float(np.max(matched)),
                    "n": int(len(matched)),
                }
            )
        else:
            rows.append(
                {
                    "cluster": cluster_name,
                    "mean_gain": 0.0,
                    "max_gain": 0.0,
                    "n": 0,
                }
            )
    return pd.DataFrame(rows)
