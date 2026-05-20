"""
Threshold optimization utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.training.evaluate import compute_recall_at_precision_floor, evaluate_at_threshold


def find_optimal_threshold(y_val, proba_val, precision_floor: float = 0.30):
    rec, thr = compute_recall_at_precision_floor(y_val, proba_val, precision_floor)
    return float(thr), float(rec)


def threshold_sweep(y_val, proba_val, precision_floor: float = 0.30) -> pd.DataFrame:
    rows = []
    for t in np.arange(0.05, 0.95, 0.01):
        y_pred = (proba_val >= t).astype(int)
        if y_pred.sum() == 0:
            continue
        rec, thr = compute_recall_at_precision_floor(y_val, proba_val, precision_floor)
        rows.append(
            {
                "threshold": t,
                "recall": rec,
                "precision_floor": precision_floor,
                "threshold_at_floor": thr,
            }
        )
    return pd.DataFrame(rows)


def business_report(y_test, proba_test, threshold: float, name: str = "XGBoost") -> pd.DataFrame:
    results = [evaluate_at_threshold(y_test, proba_test, threshold, name)]
    return pd.DataFrame(results).set_index("model")
