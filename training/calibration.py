"""
Isotonic calibration utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.training.evaluate import compute_ks, compute_ece


def fit_isotonic_calibrator(pd_raw_val, y_val):
    iso_cal = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso_cal.fit(pd_raw_val.astype(np.float64), np.asarray(y_val))
    return iso_cal


def apply_calibration(iso_cal, pd_raw):
    return iso_cal.predict(pd_raw.astype(np.float64))


def calibration_report(y_test, pd_raw_test, pd_cal_test):
    return {
        "ks_raw": compute_ks(y_test, pd_raw_test),
        "ks_cal": compute_ks(y_test, pd_cal_test),
        "auc_raw": roc_auc_score(y_test, pd_raw_test),
        "auc_cal": roc_auc_score(y_test, pd_cal_test),
        "brier_raw": brier_score_loss(y_test, pd_raw_test),
        "brier_cal": brier_score_loss(y_test, pd_cal_test),
        "ece_raw": compute_ece(y_test, pd_raw_test),
        "ece_cal": compute_ece(y_test, pd_cal_test),
    }


def build_pd_deciles(y_test, pd_raw_test, pd_cal_test):
    y_test_arr = np.asarray(y_test)
    decile_df = pd.DataFrame({
        "pd_raw": pd_raw_test,
        "pd_cal": pd_cal_test,
        "actual": y_test_arr,
    })
    decile_df["decile"] = pd.qcut(
        decile_df["pd_cal"], q=10, labels=[f"D{i}" for i in range(1, 11)], duplicates="drop"
    )

    report = (
        decile_df.groupby("decile", observed=True)
        .agg(
            count=("actual", "count"),
            n_bad=("actual", "sum"),
            actual_bad_rate=("actual", "mean"),
            mean_pd_raw=("pd_raw", "mean"),
            mean_pd_cal=("pd_cal", "mean"),
            min_pd_cal=("pd_cal", "min"),
            max_pd_cal=("pd_cal", "max"),
        )
        .reset_index()
    )
    report["calibration_error"] = (
        report["mean_pd_cal"] - report["actual_bad_rate"]
    ).abs()
    return report


def calibration_curve_data(y_true, proba, n_bins: int = 15):
    return calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
