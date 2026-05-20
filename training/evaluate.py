"""
Training evaluation utilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    recall_score,
    precision_score,
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)


def compute_ks(y_true, y_prob) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_gini(y_true, y_prob) -> float:
    return 2 * roc_auc_score(y_true, y_prob) - 1


def compute_pr_auc(y_true, y_prob) -> float:
    return average_precision_score(y_true, y_prob)


def compute_recall_at_precision_floor(y_true, y_prob, min_precision: float = 0.35):
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    mask = prec[:-1] >= min_precision
    if not mask.any():
        return 0.0, 0.5
    best_idx = np.argmax(rec[:-1][mask])
    return float(rec[:-1][mask][best_idx]), float(thresholds[mask][best_idx])


def compute_lift_at_k(y_true, y_prob, k: float = 0.10) -> float:
    y_arr = np.asarray(y_true)
    prob_arr = np.asarray(y_prob)
    n = len(y_arr)
    top_k = np.argsort(prob_arr)[::-1][: int(n * k)]
    base = y_arr.mean()
    top_rate = y_arr[top_k].mean()
    return float(top_rate / base) if base > 0 else float("nan")


def compute_ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return float(ece / len(y_true))


def compute_psi(expected, actual, n_bins: int = 10) -> float:
    def _bin_edges(x):
        return np.quantile(x, np.linspace(0, 1, n_bins + 1))

    expected = np.asarray(expected)
    actual = np.asarray(actual)
    bins = _bin_edges(expected)
    psi = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        is_last = i == n_bins - 1
        e = ((expected >= lo) & (expected <= hi if is_last else expected < hi)).mean()
        a = ((actual >= lo) & (actual <= hi if is_last else actual < hi)).mean()
        e = max(e, 1e-6)
        a = max(a, 1e-6)
        psi += (a - e) * np.log(a / e)
    return float(psi)


def full_risk_report(name, y_true, y_prob) -> dict:
    return dict(
        model=name,
        roc_auc=roc_auc_score(y_true, y_prob),
        gini=compute_gini(y_true, y_prob),
        ks=compute_ks(y_true, y_prob),
        pr_auc=compute_pr_auc(y_true, y_prob),
        brier=brier_score_loss(y_true, y_prob),
        ece=compute_ece(y_true, y_prob),
        recall_at_p35=compute_recall_at_precision_floor(y_true, y_prob, 0.35)[0],
        lift_10=compute_lift_at_k(y_true, y_prob, 0.10),
        lift_20=compute_lift_at_k(y_true, y_prob, 0.20),
    )


def evaluate_at_threshold(y_true, y_prob, thr: float, name: str) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    rec = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    approval_rate = (y_pred == 0).mean()
    approved_mask = y_pred == 0
    if hasattr(y_true, "values"):
        bad_in_approved = y_true.values[approved_mask].mean() if approved_mask.any() else np.nan
    else:
        bad_in_approved = y_true[approved_mask].mean() if approved_mask.any() else np.nan
    return dict(
        model=name,
        threshold=thr,
        recall=rec,
        precision=prec,
        accuracy=acc,
        approval_rate=approval_rate,
        bad_rate_in_approved=bad_in_approved,
    )


def classification_report_dict(y_true, y_pred) -> dict:
    return classification_report(y_true, y_pred, digits=4, output_dict=True)
