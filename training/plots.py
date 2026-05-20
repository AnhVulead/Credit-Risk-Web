"""
Plotting helpers for reports.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from src.training.evaluate import compute_ks, compute_lift_at_k
from src.training.calibration import calibration_curve_data


def plot_score_distribution_roc_ks(y_test, proba, threshold: float, out_path: str | None = None):
    y_test_arr = np.asarray(y_test)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.hist(proba[y_test_arr == 0], bins=60, alpha=0.6, color="steelblue", label="Good (0)", density=True)
    ax.hist(proba[y_test_arr == 1], bins=60, alpha=0.6, color="tomato", label="Bad (1)", density=True)
    ax.axvline(threshold, color="black", linestyle="--", label=f"Threshold={threshold:.2f}")
    ax.set_title("Score Distribution (Test)")
    ax.set_xlabel("Predicted Probability")
    ax.legend()

    ax = axes[1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f"XGBoost (AUC={auc:.3f})", color="tomato")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC Curve (Test)")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend()

    ax = axes[2]
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    fpr_plot = fpr[1:]
    tpr_plot = tpr[1:]
    thresholds_plot = thresholds[1:]
    ks_vals = tpr_plot - fpr_plot
    ks_val = float(np.max(ks_vals))
    best_idx = int(np.argmax(ks_vals))
    ax.plot(thresholds_plot, tpr_plot, color="tomato", linestyle="-", alpha=0.7, label="TPR")
    ax.plot(thresholds_plot, fpr_plot, color="tomato", linestyle="--", alpha=0.5, label="FPR")
    ax.annotate(
        f"KS={ks_val:.3f}",
        xy=(thresholds_plot[best_idx], tpr_plot[best_idx]),
        fontsize=9,
        color="tomato",
    )
    ax.set_xlim(0, 1)
    ax.set_title("KS Curve (Test)")
    ax.set_xlabel("Score Threshold")
    ax.legend(fontsize=8)

    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()


def plot_calibration_curves(y_test, pd_raw_test, pd_cal_test, out_path: str | None = None):
    y_test_arr = np.asarray(y_test)
    n_bins = 15

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    frac_pos, mean_pred = calibration_curve_data(y_test_arr, pd_raw_test, n_bins)
    ax.plot(mean_pred, frac_pos, marker="o", markersize=4, label="Raw score", color="tomato")
    frac_pos, mean_pred = calibration_curve_data(y_test_arr, pd_cal_test, n_bins)
    ax.plot(mean_pred, frac_pos, marker="o", markersize=4, label="Isotonic PD", color="steelblue")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    ax.set_title("Reliability Diagram (Test)")
    ax.set_xlabel("Mean Predicted PD")
    ax.set_ylabel("Fraction of Positives (Actual Bad Rate)")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.hist(pd_raw_test, bins=60, alpha=0.55, color="tomato", density=True, label="Raw score")
    ax.hist(pd_cal_test, bins=60, alpha=0.55, color="steelblue", density=True, label="Isotonic PD")
    ax.axvline(y_test_arr.mean(), color="black", linestyle="--", linewidth=1.5,
               label=f"True bad rate={y_test_arr.mean():.3f}")
    ax.set_title("Score Distribution: Raw vs Calibrated")
    ax.set_xlabel("PD Score")
    ax.legend(fontsize=9)

    ax = axes[2]
    decile_df = {
        "pd_raw": pd_raw_test,
        "pd_cal": pd_cal_test,
        "actual": y_test_arr,
    }
    decile_df = __import__("pandas").DataFrame(decile_df)
    decile_df["decile"] = __import__("pandas").qcut(
        decile_df["pd_cal"], q=10, labels=[f"D{i}" for i in range(1, 11)], duplicates="drop"
    )
    dec_grp = decile_df.groupby("decile", observed=True).agg(
        mean_pd_cal=("pd_cal", "mean"),
        actual_bad_rate=("actual", "mean"),
        count=("actual", "count"),
    ).reset_index()

    x = range(len(dec_grp))
    ax.bar([i - 0.2 for i in x], dec_grp["mean_pd_cal"], width=0.35, color="steelblue", alpha=0.8,
           label="Mean calibrated PD")
    ax.bar([i + 0.2 for i in x], dec_grp["actual_bad_rate"], width=0.35, color="tomato", alpha=0.8,
           label="Actual bad rate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(dec_grp["decile"], rotation=45, fontsize=9)
    ax.set_title("PD Decile: Calibrated vs Actual")
    ax.set_xlabel("Decile (D1=lowest risk)")
    ax.set_ylabel("Rate")
    ax.legend(fontsize=9)

    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()


def plot_baseline_comparison(y_test, model_probas, metric_reports, out_path: str | None = None):
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle("Baseline Model Comparison — Test Set", fontsize=14, fontweight="bold")

    y_test_arr = np.asarray(y_test)
    models = [(name, proba, color) for name, (proba, color) in model_probas.items()]

    ax_roc = axes[0, 0]
    for name, proba, color in models:
        fpr, tpr, _ = roc_curve(y_test_arr, proba)
        auc = roc_auc_score(y_test_arr, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=color, linewidth=1.8)
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_title("ROC Curves")
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("TPR")
    ax_roc.legend(fontsize=8)

    ax_ks = axes[0, 1]
    for name, proba, color in models:
        fpr, tpr, thresholds = roc_curve(y_test_arr, proba)
        ax_ks.plot(thresholds[1:], (tpr - fpr)[1:], label=name, color=color, linewidth=1.5)
    ax_ks.set_title("KS Separation Curve")
    ax_ks.set_xlabel("Score Threshold")
    ax_ks.set_ylabel("TPR − FPR (KS)")
    ax_ks.legend(fontsize=8)

    ax_bar = axes[0, 2]
    metric_keys = ["roc_auc", "gini", "ks"]
    x = np.arange(len(metric_keys))
    w = 0.18
    for i, (name, proba, color) in enumerate(models):
        vals = [metric_reports[name][k] for k in metric_keys]
        ax_bar.bar(x + i * w, vals, width=w, label=name, color=color, alpha=0.85)
    ax_bar.set_xticks(x + 1.5 * w)
    ax_bar.set_xticklabels(["ROC-AUC", "Gini", "KS"])
    ax_bar.set_title("Key Discriminatory Metrics")
    ax_bar.legend(fontsize=7)
    ax_bar.set_ylim(0, 1)

    ax_lift = axes[0, 3]
    lifts = [compute_lift_at_k(y_test_arr, proba, 0.10) for _, proba, _ in models]
    colors = [color for _, _, color in models]
    names = [n.replace(" Baseline", "").replace(" Regression", "\nRegression") for n, _, _ in models]
    ax_lift.bar(names, lifts, color=colors, alpha=0.85)
    ax_lift.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax_lift.set_title("Lift @ Top 10%")
    ax_lift.set_ylabel("Lift")

    for i, (name, proba, color) in enumerate(models):
        ax = axes[1, i]
        ax.hist(proba[y_test_arr == 0], bins=50, alpha=0.6, density=True, color="steelblue", label="Good (0)")
        ax.hist(proba[y_test_arr == 1], bins=50, alpha=0.6, density=True, color="tomato", label="Bad (1)")
        ks_val = compute_ks(y_test_arr, proba)
        ax.set_title(f"{name}\nKS={ks_val:.3f}", fontsize=10)
        ax.set_xlabel("Predicted Probability")
        ax.legend(fontsize=8)

    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()


def plot_calibration_panels(y_test, cal_models, out_path: str | None = None):
    y_test_arr = np.asarray(y_test)
    fig, axes = plt.subplots(1, len(cal_models), figsize=(22, 5))
    fig.suptitle("Calibration Reliability Diagrams — Test Set (Raw vs Isotonic)", fontsize=13)

    for ax, (name, raw, cal, color) in zip(axes, cal_models):
        fp_raw, mp_raw = calibration_curve_data(y_test_arr, raw, n_bins=15)
        fp_cal, mp_cal = calibration_curve_data(y_test_arr, cal, n_bins=15)
        ax.plot(mp_raw, fp_raw, "o-", color=color, alpha=0.6, label="Raw", markersize=4)
        ax.plot(mp_cal, fp_cal, "s--", color=color, label="Isotonic", markersize=4)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Mean Predicted PD")
        ax.set_ylabel("Actual Bad Rate")
        ax.legend(fontsize=8)

    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()


def plot_feature_importance_comparison(
    xgb_model,
    lgb_model,
    rf_model,
    feature_names,
    out_path: str | None = None,
):
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    fig.suptitle("Top 20 Feature Importances — Baseline Models", fontsize=13)

    booster = xgb_model.get_booster()
    booster.feature_names = list(feature_names)
    xgb_gain = (
        __import__("pandas")
        .Series(booster.get_score(importance_type="gain"))
        .sort_values(ascending=False)
        .head(20)
    )
    axes[0].barh(xgb_gain.index[::-1], xgb_gain.values[::-1], color="tomato", alpha=0.85)
    axes[0].set_title("XGBoost — Gain Importance")
    axes[0].set_xlabel("Mean Gain")

    lgb_fi = (
        __import__("pandas")
        .Series(lgb_model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(20)
    )
    axes[1].barh(lgb_fi.index[::-1], lgb_fi.values[::-1], color="darkorchid", alpha=0.85)
    axes[1].set_title("LightGBM — Split Importance")
    axes[1].set_xlabel("Splits")

    rf_fi = (
        __import__("pandas")
        .Series(rf_model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(20)
    )
    axes[2].barh(rf_fi.index[::-1], rf_fi.values[::-1], color="seagreen", alpha=0.85)
    axes[2].set_title("Random Forest — Gini Importance")
    axes[2].set_xlabel("Mean Decrease Gini")

    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()
