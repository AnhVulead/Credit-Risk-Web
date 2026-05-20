"""
Feature selection helpers for training.
"""

from __future__ import annotations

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

POST_ORIGINATION_COLS = [
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "int_rate",
    "sub_grade",
    "grade",
    "installment",
    "funded_amnt_inv",
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "hardship_loan_status",
    "hardship_dpd",
    "hardship_length",
    "hardship_amount",
    "deferral_term",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    "debt_settlement_flag",
    "settlement_amount",
    "settlement_date",
    "settlement_percentage",
    "settlement_status",
    "settlement_term",
    "chargeoff_within_12_mths",
    "pymnt_plan",
]


def build_drop_cols():
    return ["target", "year", "issue_d", "loan_status"] + POST_ORIGINATION_COLS


def _avail(cols, X_cols):
    return [c for c in cols if c in X_cols]


def get_feature_groups(X_train):
    cols = X_train.columns
    groups = {
        "financial": _avail(FINANCIAL_FEATURES, cols),
        "count": _avail(COUNT_FEATURES, cols),
        "time": _avail(TIME_FEATURES, cols),
        "ratio": _avail(RATIO_FEATURES, cols),
        "bucket": _avail(BUCKET_FEATURES, cols),
        "credit_score": _avail(CREDIT_SCORE_FEATURES, cols),
        "target_encode": _avail(TARGET_ENCODE_FEATURES, cols),
        "ohe": _avail(OHE_FEATURES, cols),
        "interaction": _avail(INTERACTION_FEATURES, cols),
    }
    return groups
