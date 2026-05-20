# src/common/constants.py
"""
All feature lists, ordinal mappings, risk bands, and display names.
Both training and inference import from here — single source of truth.
"""

# ── Feature Groups ─────────────────────────────────────────────
FINANCIAL_FEATURES = [
    "loan_amnt", "annual_inc", "revol_bal",
    "total_rev_hi_lim", "tot_hi_cred_lim",
    "total_bc_limit", "total_il_high_credit_limit",
    "bc_open_to_buy", "delinq_amnt",
]

COUNT_FEATURES = [
    "delinq_2yrs", "inq_last_6mths", "open_acc",
    "pub_rec", "total_acc", "mort_acc",
    "num_accts_ever_120_pd", "num_actv_bc_tl",
    "num_actv_rev_tl", "pub_rec_bankruptcies",
    "tax_liens", "acc_open_past_24mths",
    "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_accts", "num_rev_tl_bal_gt_0",
    "num_tl_90g_dpd_24m", "num_tl_30dpd",
    "num_tl_op_past_12m",
]

TIME_FEATURES = [
    "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op",
    "credit_age_months", "mths_since_any_bad",
]

RATIO_FEATURES = [
    "dti", "revol_util", "bc_util",
    "pct_tl_nvr_dlq", "percent_bc_gt_75",
    "loan_to_income", "revol_bal_to_limit",
    "loan_to_credit_limit", "bc_revol_share",
    "credit_maturity_score",
]

BUCKET_FEATURES = [
    "fico_risk_bucket", "delinq_recency_score",
    "ever_had_delinq", "is_income_verified",
    "emp_len_num", "emp_len_missing",
    "lti_missing", "dti_missing",
    "revol_util_missing", "issue_quarter",
    "purpose_risk", "home_risk", "initial_list_risk",
]

CREDIT_SCORE_FEATURES = ["fico_mean", "fico_gap"]
OHE_FEATURES = ["term"]
TARGET_ENCODE_FEATURES = ["verification_status"]

INTERACTION_FEATURES = [
    "clean_prime_flag", "subprime_distress",
    "util_dti_product", "maxed_high_dti", "revol_stress_tier",
    "high_lti_unverified", "income_loan_tier",
    "derog_density", "inq_delinq_pressure",
    "monthly_burden_ratio", "delinq_velocity", "credit_buffer",
]

FEATURE_MANIFEST = (
    FINANCIAL_FEATURES + COUNT_FEATURES + TIME_FEATURES
    + RATIO_FEATURES + BUCKET_FEATURES + CREDIT_SCORE_FEATURES
    + OHE_FEATURES + INTERACTION_FEATURES + TARGET_ENCODE_FEATURES
)

LEAKED_FEATURES = frozenset([
    "int_rate", "sub_grade", "installment",
    "monthly_payment_burden", "total_debt_to_income",
    "payment_to_limit_ratio",
])

# ── Ordinal Mappings ────────────────────────────────────────────
PURPOSE_RISK = {
    "credit_card": 1, "car": 1,
    "home_improvement": 2, "major_purchase": 2, "renewable_energy": 2,
    "medical": 3, "moving": 3, "vacation": 3, "wedding": 3, "house": 3,
    "debt_consolidation": 4, "other": 4,
    "small_business": 5, "educational": 5,
}
HOME_RISK    = {"OWN": 1, "MORTGAGE": 2, "RENT": 3, "OTHER": 4, "NONE": 4, "ANY": 4}
INITIAL_LIST = {"f": 1, "w": 2}
EMP_LENGTH   = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3,
    "4 years": 4,  "5 years": 5, "6 years": 6, "7 years": 7,
    "8 years": 8,  "9 years": 9, "10+ years": 10,
}

# ── Risk Bands ──────────────────────────────────────────────────
# (pd_low, pd_high, grade, label, color)
RISK_BANDS = [
    (0.00, 0.05, "A", "Very Low Risk",  "#22c55e"),
    (0.05, 0.12, "B", "Low Risk",       "#84cc16"),
    (0.12, 0.22, "C", "Medium Risk",    "#f59e0b"),
    (0.22, 0.35, "D", "High Risk",      "#f97316"),
    (0.35, 1.01, "E", "Very High Risk", "#ef4444"),
]

# ── Recommendations ─────────────────────────────────────────────
RECOMMENDATIONS = {
    "A": dict(
        decision="APPROVE", decision_vn="PHÊ DUYỆT", color="#22c55e",
        reason="Very low risk. Meets all criteria.",
        action="Auto-approve.",
    ),
    "B": dict(
        decision="APPROVE", decision_vn="PHÊ DUYỆT CÓ THEO DÕI", color="#84cc16",
        reason="Low risk. Approve with periodic monitoring.",
        action="Approve — log SHAP drivers for monitoring.",
    ),
    "C": dict(
        decision="REVIEW", decision_vn="XEM XÉT THỦ CÔNG", color="#f59e0b",
        reason="Medium risk. Manual review required.",
        action="Route to manual underwriting.",
    ),
    "D": dict(
        decision="DECLINE", decision_vn="TỪ CHỐI (MỀM)", color="#f97316",
        reason="High risk. Decline or require additional collateral.",
        action="Decline or request collateral.",
    ),
    "E": dict(
        decision="REJECT", decision_vn="TỪ CHỐI", color="#ef4444",
        reason="Very high risk. Auto-reject.",
        action="Auto-reject.",
    ),
}