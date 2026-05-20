# src/data/feature_engineering.py
"""
Feature engineering — converts 46 raw form fields into
the full engineered DataFrame expected by the model.
"""

import numpy as np
import pandas as pd
from src.common.constants import (
    PURPOSE_RISK, HOME_RISK, INITIAL_LIST, EMP_LENGTH,
)


def derive_features(raw: dict) -> pd.DataFrame:
    """
    Convert raw applicant dict → engineered DataFrame.
    issue_d is always today (application time).
    """
    df = pd.DataFrame([raw])

    # Dates
    df["issue_d"] = pd.Timestamp.today().normalize()
    df["earliest_cr_line"] = pd.to_datetime(
        df["earliest_cr_line"], format="%b-%Y", errors="coerce"
    )

    # Base numerics
    df["fico_mean"] = (df["fico_range_high"] + df["fico_range_low"]) / 2
    df["fico_gap"]  = df["fico_range_high"] - df["fico_range_low"]
    df["credit_age_months"] = (
        (df["issue_d"] - df["earliest_cr_line"]).dt.days / 30.44
    )

    # Scalar series
    annual_inc   = df["annual_inc"].replace(0, np.nan)
    rev_hi_lim   = df["total_rev_hi_lim"].replace(0, np.nan)
    credit_age   = df["credit_age_months"].replace(0, np.nan)
    total_acc_s  = df["total_acc"].replace(0, np.nan)
    fico_s       = df["fico_mean"].fillna(df["fico_mean"].median())
    dti_s        = pd.to_numeric(df["dti"], errors="coerce").fillna(0)
    revol_util_s = pd.to_numeric(df["revol_util"], errors="coerce").fillna(0)
    lti_raw      = df["loan_amnt"] / annual_inc

    _build_capacity(df, lti_raw, rev_hi_lim)
    _build_character(df)
    _build_capital(df)
    _build_conditions(df, credit_age)
    _build_fico_bucket(df)
    _build_interactions(df, fico_s, dti_s, revol_util_s, credit_age,
                        total_acc_s, annual_inc, lti_raw)
    _apply_ordinal_encoding(df)
    _cast_to_float(df)

    return df


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to a full DataFrame."""
    df = df.copy()

    # Base numerics
    df["fico_mean"] = (df["fico_range_high"] + df["fico_range_low"]) / 2
    df["fico_gap"] = df["fico_range_high"] - df["fico_range_low"]
    df["credit_age_months"] = (
        (df["issue_d"] - df["earliest_cr_line"]).dt.days / 30.44
    )

    annual_inc = df["annual_inc"].replace(0, np.nan)
    rev_hi_lim = df["total_rev_hi_lim"].replace(0, np.nan)
    credit_age = df["credit_age_months"].replace(0, np.nan)
    total_acc_s = df["total_acc"].replace(0, np.nan)
    fico_s = df["fico_mean"].fillna(df["fico_mean"].median())
    dti_s = pd.to_numeric(df["dti"], errors="coerce").fillna(0)
    revol_util_s = pd.to_numeric(df["revol_util"], errors="coerce").fillna(0)
    lti_raw = df["loan_amnt"] / annual_inc

    _build_capacity(df, lti_raw, rev_hi_lim)
    _build_character(df)
    _build_capital(df)
    _build_conditions(df, credit_age)
    _build_fico_bucket(df)
    _build_interactions(
        df,
        fico_s,
        dti_s,
        revol_util_s,
        credit_age,
        total_acc_s,
        annual_inc,
        lti_raw,
    )
    _apply_ordinal_encoding(df)
    _cast_to_float(df)

    return df


def _build_capacity(df, lti_raw, rev_hi_lim):
    df["loan_to_income"]       = lti_raw.clip(0, 10)
    df["lti_missing"]          = lti_raw.isna().astype(np.int8)
    df["revol_bal_to_limit"]   = df["revol_bal"] / rev_hi_lim
    df["loan_to_credit_limit"] = (
        df["loan_amnt"] / df["tot_hi_cred_lim"].replace(0, np.nan)
    )
    df["dti_missing"] = df["dti"].isna().astype(np.int8)


def _build_character(df):
    mths_cols  = ["mths_since_last_delinq", "mths_since_last_record",
                  "mths_since_last_major_derog"]
    avail_mths = [c for c in mths_cols if c in df.columns]

    if avail_mths:
        df["ever_had_delinq"]    = df[avail_mths].notna().any(axis=1).astype(np.int8)
        df["mths_since_any_bad"] = df[avail_mths].min(axis=1)
        df.loc[df["ever_had_delinq"] == 0, "mths_since_any_bad"] = -1
    else:
        df["ever_had_delinq"]    = 0
        df["mths_since_any_bad"] = -1

    m = df["mths_since_any_bad"].fillna(-1)
    df["delinq_recency_score"] = np.select(
        [m == -1, m < 6, m < 12, m < 24, m < 48],
        [0,       5,     4,      3,      2],
        default=1,
    ).astype(np.int8)


def _build_capital(df):
    df["bc_revol_share"] = (
        df["num_actv_bc_tl"].fillna(0)
        / (df["num_actv_rev_tl"].fillna(0) + 1)
    )
    df["revol_util_missing"] = df["revol_util"].isna().astype(np.int8)


def _build_conditions(df, credit_age):
    def _emp_len(s):
        s = str(s).strip().lower()
        return -1 if s in ("nan", "n/a", "") else EMP_LENGTH.get(s, -1)

    df["emp_len_num"]     = df["emp_length"].apply(_emp_len)
    df["emp_len_missing"] = (df["emp_len_num"] == -1).astype(np.int8)
    df["emp_len_num"]     = df["emp_len_num"].replace(-1, 3)

    is_verified = df["verification_status"].isin(
        ["Verified", "Source Verified"]
    ).astype(np.int8)
    df["is_income_verified"] = is_verified

    df["credit_maturity_score"] = (
        np.log1p(credit_age.fillna(0))
        - np.log1p(df["loan_to_income"].fillna(0))
    )
    df["issue_quarter"] = df["issue_d"].dt.quarter


def _build_fico_bucket(df):
    def _bucket(f):
        if pd.isna(f):  return 3
        if f >= 750:    return 0
        if f >= 720:    return 1
        if f >= 680:    return 2
        if f >= 650:    return 3
        if f >= 620:    return 4
        return 5

    df["fico_risk_bucket"] = df["fico_mean"].apply(_bucket)


def _build_interactions(df, fico_s, dti_s, revol_util_s, credit_age,
                         total_acc_s, annual_inc, lti_raw):
    lti_s        = df["loan_to_income"].fillna(0)
    delinq_rec_s = df.get("delinq_recency_score", pd.Series(0, index=df.index)).fillna(0)
    had_delinq_s = df.get("ever_had_delinq", pd.Series(0, index=df.index)).fillna(0)
    is_verified  = df["is_income_verified"]

    # C1
    df["clean_prime_flag"]  = ((fico_s >= 720) & (had_delinq_s == 0)).astype(np.int8)
    df["subprime_distress"] = ((fico_s < 650) & (delinq_rec_s >= 3)).astype(np.int8)

    # C2
    util_norm = revol_util_s.clip(0, 100) / 100
    dti_norm  = dti_s.clip(0, 60) / 60
    df["util_dti_product"]  = util_norm * dti_norm
    df["maxed_high_dti"]    = ((revol_util_s > 90) & (dti_s > 35)).astype(np.int8)
    df["revol_stress_tier"] = np.select(
        [revol_util_s < 50, revol_util_s < 80], [0, 1], default=2
    ).astype(np.int8)

    # C3
    df["high_lti_unverified"] = ((lti_s > 0.4) & (is_verified == 0)).astype(np.int8)
    df["income_loan_tier"] = (
        pd.qcut(lti_s.clip(0, 5), q=5, labels=False, duplicates="drop")
        .fillna(2).astype(np.int8)
    )

    # C4
    total_bad = (
        df["num_accts_ever_120_pd"].fillna(0)
        + df["num_tl_90g_dpd_24m"].fillna(0)
        + df["num_tl_30dpd"].fillna(0)
    )
    df["derog_density"]       = (total_bad / total_acc_s).fillna(0).clip(0, 1)
    df["inq_delinq_pressure"] = (
        df["inq_last_6mths"].fillna(0) * df["delinq_2yrs"].fillna(0)
    ).clip(0, 20)

    # C6
    term_months = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float).fillna(36)
    df["monthly_burden_ratio"] = (
        df["loan_amnt"] / term_months / (annual_inc / 12)
    ).clip(0, 2).fillna(0)
    df["delinq_velocity"] = (
        df["delinq_2yrs"].fillna(0) / (credit_age.fillna(24) / 24)
    ).clip(0, 10)

    raw_buffer = df["tot_hi_cred_lim"].fillna(0) - df["revol_bal"].fillna(0)
    df["credit_buffer"] = np.sign(raw_buffer) * np.log1p(np.abs(raw_buffer) / 1000)


def _apply_ordinal_encoding(df):
    df["purpose_risk"]      = df["purpose"].map(PURPOSE_RISK).fillna(3).astype(np.int8)
    df["home_risk"]         = df["home_ownership"].map(HOME_RISK).fillna(3).astype(np.int8)
    df["initial_list_risk"] = df["initial_list_status"].map(INITIAL_LIST).fillna(1).astype(np.int8)
    df["term"] = df["term"].astype(str).str.extract(r"(\d+)")[0].fillna("36")


def _cast_to_float(df):
    skip_cols = {"issue_d", "earliest_cr_line"}
    for col in df.columns:
        if col in skip_cols or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        except Exception:
            pass