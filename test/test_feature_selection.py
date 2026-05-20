import pandas as pd

from src.training.feature_selection import build_drop_cols, get_feature_groups


def test_feature_groups_non_empty():
    df = pd.DataFrame({
        "loan_amnt": [10000],
        "annual_inc": [60000],
        "revol_bal": [5000],
        "total_rev_hi_lim": [20000],
        "tot_hi_cred_lim": [50000],
        "total_bc_limit": [12000],
        "total_il_high_credit_limit": [25000],
        "bc_open_to_buy": [3000],
        "delinq_amnt": [0],
        "delinq_2yrs": [0],
        "inq_last_6mths": [1],
        "open_acc": [8],
        "pub_rec": [0],
        "total_acc": [14],
        "mort_acc": [1],
        "num_accts_ever_120_pd": [0],
        "num_actv_bc_tl": [3],
        "num_actv_rev_tl": [5],
        "pub_rec_bankruptcies": [0],
        "tax_liens": [0],
        "acc_open_past_24mths": [3],
        "num_bc_tl": [5],
        "num_il_tl": [4],
        "num_op_rev_tl": [6],
        "num_rev_accts": [8],
        "num_rev_tl_bal_gt_0": [4],
        "num_tl_90g_dpd_24m": [0],
        "num_tl_30dpd": [0],
        "num_tl_op_past_12m": [2],
        "mo_sin_old_il_acct": [84],
        "mo_sin_old_rev_tl_op": [120],
        "credit_age_months": [180],
        "mths_since_any_bad": [-1],
        "dti": [18.5],
        "revol_util": [42.0],
        "bc_util": [55.0],
        "pct_tl_nvr_dlq": [95.0],
        "percent_bc_gt_75": [25.0],
        "loan_to_income": [0.2],
        "revol_bal_to_limit": [0.2],
        "loan_to_credit_limit": [0.2],
        "bc_revol_share": [0.5],
        "credit_maturity_score": [1.2],
        "fico_risk_bucket": [2],
        "delinq_recency_score": [0],
        "ever_had_delinq": [0],
        "is_income_verified": [1],
        "emp_len_num": [5],
        "emp_len_missing": [0],
        "lti_missing": [0],
        "dti_missing": [0],
        "revol_util_missing": [0],
        "issue_quarter": [1],
        "purpose_risk": [4],
        "home_risk": [3],
        "initial_list_risk": [2],
        "fico_mean": [702],
        "fico_gap": [4],
        "term": ["36"],
        "verification_status": ["Verified"],
        "clean_prime_flag": [1],
        "subprime_distress": [0],
        "util_dti_product": [0.2],
        "maxed_high_dti": [0],
        "revol_stress_tier": [0],
        "high_lti_unverified": [0],
        "income_loan_tier": [2],
        "derog_density": [0.0],
        "inq_delinq_pressure": [0.0],
        "monthly_burden_ratio": [0.1],
        "delinq_velocity": [0.0],
        "credit_buffer": [0.2],
    })

    groups = get_feature_groups(df)
    assert len(groups["financial"]) > 0
    assert len(groups["interaction"]) > 0


def test_build_drop_cols():
    cols = build_drop_cols()
    assert "target" in cols
    assert "loan_status" in cols
