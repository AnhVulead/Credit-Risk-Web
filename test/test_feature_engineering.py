import pandas as pd

from src.data.feature_enginnering import apply_feature_engineering


def test_apply_feature_engineering_adds_columns():
    df = pd.DataFrame({
        "issue_d": pd.to_datetime(["2015-01-01"]),
        "earliest_cr_line": pd.to_datetime(["2010-01-01"]),
        "fico_range_low": [700],
        "fico_range_high": [704],
        "loan_amnt": [10000],
        "annual_inc": [60000],
        "total_rev_hi_lim": [20000],
        "tot_hi_cred_lim": [50000],
        "total_acc": [10],
        "dti": [15.0],
        "revol_util": [35.0],
        "revol_bal": [5000],
        "num_actv_bc_tl": [2],
        "num_actv_rev_tl": [4],
        "emp_length": ["5 years"],
        "verification_status": ["Verified"],
        "term": ["36 months"],
        "purpose": ["debt_consolidation"],
        "initial_list_status": ["w"],
        "home_ownership": ["RENT"],
        "delinq_2yrs": [0],
        "inq_last_6mths": [1],
        "num_accts_ever_120_pd": [0],
        "num_tl_90g_dpd_24m": [0],
        "num_tl_30dpd": [0],
        "mort_acc": [1],
        "bc_util": [40.0],
        "percent_bc_gt_75": [10.0],
        "open_acc": [5],
        "pub_rec": [0],
        "pub_rec_bankruptcies": [0],
        "tax_liens": [0],
        "num_tl_op_past_12m": [1],
        "acc_open_past_24mths": [2],
        "num_bc_tl": [3],
        "num_il_tl": [4],
        "num_op_rev_tl": [5],
        "num_rev_accts": [6],
        "num_rev_tl_bal_gt_0": [3],
        "pct_tl_nvr_dlq": [95.0],
        "total_il_high_credit_limit": [20000],
        "mo_sin_old_il_acct": [80],
        "mo_sin_old_rev_tl_op": [100],
    })

    out = apply_feature_engineering(df)
    assert "fico_mean" in out.columns
    assert "loan_to_income" in out.columns
    assert "credit_age_months" in out.columns
