import pandas as pd

from src.data.feature_enginnering import derive_features
from src.training.preprocessing import build_train_matrix


def test_build_train_matrix_shape():
    raw = {
        "loan_amnt": 15000,
        "term": "36 months",
        "purpose": "debt_consolidation",
        "initial_list_status": "w",
        "annual_inc": 65000,
        "dti": 18.5,
        "verification_status": "Verified",
        "emp_length": "5 years",
        "home_ownership": "RENT",
        "fico_range_low": 700,
        "fico_range_high": 704,
        "revol_util": 42.0,
        "revol_bal": 8000,
        "total_rev_hi_lim": 20000,
        "tot_hi_cred_lim": 50000,
        "bc_open_to_buy": 3000,
        "total_bc_limit": 12000,
        "bc_util": 55.0,
        "percent_bc_gt_75": 25.0,
        "delinq_2yrs": 0,
        "inq_last_6mths": 1,
        "mths_since_last_delinq": None,
        "delinq_amnt": 0,
        "open_acc": 8,
        "pub_rec": 0,
        "total_acc": 14,
        "mort_acc": 1,
        "num_actv_bc_tl": 3,
        "num_actv_rev_tl": 5,
        "num_accts_ever_120_pd": 0,
        "num_tl_90g_dpd_24m": 0,
        "num_tl_30dpd": 0,
        "num_tl_op_past_12m": 2,
        "acc_open_past_24mths": 3,
        "pub_rec_bankruptcies": 0,
        "tax_liens": 0,
        "num_bc_tl": 5,
        "num_il_tl": 4,
        "num_op_rev_tl": 6,
        "num_rev_accts": 8,
        "num_rev_tl_bal_gt_0": 4,
        "pct_tl_nvr_dlq": 95.0,
        "total_il_high_credit_limit": 25000,
        "mo_sin_old_il_acct": 84,
        "mo_sin_old_rev_tl_op": 120,
        "earliest_cr_line": "Jan-2010",
    }
    df = derive_features(raw)
    rows = [df.copy() for _ in range(6)]
    X = pd.concat(rows, ignore_index=True)
    y = pd.Series([0, 1, 0, 1, 0, 1])

    X_mat, _, _ = build_train_matrix(X, y)
    assert X_mat.shape[0] == 6
