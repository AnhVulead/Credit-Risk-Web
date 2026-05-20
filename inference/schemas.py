# src/inference/schemas.py
from typing import Optional
from pydantic import BaseModel


class ApplicationInput(BaseModel):
    # Loan
    loan_amnt:            float
    term:                 str
    purpose:              str
    initial_list_status:  str
    # Borrower
    annual_inc:           float
    dti:                  Optional[float] = None
    verification_status:  str
    emp_length:           str
    home_ownership:       str
    # FICO
    fico_range_low:       float
    fico_range_high:      float
    # Revolving
    revol_util:           Optional[float] = None
    revol_bal:            float
    total_rev_hi_lim:     float
    tot_hi_cred_lim:      float
    bc_open_to_buy:       Optional[float] = None
    total_bc_limit:       Optional[float] = None
    bc_util:              Optional[float] = None
    percent_bc_gt_75:     Optional[float] = None
    # Delinquency
    delinq_2yrs:          float = 0
    inq_last_6mths:       float = 0
    mths_since_last_delinq: Optional[float] = None
    delinq_amnt:          float = 0
    # Accounts
    open_acc:             float
    pub_rec:              float = 0
    total_acc:            float
    mort_acc:             float = 0
    num_actv_bc_tl:       Optional[float] = None
    num_actv_rev_tl:      Optional[float] = None
    num_accts_ever_120_pd: float = 0
    num_tl_90g_dpd_24m:   float = 0
    num_tl_30dpd:         float = 0
    num_tl_op_past_12m:   float = 0
    acc_open_past_24mths: float = 0
    pub_rec_bankruptcies: float = 0
    tax_liens:            float = 0
    num_bc_tl:            Optional[float] = None
    num_il_tl:            Optional[float] = None
    num_op_rev_tl:        Optional[float] = None
    num_rev_accts:        Optional[float] = None
    num_rev_tl_bal_gt_0:  Optional[float] = None
    pct_tl_nvr_dlq:               Optional[float] = None
    total_il_high_credit_limit:   Optional[float] = None
    mo_sin_old_il_acct:    Optional[float] = None
    mo_sin_old_rev_tl_op:  Optional[float] = None
    earliest_cr_line:      str