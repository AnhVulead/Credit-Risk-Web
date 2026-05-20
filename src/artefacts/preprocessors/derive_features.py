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
