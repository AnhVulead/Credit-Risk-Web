"""
Time-based split and validation windows.
"""

from __future__ import annotations

import pandas as pd


def time_based_split(df: pd.DataFrame):
    train = df[df["issue_d"] <= "2014-12-31"]
    val = df[(df["issue_d"] > "2014-12-31") & (df["issue_d"] <= "2015-12-31")]
    test = df[df["issue_d"] > "2015-12-31"]
    return train, val, test


def create_validation_windows():
    return [
        ("2012-12-31", "2013-12-31"),
        ("2013-12-31", "2014-12-31"),
        ("2014-12-31", "2015-12-31"),
        ("2015-12-31", "2016-12-31"),
    ]
