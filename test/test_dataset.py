import pandas as pd

from src.training.dataset import build_target, compute_spw


def test_build_target_maps_status():
    df = pd.DataFrame({
        "issue_d": pd.to_datetime(["2015-01-01", "2015-02-01"]),
        "loan_status": ["Fully Paid", "Charged Off"],
    })
    out = build_target(df)
    assert "target" in out.columns
    assert set(out["target"].tolist()) == {0, 1}


def test_compute_spw():
    df = pd.DataFrame({"target": [0, 0, 0, 1]})
    spw = compute_spw(df)
    assert spw == 3.0
