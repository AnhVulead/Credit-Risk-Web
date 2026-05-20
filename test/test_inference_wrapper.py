import pandas as pd
import numpy as np

from src.inference.predictor import CreditRiskModel


def test_inference_validation_missing_features():
    model = CreditRiskModel()
    model.feature_manifest = ["a", "b"]
    model.target_encode_features = []
    X = pd.DataFrame({"a": [1]})

    try:
        model._validate(X)
    except ValueError as exc:
        assert "Missing features" in str(exc)
    else:
        assert False, "Expected ValueError for missing features"
