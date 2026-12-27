import numpy as np
import pandas as pd
import pytest

from src.train import prepare_features, load_dataset


def test_prepare_features_keeps_known_engineered_features():
    X = pd.DataFrame({
        "Days_Since_Last_Transaction": [1, 2, 3],
        "Transaction_Amount_Deviation": [0.1, 0.2, 0.3],
        "Transaction_Frequency": [2, 3, 4],
        "amount": [100, 200, 300],
        "merchant_category": ["A", "B", "A"],
        "transaction_id": ["x1", "x2", "x3"],
    })
    X2, num_cols, cat_cols, dropped, unsupported = prepare_features(X)
    assert "fraud" not in X2.columns
    assert "amount" in X2.columns
    assert "Transaction_Frequency" in X2.columns
    assert "merchant_category" in cat_cols
    assert "amount" in num_cols
    assert "transaction_id" in dropped


def test_load_dataset_requires_target(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"amount": [10, 20], "fraud": [0, 1]}).to_csv(path, index=False)
    X, y = load_dataset(path, "fraud")
    assert list(X.columns) == ["amount"]
    assert y.tolist() == [0, 1]


def test_load_dataset_rejects_unknown_target_labels(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"amount": [10, 20], "fraud": ["no", "yes"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path, "fraud")
