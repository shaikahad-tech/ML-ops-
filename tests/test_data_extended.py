"""Extended tests for data generation: persistence, calibration, edge cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mlops.config import Config
from mlops.data import generate as generate_module
from mlops.data.generate import generate_customer_data, save_data
from mlops.data.preprocess import (
    NUMERIC_FEATURES,
    build_preprocessor,
    split_features_target,
)


def test_save_data_creates_csvs(tmp_path: Path):
    cfg = Config()
    cfg.data.n_samples = 200
    cfg.data.data_dir = str(tmp_path)
    df = generate_customer_data(cfg)
    train_path, test_path = save_data(df, cfg)

    assert train_path.exists()
    assert test_path.exists()
    assert train_path.name == "train.csv"
    assert test_path.name == "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    # 80/20 split.
    assert len(train_df) + len(test_df) == 200
    assert abs(len(test_df) / 200 - 0.2) < 0.05


def test_save_data_preserves_columns(tmp_path: Path):
    cfg = Config()
    cfg.data.n_samples = 100
    cfg.data.data_dir = str(tmp_path)
    df = generate_customer_data(cfg)
    train_path, _ = save_data(df, cfg)
    out = pd.read_csv(train_path)
    for col in ["customer_id", "tenure_months", "churn"]:
        assert col in out.columns


def test_churn_is_valid_binary_rate():
    """Churn should be binary with a reasonable positive rate."""
    cfg = Config()
    cfg.data.n_samples = 5000
    df = generate_customer_data(cfg)
    rate = df["churn"].mean()
    assert 0.0 < rate < 1.0  # not degenerate


def test_generate_data_deterministic_with_seed():
    cfg1 = Config()
    cfg1.data.n_samples = 100
    cfg1.seed = 42
    cfg2 = Config()
    cfg2.data.n_samples = 100
    cfg2.seed = 42
    df1 = generate_customer_data(cfg1)
    df2 = generate_customer_data(cfg2)
    pd.testing.assert_frame_equal(df1, df2)


def test_generate_data_different_seeds_differ():
    cfg1 = Config()
    cfg1.data.n_samples = 100
    cfg1.seed = 1
    cfg2 = Config()
    cfg2.data.n_samples = 100
    cfg2.seed = 999
    df1 = generate_customer_data(cfg1)
    df2 = generate_customer_data(cfg2)
    assert not df1.equals(df2)


def test_total_charges_is_numeric():
    cfg = Config()
    cfg.data.n_samples = 200
    df = generate_customer_data(cfg)
    assert pd.api.types.is_numeric_dtype(df["total_charges"])


def test_contract_type_values():
    cfg = Config()
    cfg.data.n_samples = 500
    df = generate_customer_data(cfg)
    assert set(df["contract_type"].unique()).issubset({"Month-to-month", "One year", "Two year"})


def test_internet_service_values():
    cfg = Config()
    cfg.data.n_samples = 500
    df = generate_customer_data(cfg)
    assert set(df["internet_service"].unique()).issubset({"DSL", "Fiber optic", "No"})


def test_payment_method_values():
    cfg = Config()
    cfg.data.n_samples = 500
    df = generate_customer_data(cfg)
    assert set(df["payment_method"].unique()).issubset(
        {"Electronic check", "Mailed check", "Bank transfer", "Credit card"}
    )


def test_customer_ids_unique():
    cfg = Config()
    cfg.data.n_samples = 300
    df = generate_customer_data(cfg)
    assert df["customer_id"].is_unique


def test_tenure_within_range():
    cfg = Config()
    cfg.data.n_samples = 500
    df = generate_customer_data(cfg)
    assert df["tenure_months"].min() >= 1
    assert df["tenure_months"].max() <= 72


def test_num_products_within_range():
    cfg = Config()
    cfg.data.n_samples = 500
    df = generate_customer_data(cfg)
    assert df["num_products"].min() >= 1
    assert df["num_products"].max() <= 4


def test_data_dir_created_if_missing(tmp_path: Path):
    cfg = Config()
    cfg.data.n_samples = 50
    data_dir = tmp_path / "nested" / "data"
    cfg.data.data_dir = str(data_dir)
    df = generate_customer_data(cfg)
    save_data(df, cfg)
    assert data_dir.exists()


def test_save_data_uses_configured_path_resolver(tmp_path: Path, monkeypatch):
    cfg = Config()
    cfg.data.n_samples = 100
    cfg.data.data_dir = "relative-data"
    df = generate_customer_data(cfg)
    calls = []

    def fake_resolve(received_cfg, value):
        calls.append((received_cfg, value))
        return tmp_path / "resolved"

    monkeypatch.setattr(generate_module, "resolve_path", fake_resolve)
    train_path, test_path = save_data(df, cfg)

    assert calls == [(cfg, "relative-data")]
    assert train_path.parent == tmp_path / "resolved"
    assert test_path.parent == tmp_path / "resolved"
    assert train_path.exists() and test_path.exists()


def _missing_feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure_months": [1.0, np.nan, 3.0, 4.0],
            "monthly_charges": [10.0, np.nan, 30.0, 40.0],
            "total_charges": [10.0, 20.0, np.nan, 160.0],
            "num_support_calls": [0.0, 1.0, np.nan, 3.0],
            "num_products": [1.0, 2.0, 3.0, np.nan],
            "contract_type": ["Month-to-month", None, "One year", "Month-to-month"],
            "internet_service": ["DSL", "DSL", None, "Fiber optic"],
            "payment_method": ["Credit card", "Credit card", "Mailed check", None],
            "churn": [0, 1, 0, 1],
        }
    )


def test_preprocessor_imputes_before_scaling_and_encoding():
    frame = _missing_feature_frame()
    X, _ = split_features_target(frame)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)

    assert np.isfinite(transformed).all()
    numeric_pipe = preprocessor.named_transformers_["num"]
    categorical_pipe = preprocessor.named_transformers_["cat"]
    assert numeric_pipe.named_steps["imputer"].strategy == "median"
    assert categorical_pipe.named_steps["imputer"].strategy == "most_frequent"
    assert categorical_pipe.named_steps["onehot"].handle_unknown == "ignore"

    expected_medians = frame[NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(numeric_pipe.named_steps["imputer"].statistics_, expected_medians)
    assert categorical_pipe.named_steps["imputer"].statistics_.tolist() == [
        "Month-to-month",
        "DSL",
        "Credit card",
    ]


def test_preprocessor_ignores_unknown_categories():
    frame = _missing_feature_frame()
    X, _ = split_features_target(frame)
    preprocessor = build_preprocessor()
    fitted = preprocessor.fit(X)
    baseline = preprocessor.transform(X)

    unknown = X.iloc[[0]].copy()
    unknown["contract_type"] = "New contract"
    transformed = preprocessor.transform(unknown)

    assert transformed.shape == (1, baseline.shape[1])
    assert np.isfinite(transformed).all()
    feature_names = fitted.get_feature_names_out()
    contract_columns = [
        index for index, name in enumerate(feature_names) if name.startswith("cat__contract_type_")
    ]
    assert contract_columns
    assert np.all(transformed[0, contract_columns] == 0)
