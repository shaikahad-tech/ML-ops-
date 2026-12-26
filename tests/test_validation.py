"""Tests for reusable dataframe schema, range, and target validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops.validation import (
    validate_dataframe,
    validate_ranges,
    validate_schema,
    validate_target,
)


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["CUST-1", "CUST-2", "CUST-3", "CUST-4"],
            "tenure_months": [1, 12, 36, 72],
            "monthly_charges": [20.0, 65.0, 120.0, 500.0],
            "total_charges": [20.0, 780.0, 4320.0, 20000.0],
            "num_support_calls": [0, 2, 5, 50],
            "num_products": [1, 2, 4, 20],
            "contract_type": ["Month-to-month", "One year", "Two year", "Month-to-month"],
            "internet_service": ["DSL", "Fiber optic", "No", "DSL"],
            "payment_method": [
                "Electronic check",
                "Mailed check",
                "Bank transfer",
                "Credit card",
            ],
            "churn": [0, 1, 0, 1],
        }
    )


def test_validate_dataframe_accepts_valid_rows_and_null_features_for_imputation():
    df = valid_frame()
    df.loc[0, "monthly_charges"] = np.nan
    df.loc[1, "contract_type"] = None

    assert validate_dataframe(df, require_target=True) is df
    assert validate_schema(df, require_target=True) is df
    assert validate_ranges(df) is df
    assert validate_target(df) is df


def test_validate_schema_reports_missing_columns():
    df = valid_frame().drop(columns=["monthly_charges"])
    with pytest.raises(ValueError, match="monthly_charges"):
        validate_schema(df, require_target=True)


def test_validate_schema_can_require_a_custom_column():
    df = valid_frame().drop(columns=["customer_id"])
    with pytest.raises(ValueError, match="customer_id"):
        validate_schema(df, required_columns=["customer_id"])


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("tenure_months", 73),
        ("monthly_charges", -0.01),
        ("monthly_charges", 500.01),
        ("total_charges", 20000.01),
        ("num_support_calls", 51),
        ("num_products", 0),
    ],
)
def test_validate_ranges_rejects_out_of_range_values(column, value):
    df = valid_frame()
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=column):
        validate_dataframe(df, require_target=True)


def test_validate_ranges_rejects_non_numeric_values():
    df = valid_frame()
    df["monthly_charges"] = df["monthly_charges"].astype(object)
    df.loc[0, "monthly_charges"] = "not-a-number"
    with pytest.raises(ValueError, match="non-numeric"):
        validate_ranges(df)


def test_validate_categorical_rejects_unknown_values():
    df = valid_frame()
    df.loc[0, "contract_type"] = "Annual contract"
    with pytest.raises(ValueError, match="contract_type"):
        validate_dataframe(df, require_target=True)


@pytest.mark.parametrize("bad_target", [2, -1, "yes", np.nan])
def test_validate_target_rejects_non_binary_or_missing_values(bad_target):
    df = valid_frame()
    df["churn"] = df["churn"].astype(object)
    df.loc[0, "churn"] = bad_target
    with pytest.raises(ValueError, match="churn target"):
        validate_target(df)


def test_validate_target_requires_target_column_when_requested():
    df = valid_frame().drop(columns=["churn"])
    with pytest.raises(ValueError, match="churn"):
        validate_target(df)
    assert validate_target(df, require_target=False) is df


def test_validate_dataframe_rejects_duplicate_customer_ids():
    df = valid_frame()
    df.loc[1, "customer_id"] = df.loc[0, "customer_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_dataframe(df, require_target=True)


def test_validate_dataframe_rejects_non_dataframe_input():
    with pytest.raises(ValueError, match="DataFrame"):
        validate_dataframe([1, 2, 3])
