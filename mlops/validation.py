"""Reusable data-contract checks for generated and external datasets.

The checks in this module deliberately allow missing feature values: the
preprocessing pipeline imputes them before scaling or encoding.  Schema,
range, categorical, and target violations are reported as ``ValueError`` with
the offending column in the message so callers do not have to interpret a
scikit-learn error.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from mlops.data.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

CATEGORICAL_VALUES: dict[str, set[str]] = {
    "contract_type": {"Month-to-month", "One year", "Two year"},
    "internet_service": {"DSL", "Fiber optic", "No"},
    "payment_method": {"Electronic check", "Mailed check", "Bank transfer", "Credit card"},
}

# These bounds mirror the serving API.  Generation additionally keeps charge
# values strictly positive; zero remains valid here for API compatibility.
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "tenure_months": (0, 72),
    "monthly_charges": (0, 500),
    "total_charges": (0, 20000),
    "num_support_calls": (0, 50),
    "num_products": (1, 20),
}

# Descriptive aliases make the contract convenient to consume from other
# modules without duplicating the definitions.
FEATURE_RANGES = NUMERIC_RANGES
VALID_CATEGORICAL_VALUES = CATEGORICAL_VALUES
REQUIRED_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _require_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Expected a pandas DataFrame")
    return df


def validate_schema(
    df: pd.DataFrame,
    required_columns: Iterable[str] | None = None,
    require_target: bool = False,
) -> pd.DataFrame:
    """Validate required columns and return ``df`` for chaining.

    By default all model features are required.  The target is optional unless
    ``require_target`` is true or it is explicitly included in
    ``required_columns``.  Extra columns such as ``customer_id`` are allowed.
    """
    _require_dataframe(df)
    if len(df.columns) != len(set(df.columns)):
        duplicates = sorted({str(column) for column in df.columns[df.columns.duplicated()]})
        raise ValueError(f"Duplicate column(s): {', '.join(duplicates)}")

    if required_columns is None:
        required = list(REQUIRED_FEATURE_COLUMNS)
    elif isinstance(required_columns, str):
        required = [required_columns]
    else:
        required = list(required_columns)
    if require_target and TARGET not in required:
        required.append(TARGET)

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    return df


def validate_ranges(
    df: pd.DataFrame,
    ranges: Mapping[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Validate numeric values against inclusive ``(lower, upper)`` bounds.

    Columns not present in a standalone range check are skipped; full schema
    validation is handled by :func:`validate_schema`.  Non-numeric non-null
    values and values outside the bounds are errors, while nulls are left for
    the imputers.
    """
    _require_dataframe(df)
    bounds = NUMERIC_RANGES if ranges is None else ranges
    for column, (lower, upper) in bounds.items():
        if column not in df.columns:
            continue
        values = df[column]
        numeric = pd.to_numeric(values, errors="coerce")
        invalid = values.notna() & numeric.isna()
        if invalid.any():
            raise ValueError(f"{column} contains non-numeric values")
        if lower > upper:
            raise ValueError(f"Invalid range configured for {column}")
        outside = numeric.notna() & ((numeric < lower) | (numeric > upper))
        if outside.any():
            raise ValueError(f"{column} contains values outside [{lower}, {upper}]")
    return df


def validate_categorical(
    df: pd.DataFrame,
    allowed_values: Mapping[str, Iterable[Any]] | None = None,
) -> pd.DataFrame:
    """Validate known categorical values, allowing nulls for imputation."""
    _require_dataframe(df)
    allowed = CATEGORICAL_VALUES if allowed_values is None else allowed_values
    for column, valid_values in allowed.items():
        if column not in df.columns:
            continue
        valid = set(valid_values)
        values = df[column].dropna().unique()
        unknown = [value for value in values if value not in valid]
        if unknown:
            unknown = sorted(unknown, key=str)
            raise ValueError(f"{column} contains unknown value(s): {unknown}")
    return df


def validate_target(data: pd.DataFrame | pd.Series, require_target: bool = True):
    """Validate a binary churn target in a DataFrame or Series.

    The original input is returned for convenient chaining.  If ``data`` is a
    DataFrame without a target and ``require_target`` is false, it is returned
    unchanged.
    """
    if isinstance(data, pd.DataFrame):
        if TARGET not in data.columns:
            if require_target:
                raise ValueError(f"Missing required column(s): {TARGET}")
            return data
        target = data[TARGET]
        if isinstance(target, pd.DataFrame):
            raise ValueError(f"Duplicate target column: {TARGET}")
    elif isinstance(data, pd.Series):
        target = data
    else:
        raise ValueError("Expected a pandas DataFrame or Series")

    if target.empty:
        raise ValueError("churn target must not be empty")
    if target.isna().any():
        raise ValueError("churn target contains missing values")
    if not target.isin([0, 1]).all():
        raise ValueError("churn target must contain only 0 and 1")
    return data


def validate_dataframe(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Run the complete reusable schema/range/target validation contract."""
    validate_schema(df, require_target=require_target)
    validate_ranges(df)
    validate_categorical(df)
    if require_target or TARGET in df.columns:
        validate_target(df)

    if "customer_id" in df.columns:
        if df["customer_id"].isna().any():
            raise ValueError("customer_id contains missing values")
        if not df["customer_id"].is_unique:
            raise ValueError("customer_id values must be unique")
    return df


# Backwards-friendly, descriptive spellings for external callers.
validate_data = validate_dataframe
validate_customer_data = validate_dataframe
validate_numeric_ranges = validate_ranges
validate_categorical_values = validate_categorical
validate_churn_target = validate_target


def validate_split_pair(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Reject train/test overlap that would invalidate evaluation metrics."""
    if "customer_id" in train_df and "customer_id" in test_df:
        overlap = set(train_df["customer_id"].dropna()) & set(test_df["customer_id"].dropna())
        if overlap:
            raise ValueError(f"Train and test customer_id values overlap: {sorted(overlap)[:5]}")


def feature_contract() -> dict[str, Any]:
    """Return a serializable description of the API/data contract."""
    return {
        "numeric": dict(NUMERIC_RANGES),
        "categorical": {key: sorted(value) for key, value in CATEGORICAL_VALUES.items()},
        "target": TARGET,
    }
