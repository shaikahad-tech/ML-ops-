"""Shared preprocessing pipeline for training and serving."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlops.config import Config

NUMERIC_FEATURES: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "num_products",
]
CATEGORICAL_FEATURES: list[str] = [
    "contract_type",
    "internet_service",
    "payment_method",
]
TARGET = "churn"


def build_preprocessor() -> ColumnTransformer:
    """Impute, scale, and encode features without train/serve skew."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model(cfg: Config) -> Pipeline:
    """Build the complete preprocessing and estimator pipeline."""
    model_cfg = cfg.model
    estimator = RandomForestClassifier(
        n_estimators=model_cfg.n_estimators,
        max_depth=model_cfg.max_depth,
        min_samples_split=model_cfg.min_samples_split,
        min_samples_leaf=model_cfg.min_samples_leaf,
        random_state=model_cfg.random_state,
        class_weight=model_cfg.class_weight,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features/target and normalize missing values for imputers."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].where(X[column].notna(), np.nan)
    y = df[TARGET].copy()
    return X, y
