"""
Preprocessing Pipeline for SupplyPrescript ML Models.

Provides modular and reusable transformers and feature split helpers
ensuring zero data leakage and consistent inference behavior.
"""

from typing import List, Tuple, Union
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Feature definition constants
CATEGORICAL_FEATURES: List[str] = [
    "supplier_type",
    "origin",
    "destination",
    "shipping_mode"
]

NUMERICAL_FEATURES: List[str] = [
    "distance_km",
    "historical_lead_time",
    "current_lead_time",
    "supplier_reliability",
    "inventory_level",
    "demand",
    "weather_risk",
    "capacity_utilization",
    "shipping_cost"
]

ALL_FEATURE_COLUMNS: List[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

EXCLUDED_COLUMNS: List[str] = [
    "shipment_id",
    "supplier_id",
    "delay_days",
    "disrupted"
]


def build_preprocessor() -> ColumnTransformer:
    """
    Construct a scikit-learn ColumnTransformer for feature encoding and scaling.

    Returns
    -------
    ColumnTransformer
        Transformer with OneHotEncoder for categorical and StandardScaler for numerical.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                NUMERICAL_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )
    return preprocessor


def extract_features_and_targets(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Extract feature matrix and target series from a raw supply-chain DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset containing all shipment columns.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, pd.Series]
        X (features), y_classification (disrupted), y_regression (delay_days).
    """
    # Ensure all required features are present
    missing_feats = [col for col in ALL_FEATURE_COLUMNS if col not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing required feature columns: {missing_feats}")

    X = df[ALL_FEATURE_COLUMNS].copy()

    # Fill any missing values if present (imputation safety)
    for col in NUMERICAL_FEATURES:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())
    for col in CATEGORICAL_FEATURES:
        if X[col].isnull().any():
            X[col] = X[col].fillna("Unknown")

    y_class = df["disrupted"].copy() if "disrupted" in df.columns else None
    y_reg = df["delay_days"].copy() if "delay_days" in df.columns else None

    return X, y_class, y_reg


def prepare_inference_input(
    data: Union[dict, pd.DataFrame]
) -> pd.DataFrame:
    """
    Convert a single dictionary or DataFrame into standard DataFrame with all feature columns.

    Parameters
    ----------
    data : Union[dict, pd.DataFrame]
        Input shipment features.

    Returns
    -------
    pd.DataFrame
        Formatted DataFrame ready for preprocessor transformation.
    """
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError(f"Expected dict or pd.DataFrame, got {type(data)}")

    # Ensure all feature columns exist, filling defaults if needed
    for col in ALL_FEATURE_COLUMNS:
        if col not in df.columns:
            if col in NUMERICAL_FEATURES:
                df[col] = 0.0
            else:
                df[col] = "Unknown"

    return df[ALL_FEATURE_COLUMNS]
