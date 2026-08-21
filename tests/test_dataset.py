"""
Tests for Synthetic Supply Chain Dataset Generation and Integrity.
"""

from pathlib import Path
import pandas as pd
import pytest

from backend.ml.generate_data import generate_supply_chain_data

DATA_FILE_PATH = Path("data/supply_chain_data.csv")

EXPECTED_COLUMNS = [
    "shipment_id",
    "supplier_id",
    "supplier_type",
    "origin",
    "destination",
    "shipping_mode",
    "distance_km",
    "historical_lead_time",
    "current_lead_time",
    "supplier_reliability",
    "inventory_level",
    "demand",
    "weather_risk",
    "capacity_utilization",
    "shipping_cost",
    "delay_days",
    "disrupted"
]


def test_dataset_file_exists():
    """Verify that the dataset CSV file exists on disk."""
    assert DATA_FILE_PATH.exists(), f"Dataset file {DATA_FILE_PATH} does not exist."


def test_dataset_row_and_column_counts():
    """Verify dataset contains at least 1,000 rows and correct columns."""
    df = pd.read_csv(DATA_FILE_PATH)
    assert len(df) >= 1000, f"Expected >= 1000 records, found {len(df)}"
    assert set(EXPECTED_COLUMNS).issubset(set(df.columns)), (
        f"Missing columns: {set(EXPECTED_COLUMNS) - set(df.columns)}"
    )


def test_dataset_no_unexpected_nulls():
    """Ensure essential operational features contain no NaN values."""
    df = pd.read_csv(DATA_FILE_PATH)
    assert not df[EXPECTED_COLUMNS].isnull().any().any(), "Dataset contains null/NaN values."


def test_target_value_bounds():
    """Validate that target variables obey realistic operational constraints."""
    df = pd.read_csv(DATA_FILE_PATH)

    # Classification target: only 0 or 1
    unique_disrupted = set(df["disrupted"].unique())
    assert unique_disrupted.issubset({0, 1}), f"Invalid disruption values: {unique_disrupted}"

    # Regression target: delay_days >= 0
    assert (df["delay_days"] >= 0).all(), "Negative delay_days found."

    # Range checks on bounded indicators
    assert (df["supplier_reliability"] >= 0.0).all() and (df["supplier_reliability"] <= 1.0).all()
    assert (df["weather_risk"] >= 0.0).all() and (df["weather_risk"] <= 1.0).all()
    assert (df["capacity_utilization"] >= 0.0).all() and (df["capacity_utilization"] <= 1.0).all()
    assert (df["distance_km"] > 0).all()
    assert (df["shipping_cost"] >= 0).all()


def test_disruption_balance():
    """Verify classification target is not extremely imbalanced (between 25% and 60%)."""
    df = pd.read_csv(DATA_FILE_PATH)
    disruption_rate = df["disrupted"].mean()
    assert 0.25 <= disruption_rate <= 0.60, f"Disruption rate {disruption_rate:.2%} is out of balanced bounds."


def test_generator_reproducibility():
    """Verify dataset generation is strictly reproducible given the same random seed."""
    df1 = generate_supply_chain_data(num_records=50, random_seed=99)
    df2 = generate_supply_chain_data(num_records=50, random_seed=99)
    pd.testing.assert_frame_equal(df1, df2)
