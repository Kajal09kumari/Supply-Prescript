"""
Unit Tests for Preprocessing, ML Models, and Prediction Service.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from backend.ml.predict import PredictionService, get_prediction_service, get_risk_level
from backend.ml.preprocess import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    build_preprocessor,
    prepare_inference_input,
)


@pytest.fixture
def sample_shipment_dict():
    return {
        "supplier_type": "Primary",
        "origin": "Shanghai",
        "destination": "Delhi",
        "shipping_mode": "Sea",
        "distance_km": 5800.0,
        "historical_lead_time": 21.0,
        "current_lead_time": 27.0,
        "supplier_reliability": 0.72,
        "inventory_level": 620.0,
        "demand": 850.0,
        "weather_risk": 0.80,
        "capacity_utilization": 0.91,
        "shipping_cost": 7800.0
    }


def test_preprocessor_pipeline(sample_shipment_dict):
    """Test preprocessing transformation shapes and handling of unknown categories."""
    preprocessor = build_preprocessor()
    input_df = prepare_inference_input(sample_shipment_dict)

    # Fit on sample DataFrame
    transformed = preprocessor.fit_transform(input_df)
    assert isinstance(transformed, np.ndarray)
    assert transformed.shape[0] == 1
    assert transformed.shape[1] >= len(NUMERICAL_FEATURES)

    # Test unknown category handling
    unknown_sample = sample_shipment_dict.copy()
    unknown_sample["origin"] = "NonExistentCity"
    unknown_df = prepare_inference_input(unknown_sample)
    transformed_unknown = preprocessor.transform(unknown_df)
    assert transformed_unknown.shape == transformed.shape


def test_risk_level_thresholds():
    """Test configurable risk level thresholding logic."""
    # Default thresholds: < 0.40 LOW, 0.40-0.70 MEDIUM, > 0.70 HIGH
    assert get_risk_level(0.10) == "LOW"
    assert get_risk_level(0.399) == "LOW"
    assert get_risk_level(0.40) == "MEDIUM"
    assert get_risk_level(0.55) == "MEDIUM"
    assert get_risk_level(0.70) == "MEDIUM"
    assert get_risk_level(0.701) == "HIGH"
    assert get_risk_level(0.95) == "HIGH"

    # Custom thresholds
    assert get_risk_level(0.30, low_threshold=0.20, high_threshold=0.50) == "MEDIUM"
    assert get_risk_level(0.15, low_threshold=0.20, high_threshold=0.50) == "LOW"
    assert get_risk_level(0.55, low_threshold=0.20, high_threshold=0.50) == "HIGH"


def test_saved_model_artifacts_exist():
    """Verify all required joblib model files exist."""
    model_dir = Path("backend/ml/model")
    assert (model_dir / "classifier.joblib").exists(), "classifier.joblib missing"
    assert (model_dir / "regressor.joblib").exists(), "regressor.joblib missing"
    assert (model_dir / "preprocessor.joblib").exists(), "preprocessor.joblib missing"


def test_prediction_service_inference(sample_shipment_dict):
    """Verify PredictionService end-to-end output structure and validity."""
    service = PredictionService()
    result = service.predict(sample_shipment_dict)

    assert isinstance(result, dict)
    assert "disruption_probability" in result
    assert "predicted_delay_days" in result
    assert "risk_level" in result

    prob = result["disruption_probability"]
    delay = result["predicted_delay_days"]
    risk = result["risk_level"]

    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0
    assert isinstance(delay, float)
    assert delay >= 0.0
    assert risk in ["LOW", "MEDIUM", "HIGH"]


def test_prediction_service_low_risk_case():
    """Verify a high-performing shipment gets low disruption probability."""
    service = get_prediction_service()
    low_risk_shipment = {
        "supplier_type": "Primary",
        "origin": "Shanghai",
        "destination": "Tokyo",
        "shipping_mode": "Air",
        "distance_km": 1500.0,
        "historical_lead_time": 3.0,
        "current_lead_time": 3.0,
        "supplier_reliability": 0.99,
        "inventory_level": 1800.0,
        "demand": 400.0,
        "weather_risk": 0.02,
        "capacity_utilization": 0.50,
        "shipping_cost": 4000.0
    }
    result = service.predict(low_risk_shipment)
    assert result["disruption_probability"] < 0.40
    assert result["risk_level"] == "LOW"
    assert result["predicted_delay_days"] < 3.0
