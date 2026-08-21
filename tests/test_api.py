"""
Integration Tests for FastAPI /health and /predict Endpoints.
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


@pytest.fixture
def valid_payload():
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


def test_health_endpoint():
    """Test GET /health returns 200 OK and expected structure."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "SupplyPrescript ML API"


def test_predict_endpoint_valid_request(valid_payload):
    """Test POST /predict with a valid payload returns 200 and ML prediction."""
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    data = response.json()

    assert "disruption_probability" in data
    assert "predicted_delay_days" in data
    assert "risk_level" in data

    assert isinstance(data["disruption_probability"], float)
    assert 0.0 <= data["disruption_probability"] <= 1.0
    assert isinstance(data["predicted_delay_days"], float)
    assert data["predicted_delay_days"] >= 0.0
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]


def test_predict_endpoint_invalid_reliability(valid_payload):
    """Test supplier_reliability > 1.0 is rejected with 422 Unprocessable Entity."""
    invalid = valid_payload.copy()
    invalid["supplier_reliability"] = 1.5
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_predict_endpoint_negative_distance(valid_payload):
    """Test distance_km <= 0 is rejected with 422."""
    invalid = valid_payload.copy()
    invalid["distance_km"] = -100.0
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_predict_endpoint_negative_weather_risk(valid_payload):
    """Test weather_risk < 0 is rejected with 422."""
    invalid = valid_payload.copy()
    invalid["weather_risk"] = -0.1
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_predict_endpoint_empty_fields(valid_payload):
    """Test missing required field is rejected with 422."""
    invalid = valid_payload.copy()
    del invalid["origin"]
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
