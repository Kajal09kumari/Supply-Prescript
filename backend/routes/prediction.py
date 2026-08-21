"""
FastAPI Routes for Disruption Prediction and Risk Analytics.

Provides the /predict endpoint for real-time inference using
trained XGBoost classification and regression models.
"""

from typing import Literal, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from backend.ml.predict import get_prediction_service

router = APIRouter(tags=["Prediction"])


class ShipmentInput(BaseModel):
    """
    Validation schema for incoming shipment prediction requests.
    Enforces operational bounds and data types.
    """
    supplier_type: str = Field(
        ...,
        description="Type of supplier (e.g. Primary, Secondary, Tertiary)",
        examples=["Primary"]
    )
    origin: str = Field(
        ...,
        description="Origin shipping port or hub",
        examples=["Shanghai"]
    )
    destination: str = Field(
        ...,
        description="Destination city or warehouse",
        examples=["Delhi"]
    )
    shipping_mode: str = Field(
        ...,
        description="Logistics mode (Sea, Air, Road, Rail)",
        examples=["Sea"]
    )
    distance_km: float = Field(
        ...,
        gt=0.0,
        description="Transit distance in kilometers (> 0)",
        examples=[5800.0]
    )
    historical_lead_time: float = Field(
        ...,
        gt=0.0,
        description="Standard historical lead time in days (> 0)",
        examples=[21.0]
    )
    current_lead_time: float = Field(
        ...,
        gt=0.0,
        description="Expected current lead time in days (> 0)",
        examples=[27.0]
    )
    supplier_reliability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Supplier historical on-time reliability score (0.0 - 1.0)",
        examples=[0.72]
    )
    inventory_level: float = Field(
        ...,
        ge=0.0,
        description="Current on-hand inventory units (>= 0)",
        examples=[620.0]
    )
    demand: float = Field(
        ...,
        ge=0.0,
        description="Anticipated demand units (>= 0)",
        examples=[850.0]
    )
    weather_risk: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weather disruption severity index (0.0 - 1.0)",
        examples=[0.80]
    )
    capacity_utilization: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Route/port capacity utilization ratio (0.0 - 1.0)",
        examples=[0.91]
    )
    shipping_cost: float = Field(
        ...,
        ge=0.0,
        description="Base shipping cost in USD (>= 0)",
        examples=[7800.0]
    )

    @field_validator("supplier_type", "origin", "destination", "shipping_mode")
    @classmethod
    def validate_non_empty_string(cls, v: str, info) -> str:
        if not v or not v.strip():
            raise ValueError(f"{info.field_name} must not be empty.")
        return v.strip()


class PredictionResponse(BaseModel):
    """
    Response schema for shipment disruption prediction.
    """
    disruption_probability: float = Field(
        ...,
        description="Estimated probability of disruption (0.0 to 1.0)",
        examples=[0.87]
    )
    predicted_delay_days: float = Field(
        ...,
        description="Expected delay duration in days",
        examples=[13.6]
    )
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ...,
        description="Categorical risk rating",
        examples=["HIGH"]
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict shipment disruption and expected delay"
)
async def predict_shipment(payload: ShipmentInput) -> PredictionResponse:
    """
    Accepts validated shipment parameters, processes features through the saved
    preprocessor, and executes trained XGBoost models to determine disruption risk.
    """
    try:
        service = get_prediction_service()
        input_data = payload.model_dump()
        raw_result = service.predict(input_data)

        # Format presentation rounding for API response
        return PredictionResponse(
            disruption_probability=round(float(raw_result["disruption_probability"]), 2),
            predicted_delay_days=round(float(raw_result["predicted_delay_days"]), 1),
            risk_level=raw_result["risk_level"]
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(exc)}"
        )
