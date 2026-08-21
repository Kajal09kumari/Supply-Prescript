"""
SupplyPrescript FastAPI Application Entrypoint.

Provides the core HTTP interface for the ML prediction engine,
health verification, and OpenAPI documentation.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.ml.predict import get_prediction_service
from backend.routes.prediction import router as prediction_router

app = FastAPI(
    title="SupplyPrescript ML & Optimization API",
    description="Intelligent supply-chain disruption prediction and prescriptive analytics engine.",
    version="1.0.0"
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service: str


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check endpoint"
)
async def health_check() -> HealthResponse:
    """
    Verify API health and ensure that machine learning artifacts are loaded.
    """
    try:
        service = get_prediction_service()
        if not service.is_ready:
            raise RuntimeError("ML models not fully initialized.")
        return HealthResponse(
            status="healthy",
            service="SupplyPrescript ML API"
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service Unhealthy: {str(exc)}"
        )


# Register API routers
app.include_router(prediction_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
