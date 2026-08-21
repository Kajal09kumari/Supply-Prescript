import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Ensure project root is in sys.path for direct script execution
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import numpy as np
import pandas as pd

from backend.ml.preprocess import prepare_inference_input

# Default risk categorization thresholds
DEFAULT_LOW_THRESHOLD: float = 0.40
DEFAULT_HIGH_THRESHOLD: float = 0.70


def get_risk_level(
    probability: float,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD
) -> str:
    """
    Convert a disruption probability into a categorical risk level.

    Parameters
    ----------
    probability : float
        Disruption probability between 0.0 and 1.0.
    low_threshold : float
        Upper bound for LOW risk (default: 0.40).
    high_threshold : float
        Upper bound for MEDIUM risk (default: 0.70).

    Returns
    -------
    str
        'LOW', 'MEDIUM', or 'HIGH'.
    """
    if probability < low_threshold:
        return "LOW"
    elif probability <= high_threshold:
        return "MEDIUM"
    else:
        return "HIGH"


class PredictionService:
    """
    Service responsible for loading saved artifacts and making inference.
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        low_threshold: float = DEFAULT_LOW_THRESHOLD,
        high_threshold: float = DEFAULT_HIGH_THRESHOLD
    ):
        if model_dir is None:
            # Default to backend/ml/model relative to this file
            self.model_dir = Path(__file__).resolve().parent / "model"
        else:
            self.model_dir = Path(model_dir)

        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.classifier = None
        self.regressor = None
        self.preprocessor = None
        self._load_models()

    def _load_models(self) -> None:
        """Load joblib models and preprocessor from disk."""
        classifier_path = self.model_dir / "classifier.joblib"
        regressor_path = self.model_dir / "regressor.joblib"
        preprocessor_path = self.model_dir / "preprocessor.joblib"

        if not (classifier_path.exists() and regressor_path.exists() and preprocessor_path.exists()):
            raise FileNotFoundError(
                f"Missing model artifacts in {self.model_dir.resolve()}. "
                "Ensure train_classifier.py and train_regressor.py have been executed."
            )

        self.classifier = joblib.load(classifier_path)
        self.regressor = joblib.load(regressor_path)
        self.preprocessor = joblib.load(preprocessor_path)

    @property
    def is_ready(self) -> bool:
        """Check if all models and transformers are loaded and ready."""
        return (
            self.classifier is not None
            and self.regressor is not None
            and self.preprocessor is not None
        )

    def predict(
        self,
        shipment_data: Union[Dict[str, Any], pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Compute disruption probability, delay prediction, and risk level.

        Parameters
        ----------
        shipment_data : Union[Dict[str, Any], pd.DataFrame]
            Shipment attribute dictionary or DataFrame.

        Returns
        -------
        Dict[str, Any]
            {
                "disruption_probability": float,
                "predicted_delay_days": float,
                "risk_level": str
            }
        """
        if not self.is_ready:
            raise RuntimeError("PredictionService models are not loaded.")

        # 1. Format input DataFrame
        input_df = prepare_inference_input(shipment_data)

        # 2. Apply preprocessing
        transformed_features = self.preprocessor.transform(input_df)

        # 3. Predict disruption probability
        probabilities = self.classifier.predict_proba(transformed_features)
        # Class 1 is disruption
        disruption_prob = float(probabilities[0, 1])

        # 4. Predict expected delay
        raw_delay = self.regressor.predict(transformed_features)
        predicted_delay = float(max(0.0, raw_delay[0]))

        # 5. Determine risk level
        risk_level = get_risk_level(
            disruption_prob,
            low_threshold=self.low_threshold,
            high_threshold=self.high_threshold
        )

        return {
            "disruption_probability": disruption_prob,
            "predicted_delay_days": predicted_delay,
            "risk_level": risk_level
        }


# Global singleton instance for easy import in API routes
_global_service: Optional[PredictionService] = None


def get_prediction_service() -> PredictionService:
    """Retrieve or initialize the global prediction service instance."""
    global _global_service
    if _global_service is None or not _global_service.is_ready:
        _global_service = PredictionService()
    return _global_service
