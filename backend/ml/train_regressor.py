import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from backend.ml.preprocess import build_preprocessor, extract_features_and_targets


def train_regressor(
    data_path: str = "data/supply_chain_data.csv",
    model_dir: str = "backend/ml/model",
    random_seed: int = 42
):
    """
    Train and evaluate the XGBoost regression model, saving the regressor artifact.
    """
    # 1. Load Data
    data_file = Path(data_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset not found at {data_file.resolve()}. Run generate_data.py first.")

    df = pd.read_csv(data_file)
    X, _, y_reg = extract_features_and_targets(df)

    if y_reg is None:
        raise ValueError("Target column 'delay_days' not found in dataset.")

    # 2. Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_reg,
        test_size=0.20,
        random_state=random_seed
    )

    # 3. Load or Fit Preprocessing Pipeline
    save_path = Path(model_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    preprocessor_path = save_path / "preprocessor.joblib"

    if preprocessor_path.exists():
        preprocessor = joblib.load(preprocessor_path)
        X_train_transformed = preprocessor.transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)
    else:
        preprocessor = build_preprocessor()
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)
        joblib.dump(preprocessor, preprocessor_path)

    # 4. Train XGBoost Regressor
    model = XGBRegressor(
        n_estimators=140,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_seed
    )
    model.fit(X_train_transformed, y_train)

    # 5. Model Evaluation
    y_pred = model.predict(X_test_transformed)
    # Predicted delay days cannot be negative
    y_pred = np.maximum(0.0, y_pred)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # 6. Print Report
    print("\n===== DELAY REGRESSION MODEL =====\n")
    print(f"MAE : {mae:.2f} days")
    print(f"RMSE: {rmse:.2f} days")
    print(f"R^2 : {r2:.2f}")

    # 7. Save Artifact
    regressor_path = save_path / "regressor.joblib"
    joblib.dump(model, regressor_path)
    print(f"\nSaved regressor to: {regressor_path.resolve()}")

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }


if __name__ == "__main__":
    train_regressor()
