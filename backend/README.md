# SupplyPrescript — ML & Optimization Engine (Week 1)

**Developer 1 — ML & Optimization Engine MVP**

SupplyPrescript is a closed-loop prescriptive analytics system for supply-chain operations. This repository contains the intelligence layer responsible for predicting shipment disruptions, forecasting delay durations, evaluating operational risk levels, and serving real-time predictions via FastAPI.

---

## Architecture Overview

```text
+-------------------------------------------------------------+
| 1. Synthetic Data Generation (generate_data.py)            |
|    - 1,500 realistic shipment records                       |
|    - Causal factors (weather, reliability, congestion)      |
|    - Output: data/supply_chain_data.csv                     |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| 2. Preprocessing Pipeline (preprocess.py)                   |
|    - Categorical: OneHotEncoder(handle_unknown='ignore')    |
|    - Numerical: StandardScaler                              |
|    - Fit on train set, serialized to preprocessor.joblib    |
+------------------------------+------------------------------+
                               |
                +--------------+--------------+
                |                             |
                v                             v
+-------------------------------+ +-------------------------------+
| 3. Disruption Classifier      | | 4. Delay Regressor            |
|    (train_classifier.py)      | |    (train_regressor.py)       |
|    - Target: disrupted (0/1)  | |    - Target: delay_days (>=0) |
|    - Model: XGBClassifier     | |    - Model: XGBRegressor      |
|    - classifier.joblib        | |    - regressor.joblib         |
+---------------+---------------+ +---------------+---------------+
                |                                 |
                +----------------+----------------+
                                 |
                                 v
+-------------------------------------------------------------+
| 5. Prediction Service & Risk Engine (predict.py)            |
|    - Disruption Probability P(disruption)                   |
|    - Predicted Delay Duration (days)                        |
|    - Risk Categorization: LOW (<0.40), MEDIUM, HIGH (>0.70) |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| 6. FastAPI Web API (main.py + routes/prediction.py)         |
|    - GET  /health  -> Health status & model verification    |
|    - POST /predict -> Validated shipment inference endpoint |
+-------------------------------------------------------------+
```

---

## Directory Structure

```text
Supply Prescript/
├── data/
│   └── supply_chain_data.csv           # 1,500 synthetic shipment records
├── backend/
│   ├── main.py                         # FastAPI application entrypoint
│   ├── requirements.txt                # Production & development dependencies
│   ├── README.md                       # Developer setup & documentation
│   ├── ml/
│   │   ├── generate_data.py            # Causal synthetic dataset generator
│   │   ├── preprocess.py               # Preprocessing pipelines & feature extractors
│   │   ├── train_classifier.py         # XGBoost classifier training & evaluation
│   │   ├── train_regressor.py          # XGBoost regressor training & evaluation
│   │   ├── predict.py                  # Standalone prediction service & risk engine
│   │   └── model/
│   │       ├── classifier.joblib       # Serialized XGBoost classification model
│   │       ├── regressor.joblib        # Serialized XGBoost regression model
│   │       ├── preprocessor.joblib     # Serialized Scikit-learn ColumnTransformer
│   │       └── confusion_matrix.png    # Evaluation confusion matrix plot
│   ├── routes/
│   │   └── prediction.py               # /predict route with Pydantic validation
│   └── optimization/
│       └── README.md                   # Week 2 SciPy optimization engine design
├── tests/
│   ├── test_dataset.py                 # Dataset integrity & distribution tests
│   ├── test_ml.py                      # Preprocessing, model inference & risk tests
│   └── test_api.py                     # FastAPI endpoint & validation error tests
└── .gitignore
```

---

## Setup & Execution Guide

### 1. Environment Setup

Create and activate a virtual environment:

```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate on Windows (Command Prompt)
.venv\Scripts\activate.bat

# Activate on Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Generate the Dataset

Run the synthetic data generator to create `data/supply_chain_data.csv`:

```bash
python backend/ml/generate_data.py
```

*Example Output:*
```text
Generating synthetic supply chain dataset...

Dataset generated successfully.

Rows: 1500
Columns: 17

Disrupted shipments: 42.1%
Average delay: 8.4 days
Average shipping cost: $7,560

Saved to: .../data/supply_chain_data.csv
```

### 4. Train the Classification Model

Train the XGBoost classifier and evaluate on the test split:

```bash
python backend/ml/train_classifier.py
```

*Output:*
```text
===== SUPPLYPRESCRIPT CLASSIFICATION MODEL =====

Accuracy : 0.90
Precision: 0.90
Recall   : 0.86
F1 Score : 0.88
ROC-AUC  : 0.97

Confusion Matrix:
  TN: 162  FP: 12  
  FN: 18   TP: 108 

Saved classifier to: .../backend/ml/model/classifier.joblib
Saved preprocessor to: .../backend/ml/model/preprocessor.joblib
Saved confusion matrix plot to: .../backend/ml/model/confusion_matrix.png
```

### 5. Train the Regression Model

Train the XGBoost regressor for delay days estimation:

```bash
python backend/ml/train_regressor.py
```

*Output:*
```text
===== DELAY REGRESSION MODEL =====

MAE : 3.51 days
RMSE: 5.05 days
R^2 : 0.72

Saved regressor to: .../backend/ml/model/regressor.joblib
```

### 6. Run the FastAPI Server

Launch the FastAPI application using Uvicorn:

```bash
uvicorn backend.main:app --reload --port 8000
```

The interactive OpenAPI docs are available at: `http://127.0.0.1:8000/docs`

---

## API Documentation & Testing

### Health Check

**Endpoint:** `GET /health`

```bash
curl -X GET http://127.0.0.1:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "SupplyPrescript ML API"
}
```

---

### Disruption Prediction

**Endpoint:** `POST /predict`

**Sample Request:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "supplier_type": "Primary",
    "origin": "Shanghai",
    "destination": "Delhi",
    "shipping_mode": "Sea",
    "distance_km": 5800,
    "historical_lead_time": 21,
    "current_lead_time": 27,
    "supplier_reliability": 0.72,
    "inventory_level": 620,
    "demand": 850,
    "weather_risk": 0.80,
    "capacity_utilization": 0.91,
    "shipping_cost": 7800
  }'
```

**Sample Response:**
```json
{
  "disruption_probability": 1.0,
  "predicted_delay_days": 27.0,
  "risk_level": "HIGH"
}
```

---

### Low-Risk Sample Request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "supplier_type": "Primary",
    "origin": "Shanghai",
    "destination": "Tokyo",
    "shipping_mode": "Air",
    "distance_km": 1500,
    "historical_lead_time": 3,
    "current_lead_time": 3,
    "supplier_reliability": 0.99,
    "inventory_level": 1800,
    "demand": 400,
    "weather_risk": 0.02,
    "capacity_utilization": 0.50,
    "shipping_cost": 4000
  }'
```

**Response:**
```json
{
  "disruption_probability": 0.0,
  "predicted_delay_days": 0.0,
  "risk_level": "LOW"
}
```

---

## Running the Automated Test Suite

Execute the full pytest suite:

```bash
python -m pytest tests/ -v
```

*Results:*
- `tests/test_dataset.py`: 6 tests passing (data generation, column integrity, ranges, target balance)
- `tests/test_ml.py`: 5 tests passing (preprocessing pipeline, risk thresholds, model inference, edge cases)
- `tests/test_api.py`: 6 tests passing (`/health`, `/predict`, schema validations, bad payload rejections)
- **Total: 17 passed**

---

## Model Evaluation Summary

| Model | Metric | Value | Target Context |
| :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | Accuracy | **90%** | Stratified test split ($N=300$) |
| | Precision | **90%** | High certainty on predicted disruptions |
| | Recall | **86%** | Low false-negative rate on critical delays |
| | F1-Score | **0.88** | Balanced harmonic performance |
| | ROC-AUC | **0.97** | Strong discrimination across risk thresholds |
| **XGBoost Regressor** | MAE | **3.51 days** | Mean absolute error across all transit modes |
| | RMSE | **5.05 days** | Root mean square error |
| | $R^2$ Score | **0.72** | Substantial variance explained by causal features |

---

## Future Week 2 Optimization Plan

In Week 2, the predictive outputs ($P(\text{disruption})$ and $\hat{D}$) will feed into the **SciPy Prescriptive Optimization Engine** documented in [`backend/optimization/README.md`](optimization/README.md).

The optimizer will evaluate three mitigation alternatives:
1. **Option A (Air Freight):** Rapid transit, minimal delay, higher freight cost.
2. **Option B (Secondary Supplier):** High supplier reliability, moderate delay, 10% max supplier premium.
3. **Option C (Delay Product Launch):** Zero expedited transit cost, absorbed business delay.

Subject to hard operational constraints:
- **Maximum Budget:** $\$20,000$
- **Minimum Inventory Buffer:** $500\text{ units}$
- **Maximum Delay:** $14\text{ days}$
- **Supplier Capacity:** Limited
- **Max Secondary Supplier Premium:** $10\%$
