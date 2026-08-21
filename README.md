# SupplyPrescript

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-EB5424.svg)](https://xgboost.readthedocs.io/)
[![Tests](https://img.shields.io/badge/pytest-17%20passed-brightgreen.svg)](https://pytest.org/)

**SupplyPrescript** is a closed-loop prescriptive analytics platform for supply-chain operations.

The end-to-end vision links:
$$\text{Historical Supply Chain Data} \longrightarrow \text{Predict Delay} \longrightarrow \text{Optimize Actions} \longrightarrow \text{Recommend Alternatives} \longrightarrow \text{Execute Decision} \longrightarrow \text{Learn}$$

---

## Week 1: ML & Optimization Engine MVP

This repository contains the intelligence layer (Person 1 / Week 1 responsibilities):

1. **Synthetic Supply-Chain Dataset (`data/supply_chain_data.csv`)**:
   1,500 realistic shipment records with operational relationships (supplier reliability, weather risk, capacity utilization, lead-time drift, shipping modes).
2. **Modular Data Preprocessing (`backend/ml/preprocess.py`)**:
   `ColumnTransformer` with `StandardScaler` and `OneHotEncoder(handle_unknown='ignore')` preventing data leakage.
3. **XGBoost Disruption Classifier (`backend/ml/train_classifier.py`)**:
   Predicts shipment disruption probability with **90% Accuracy**, **90% Precision**, **86% Recall**, and **0.97 ROC-AUC**.
4. **XGBoost Delay Regressor (`backend/ml/train_regressor.py`)**:
   Predicts expected delay days with **3.51 days MAE** and **0.72 $R^2$**.
5. **Prediction Service & Risk Categorization (`backend/ml/predict.py`)**:
   Framework-agnostic inference engine mapping disruption probabilities into `LOW` (<0.40), `MEDIUM` (0.40–0.70), and `HIGH` (>0.70) risk ratings.
6. **FastAPI Web Application (`backend/main.py`)**:
   Production-ready API with Pydantic validation:
   - `GET /health`: Health status and ML model verification.
   - `POST /predict`: Real-time shipment inference endpoint.
7. **Week 2 Optimization Engine Design (`backend/optimization/README.md`)**:
   Complete mathematical formulation, prescriptive option matrix (Option A: Air Freight, Option B: Secondary Supplier, Option C: Delay Product Launch), and hard constraints ($Budget \le \$20k$, $Inventory \ge 500$, $Delay \le 14d$).
8. **Automated Test Suite (`tests/`)**:
   17 unit and integration tests passing.

---

## Quickstart

### 1. Setup Virtual Environment
```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r backend/requirements.txt
```

### 2. Generate Dataset & Train Models
```bash
# Generate 1,500 synthetic records
python backend/ml/generate_data.py

# Train disruption classifier
python backend/ml/train_classifier.py

# Train delay regressor
python backend/ml/train_regressor.py
```

### 3. Run Automated Tests
```bash
python -m pytest tests/ -v
```

### 4. Start the FastAPI Server
```bash
uvicorn backend.main:app --reload --port 8000
```
Interactive API docs available at `http://127.0.0.1:8000/docs`.

---

## API Usage Example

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

**Response:**
```json
{
  "disruption_probability": 1.0,
  "predicted_delay_days": 27.0,
  "risk_level": "HIGH"
}
```

---

## Repository Structure

```text
Supply Prescript/
├── data/
│   └── supply_chain_data.csv           # 1,500 synthetic shipment records
├── backend/
│   ├── main.py                         # FastAPI application entrypoint
│   ├── requirements.txt                # Project dependencies
│   ├── README.md                       # Backend technical documentation
│   ├── ml/
│   │   ├── generate_data.py            # Causal dataset generator
│   │   ├── preprocess.py               # Preprocessing pipelines
│   │   ├── train_classifier.py         # XGBoost classifier training & evaluation
│   │   ├── train_regressor.py          # XGBoost regressor training & evaluation
│   │   ├── predict.py                  # Standalone prediction service & risk engine
│   │   └── model/                      # Serialized models & evaluation plots
│   ├── routes/
│   │   └── prediction.py               # /predict API endpoint
│   └── optimization/
│       └── README.md                   # Week 2 SciPy optimization engine design
├── tests/
│   ├── test_dataset.py                 # Dataset integrity tests
│   ├── test_ml.py                      # Preprocessing & inference tests
│   └── test_api.py                     # API route & validation tests
└── README.md
```
