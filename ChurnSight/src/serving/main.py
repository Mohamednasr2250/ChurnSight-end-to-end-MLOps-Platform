from dotenv import load_dotenv
load_dotenv()

import os
import time
import joblib
import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from typing import Optional, List
from prometheus_client import Counter, Histogram, generate_latest

# ── App ────────────────────────────────────────────────────
app = FastAPI(
    title="ChurnSight — Churn Prediction API",
    description="MLOps pipeline serving churn predictions"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus ─────────────────────────────────────────────
REQUEST_COUNT   = Counter("api_requests_total",            "Total requests",    ["endpoint"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Request latency",   ["endpoint"])
PREDICTIONS     = Counter("predictions_total",             "Predictions",       ["risk_level"])
HIGH_RISK       = Counter("high_risk_customers_total",     "High risk customers")
MODEL_ERRORS    = Counter("model_errors_total",            "Model errors")

# ── MLflow ─────────────────────────────────────────────────
mlflow.set_tracking_uri(
    os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
)
mlflow.set_experiment("churnsight")

# ── Load model ─────────────────────────────────────────────
MODEL_PATH    = os.environ.get("MODEL_PATH",    "models/best_model.pkl")
FEATURES_PATH = os.environ.get("FEATURES_PATH", "models/feature_names.pkl")

try:
    model         = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    print(f"✅ Model loaded: {type(model).__name__}")
    print(f"✅ Features: {len(feature_names)}")
except Exception as e:
    model         = None
    feature_names = []
    print(f"⚠️  No model: {e}")
    print("   Run: python run_pipeline.py")


# ── Schemas ────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    tenure:              int   = Field(..., ge=0)
    MonthlyCharges:      float = Field(..., gt=0)
    TotalCharges:        float = Field(..., ge=0)
    gender:              int   = Field(..., ge=0, le=1)
    Partner:             int   = Field(..., ge=0, le=1)
    Dependents:          int   = Field(..., ge=0, le=1)
    PhoneService:        int   = Field(..., ge=0, le=1)
    PaperlessBilling:    int   = Field(..., ge=0, le=1)
    total_services:      int   = Field(default=0)
    is_high_value:       int   = Field(default=0)
    is_long_term:        int   = Field(default=0)
    is_new_customer:     int   = Field(default=0)
    is_monthly_contract: int   = Field(default=0)
    charges_per_tenure:  float = Field(default=0.0)
    charge_per_service:  float = Field(default=0.0)

    class Config:
        schema_extra = {
            "example": {
                "tenure": 12,
                "MonthlyCharges": 65.5,
                "TotalCharges": 786.0,
                "gender": 1,
                "Partner": 0,
                "Dependents": 0,
                "PhoneService": 1,
                "PaperlessBilling": 1,
                "total_services": 2,
                "is_high_value": 1,
                "is_long_term": 0,
                "is_new_customer": 0,
                "is_monthly_contract": 1,
                "charges_per_tenure": 5.46,
                "charge_per_service": 32.75
            }
        }

class PredictionResponse(BaseModel):
    churn_prediction:  int
    churn_probability: float
    risk_level:        str
    recommendation:    str
    confidence:        str

class BatchRequest(BaseModel):
    customers: List[CustomerFeatures]


# ── Endpoints ──────────────────────────────────────────────

@app.get("/")
def home():
    REQUEST_COUNT.labels(endpoint="/").inc()
    return {
        "status":       "ChurnSight is running 🚀",
        "model_loaded": model is not None,
        "problem":      "Telecom Customer Churn Prediction",
        "dataset":      "IBM Telco (7,043 customers)"
    }


@app.get("/health")
def health():
    REQUEST_COUNT.labels(endpoint="/health").inc()
    return {
        "status":       "healthy",
        "model_loaded": model is not None,
        "features":     len(feature_names)
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return PlainTextResponse(generate_latest())


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """Predict churn for one customer."""
    start = time.time()
    REQUEST_COUNT.labels(endpoint="/predict").inc()

    if not model:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run python run_pipeline.py first."
        )

    try:
        data = pd.DataFrame([customer.dict()])

        # Align features with training
        for col in feature_names:
            if col not in data.columns:
                data[col] = 0
        data = data[feature_names]

        prediction  = int(model.predict(data)[0])
        probability = round(float(model.predict_proba(data)[0][1]), 4)

        if probability > 0.7:
            risk_level     = "HIGH"
            recommendation = "⚠️ Immediate action — offer retention package"
            confidence     = "high"
            HIGH_RISK.inc()
        elif probability > 0.4:
            risk_level     = "MEDIUM"
            recommendation = "🔶 Monitor — consider proactive outreach"
            confidence     = "medium"
        else:
            risk_level     = "LOW"
            recommendation = "✅ Stable — maintain service quality"
            confidence     = "high"

        PREDICTIONS.labels(risk_level=risk_level).inc()

        with mlflow.start_run(run_name="prediction"):
            mlflow.log_metric("churn_probability", probability)
            mlflow.log_param("risk_level",         risk_level)
            mlflow.log_metric("tenure",            customer.tenure)
            mlflow.log_metric("monthly_charges",   customer.MonthlyCharges)

        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start)

        return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=probability,
            risk_level=risk_level,
            recommendation=recommendation,
            confidence=confidence
        )

    except Exception as e:
        MODEL_ERRORS.inc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    """Predict churn for multiple customers."""
    start     = time.time()
    results   = []
    high_risk = 0

    REQUEST_COUNT.labels(endpoint="/predict/batch").inc()

    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    for customer in request.customers:
        data = pd.DataFrame([customer.dict()])
        for col in feature_names:
            if col not in data.columns:
                data[col] = 0
        data = data[feature_names]

        prob       = round(float(model.predict_proba(data)[0][1]), 4)
        risk_level = "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.4 else "LOW"

        if risk_level == "HIGH":
            high_risk += 1

        results.append({
            "churn_probability": prob,
            "risk_level":        risk_level
        })

    REQUEST_LATENCY.labels(endpoint="/predict/batch").observe(time.time() - start)

    return {
        "total_customers": len(results),
        "high_risk_count": high_risk,
        "high_risk_rate":  round(high_risk / len(results), 3),
        "predictions":     results
    }


@app.get("/model-info")
def model_info():
    REQUEST_COUNT.labels(endpoint="/model-info").inc()
    return {
        "model_type":        type(model).__name__ if model else "None",
        "target":            "Customer Churn (0=stay, 1=churn)",
        "features":          len(feature_names),
        "dataset":           "IBM Telco Customer Churn",
        "mlflow_experiment": "churnsight"
    }