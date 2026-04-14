# ============================================================
# api/main.py
#
# WHY FASTAPI:
# - Async, high-performance Python web framework
# - Auto-generates OpenAPI docs (Swagger UI at /docs)
# - Built-in request validation via Pydantic
# - Type hints = self-documenting code
# - Industry standard for ML model serving
#
# Access docs at: http://localhost:8000/docs
# ============================================================

import os
import sys
import pickle
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import get_logger, load_config

logger = get_logger("api")

# ─────────────────────────────────────────────
# Pydantic Models (Request/Response schemas)
# WHY PYDANTIC: Automatic input validation with
# clear error messages. Never trust user input.
# ─────────────────────────────────────────────

class CreditApplicationInput(BaseModel):
    """
    Input schema for a credit risk prediction request.
    Each field mirrors the UCI dataset columns.
    Field descriptions appear in the Swagger UI.
    """
    LIMIT_BAL: float = Field(
        ..., gt=0, le=1_000_000,
        description="Credit limit in NT dollars (10,000 to 1,000,000)",
        example=50000
    )
    SEX: int = Field(
        ..., ge=1, le=2,
        description="Gender: 1=male, 2=female",
        example=2
    )
    EDUCATION: int = Field(
        ..., ge=1, le=4,
        description="Education: 1=graduate school, 2=university, 3=high school, 4=others",
        example=2
    )
    MARRIAGE: int = Field(
        ..., ge=1, le=3,
        description="Marital status: 1=married, 2=single, 3=others",
        example=2
    )
    AGE: int = Field(
        ..., ge=18, le=100,
        description="Age in years",
        example=28
    )
    PAY_0: int = Field(
        ..., ge=-2, le=8,
        description="Repayment status September: -1=paid on time, 1-8=months delayed",
        example=-1
    )
    PAY_2: int = Field(
        ..., ge=-2, le=8,
        description="Repayment status August",
        example=-1
    )
    PAY_3: int = Field(default=0, ge=-2, le=8, description="Repayment status July")
    PAY_4: int = Field(default=0, ge=-2, le=8, description="Repayment status June")
    PAY_5: int = Field(default=0, ge=-2, le=8, description="Repayment status May")
    PAY_6: int = Field(default=0, ge=-2, le=8, description="Repayment status April")
    BILL_AMT1: float = Field(default=0, description="Bill amount September (NT$)", example=12000)
    BILL_AMT2: float = Field(default=0, description="Bill amount August")
    BILL_AMT3: float = Field(default=0, description="Bill amount July")
    BILL_AMT4: float = Field(default=0, description="Bill amount June")
    BILL_AMT5: float = Field(default=0, description="Bill amount May")
    BILL_AMT6: float = Field(default=0, description="Bill amount April")
    PAY_AMT1: float = Field(default=0, description="Payment amount September (NT$)", example=5000)
    PAY_AMT2: float = Field(default=0, description="Payment amount August")
    PAY_AMT3: float = Field(default=0, description="Payment amount July")
    PAY_AMT4: float = Field(default=0, description="Payment amount June")
    PAY_AMT5: float = Field(default=0, description="Payment amount May")
    PAY_AMT6: float = Field(default=0, description="Payment amount April")

    class Config:
        schema_extra = {
            "example": {
                "LIMIT_BAL": 50000,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 2,
                "AGE": 28,
                "PAY_0": -1,
                "PAY_2": -1,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": 12000,
                "BILL_AMT2": 11000,
                "BILL_AMT3": 9000,
                "BILL_AMT4": 8000,
                "BILL_AMT5": 7000,
                "BILL_AMT6": 6500,
                "PAY_AMT1": 5000,
                "PAY_AMT2": 4500,
                "PAY_AMT3": 4000,
                "PAY_AMT4": 3500,
                "PAY_AMT5": 3000,
                "PAY_AMT6": 2500,
            }
        }


class PredictionResponse(BaseModel):
    """Structured response from the prediction endpoint."""
    applicant_id: Optional[str] = None
    default_probability: float = Field(..., description="Probability of default (0.0 to 1.0)")
    risk_label: str = Field(..., description="Binary prediction: DEFAULT or NO_DEFAULT")
    risk_score: int = Field(..., description="Risk score 0-100 (higher = more risk)")
    risk_tier: str = Field(..., description="LOW / MEDIUM / HIGH / VERY_HIGH")
    recommendation: str = Field(..., description="Credit decision recommendation")
    threshold_used: float = Field(..., description="Decision threshold applied")
    model_version: str = Field(..., description="Model version identifier")
    inference_time_ms: float = Field(..., description="Inference latency in milliseconds")


# ─────────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────────

app = FastAPI(
    title="Credit Risk Prediction API",
    description="""
    ## Credit Risk ML Model API

    Predicts the probability that a credit card applicant will default on payment.

    ### Features
    - Real-time inference with XGBoost model
    - Input validation via Pydantic
    - Tiered risk categorization
    - Business-friendly recommendation output

    ### Usage
    Send a POST request to `/predict` with applicant financial data.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware — allows browser requests from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
_model = None
_preprocessor = None
_config = None
_model_version = "1.0.0"
_threshold = 0.5


def load_artifacts():
    """
    Load model and preprocessor at startup.
    WHY: Loading once at startup (not per-request) is critical for latency.
    Per-request loading would be 10-100x slower.
    """
    global _model, _preprocessor, _config, _threshold

    try:
        _config = load_config()
        model_path = _config["model"]["model_path"]
        preprocessor_path = _config["model"]["preprocessor_path"]

        with open(model_path, "rb") as f:
            _model = pickle.load(f)
        logger.info(f"Model loaded from {model_path}")

        with open(preprocessor_path, "rb") as f:
            _preprocessor = pickle.load(f)
        logger.info(f"Preprocessor loaded from {preprocessor_path}")

    except FileNotFoundError as e:
        logger.error(
            f"Model artifacts not found: {e}\n"
            "Run the training pipeline first: python pipeline.py"
        )


def preprocess_input(data: CreditApplicationInput) -> pd.DataFrame:
    """
    Apply the same preprocessing used during training.
    This is why we save the fitted preprocessor — consistency!
    """
    input_dict = data.dict()
    df = pd.DataFrame([input_dict])

    # Feature engineering (same as training)
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]

    df["num_months_delayed"] = (df[pay_cols] > 0).sum(axis=1)
    df["max_delay_months"] = df[pay_cols].max(axis=1)
    df["num_months_paid_on_time"] = (df[pay_cols] <= 0).sum(axis=1)
    df["avg_bill_amt"] = df[bill_cols].mean(axis=1)
    df["credit_utilization"] = (df["avg_bill_amt"] / df["LIMIT_BAL"].replace(0, np.nan)).fillna(0).clip(0, 5)
    df["avg_pay_amt"] = df[pay_amt_cols].mean(axis=1)
    df["repayment_ratio"] = (df["avg_pay_amt"] / (df["avg_bill_amt"].replace(0, np.nan))).fillna(0).clip(0, 3)
    df["bill_trend"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    df["pay_amt_std"] = df[pay_amt_cols].std(axis=1).fillna(0)
    df["age_group"] = pd.cut(df["AGE"], bins=[0, 25, 35, 45, 55, 100], labels=[1, 2, 3, 4, 5]).astype(int)

    # Apply fitted transformers
    cat_features = _preprocessor["cat_features"]
    num_features = _preprocessor["num_features"]
    label_encoders = _preprocessor["label_encoders"]
    scaler = _preprocessor["scaler"]

    for col in cat_features:
        if col in df.columns and col in label_encoders:
            le = label_encoders[col]
            val = str(df[col].iloc[0])
            known_classes = list(le.classes_)
            if val not in known_classes:
                val = known_classes[0]  # fallback to first class
            df[col] = le.transform([val])

    num_cols = [c for c in num_features if c in df.columns]
    df[num_cols] = scaler.transform(df[num_cols])

    return df


def get_risk_tier(probability: float) -> Tuple[str, str]:
    """
    Convert raw probability to business-friendly tier.
    These thresholds are tunable based on business risk appetite.
    """
    if probability < 0.15:
        return "LOW", "APPROVE — Low risk applicant"
    elif probability < 0.35:
        return "MEDIUM", "APPROVE WITH CONDITIONS — Monitor account"
    elif probability < 0.60:
        return "HIGH", "REFER TO MANUAL REVIEW — Significant risk"
    else:
        return "VERY_HIGH", "DECLINE — High probability of default"


# Fix missing import
from typing import Tuple


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Load model artifacts when the server starts."""
    load_artifacts()
    logger.info("API server started and model loaded ✅")


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint — confirms the API is running."""
    return {
        "service": "Credit Risk Prediction API",
        "version": _model_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    In Kubernetes/Docker, this is called to know if the pod is ready.
    Returns 503 if model isn't loaded (prevents traffic to broken pods).
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first."
        )
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "preprocessor_loaded": _preprocessor is not None,
        "model_version": _model_version,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(data: CreditApplicationInput, request: Request):
    """
    Main prediction endpoint.

    Accepts a credit application and returns:
    - Default probability (0.0 to 1.0)
    - Binary risk label (DEFAULT / NO_DEFAULT)
    - Risk tier (LOW / MEDIUM / HIGH / VERY_HIGH)
    - Business recommendation (APPROVE / DECLINE / REFER)
    """
    if _model is None or _preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python pipeline.py first."
        )

    start_time = time.perf_counter()

    try:
        # Preprocess input
        X = preprocess_input(data)

        # Predict
        prob = float(_model.predict_proba(X)[0, 1])
        risk_tier, recommendation = get_risk_tier(prob)
        label = "DEFAULT" if prob >= _threshold else "NO_DEFAULT"
        risk_score = min(int(prob * 100), 100)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        response = PredictionResponse(
            default_probability=round(prob, 4),
            risk_label=label,
            risk_score=risk_score,
            risk_tier=risk_tier,
            recommendation=recommendation,
            threshold_used=_threshold,
            model_version=_model_version,
            inference_time_ms=round(elapsed_ms, 2),
        )

        logger.info(
            f"Prediction: prob={prob:.4f} tier={risk_tier} "
            f"latency={elapsed_ms:.1f}ms"
        )
        return response

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(applications: list[CreditApplicationInput]):
    """
    Batch prediction endpoint for multiple applicants.
    More efficient than calling /predict N times.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for i, app_data in enumerate(applications):
        try:
            X = preprocess_input(app_data)
            prob = float(_model.predict_proba(X)[0, 1])
            risk_tier, recommendation = get_risk_tier(prob)
            results.append({
                "index": i,
                "default_probability": round(prob, 4),
                "risk_tier": risk_tier,
                "recommendation": recommendation,
            })
        except Exception as e:
            results.append({"index": i, "error": str(e)})

    return {"predictions": results, "count": len(results)}


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Returns model metadata and feature list."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    feature_names = None
    if hasattr(_model, "get_booster"):
        feature_names = _model.get_booster().feature_names

    return {
        "model_type": type(_model).__name__,
        "version": _model_version,
        "features": feature_names,
        "n_features": len(feature_names) if feature_names else "unknown",
        "threshold": _threshold,
    }


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # hot-reload during development
        log_level="info",
    )
