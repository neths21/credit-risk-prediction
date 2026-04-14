# 🏦 Credit Risk Prediction — Production MLOps Pipeline

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2.svg)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED.svg)](https://docker.com)

A **production-grade credit risk classification system** that predicts whether a credit card applicant will default on payment. Built as a complete end-to-end MLOps pipeline — from raw data ingestion to a containerized REST API.

> **Interview-ready project** covering data validation, feature engineering, experiment tracking, model explainability, data drift detection, and API deployment.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Pipeline Components](#pipeline-components)
- [API Reference](#api-reference)
- [Docker Deployment](#docker-deployment)
- [MLflow Experiment Tracking](#mlflow-experiment-tracking)
- [SHAP Explainability](#shap-explainability)
- [Data Drift Detection](#data-drift-detection)
- [Testing](#testing)
- [Future Improvements](#future-improvements)
- [Interview Talking Points](#interview-talking-points)

---

## 🎯 Project Overview

### Problem Statement
Credit risk assessment is one of the most impactful applications of ML in finance. Banks need to predict which loan applicants are likely to default to minimize financial losses while serving legitimate customers.

### Dataset
**UCI Credit Card Default Dataset** — 30,000 credit card clients in Taiwan (2005)
- **Target**: `default_payment_next_month` (binary: 0=no default, 1=default)
- **Class imbalance**: ~22% positive rate (realistic production scenario)
- **Features**: Demographics, credit limit, 6 months of payment history and bill amounts

### Model Performance (Typical Results)
| Metric | Score |
|--------|-------|
| AUC-ROC | ~0.78 |
| AUC-PR | ~0.52 |
| Precision | ~0.65 |
| Recall | ~0.60 |
| F1 Score | ~0.62 |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                         │
│                                                             │
│  Raw Data → Validate → Engineer → Train → Evaluate → SHAP  │
│                                      ↓                      │
│                                   MLflow                     │
│                               (Experiment Log)              │
└─────────────────────────────────────────────────────────────┘
                              ↓
                         model.pkl
                       preprocessor.pkl
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    INFERENCE SERVICE                         │
│                                                             │
│  HTTP Request → FastAPI → Preprocess → Predict → Response  │
│                     ↓                                       │
│              Input Validation                               │
│              (Pydantic Schema)                              │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    MONITORING                                │
│                                                             │
│  Production Data → Evidently → Drift Report → Alert        │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
credit-risk-mlops/
│
├── 📄 pipeline.py               # Master pipeline orchestrator
├── 📄 requirements.txt          # Python dependencies
├── 📄 environment.yml           # Conda environment
├── 📄 Dockerfile                # Container definition
├── 📄 docker-compose.yml        # Multi-service orchestration
│
├── 📁 src/                      # Core source code
│   ├── utils.py                 # Shared logger + config loader
│   ├── 📁 ingestion/
│   │   └── data_loader.py       # Load / download raw data
│   ├── 📁 validation/
│   │   └── data_validator.py    # Schema + quality checks
│   ├── 📁 features/
│   │   └── feature_engineer.py  # Feature engineering + preprocessing
│   ├── 📁 training/
│   │   └── trainer.py           # XGBoost + Optuna + MLflow
│   ├── 📁 evaluation/
│   │   └── evaluator.py         # Metrics + visualization
│   ├── 📁 explainability/
│   │   └── shap_explainer.py    # SHAP feature importance
│   └── 📁 drift/
│       └── drift_detector.py    # Evidently AI drift detection
│
├── 📁 api/
│   └── main.py                  # FastAPI prediction service
│
├── 📁 configs/
│   └── config.yaml              # All pipeline configuration
│
├── 📁 data/
│   ├── raw/                     # Original downloaded data
│   ├── processed/               # Engineered features (parquet)
│   └── reference/               # Reference data for drift detection
│
├── 📁 models/
│   ├── credit_risk_model.pkl    # Trained XGBoost model
│   └── preprocessor.pkl         # Fitted scalers + encoders
│
├── 📁 reports/
│   ├── roc_curve_test.png       # Model evaluation plots
│   ├── shap_summary.png         # SHAP analysis plots
│   └── drift_report.html        # Evidently drift report
│
├── 📁 mlruns/                   # MLflow experiment logs (auto-generated)
│
└── 📁 tests/
    └── test_pipeline.py         # Pytest test suite
```

---

## 🚀 Quick Start

### Option 1: Conda (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/credit-risk-mlops.git
cd credit-risk-mlops

# 2. Create and activate conda environment
conda env create -f environment.yml
conda activate credit-risk-mlops

# 3. Run the complete pipeline (downloads data, trains model, generates reports)
python pipeline.py

# 4. Start the API server
uvicorn api.main:app --reload --port 8000

# 5. Open API docs in browser
# http://localhost:8000/docs
```

### Option 2: pip + venv

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
python pipeline.py
uvicorn api.main:app --reload
```

### Option 3: Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# API: http://localhost:8000/docs
# MLflow: http://localhost:5000
```

---

## 🔧 Pipeline Components

### 1. Data Ingestion (`src/ingestion/data_loader.py`)
Loads the UCI Credit Card dataset (downloads automatically if not present).

```bash
python -c "
from src.ingestion.data_loader import DataIngestion
from src.utils import load_config
df = DataIngestion(load_config()).run()
print(df.shape)
"
```

**Why it matters**: Separating ingestion from training means you can swap data sources (CSV → S3 → database) without touching model code.

---

### 2. Data Validation (`src/validation/data_validator.py`)
Validates schema, null values, data types, value ranges, and class balance.

```python
from src.validation.data_validator import DataValidator
validator = DataValidator(config)
df_clean, report = validator.run(df)
# report.passed → True/False
# report.errors → list of blocking issues
# report.warnings → list of non-blocking issues
```

**Why it matters**: In production, bad data silently degrades models. Validation catches issues before they corrupt training.

---

### 3. Feature Engineering (`src/features/feature_engineer.py`)
Creates domain-informed features + applies scaling/encoding.

**Engineered features:**
| Feature | Formula | Business Meaning |
|---------|---------|-----------------|
| `num_months_delayed` | `sum(PAY_* > 0)` | Payment delinquency history |
| `credit_utilization` | `avg_bill / LIMIT_BAL` | How stressed is their credit |
| `repayment_ratio` | `avg_payment / avg_bill` | Are they paying off debt? |
| `bill_trend` | `BILL_AMT1 - BILL_AMT6` | Is debt growing? |
| `max_delay_months` | `max(PAY_*)` | Worst delinquency |

**Why it matters**: Raw features tell you "what happened." Engineered features tell you the "story." Models learn better from patterns.

---

### 4. Model Training (`src/training/trainer.py`)
Trains XGBoost with optional Optuna hyperparameter tuning. All runs logged to MLflow.

```bash
# Train without tuning (fast, ~2 min)
python pipeline.py

# Train with Optuna tuning (slower, ~15 min, better model)
python pipeline.py --tune
```

**Why XGBoost:**
- Handles class imbalance via `scale_pos_weight`
- No feature scaling required (tree-based)
- Natively handles missing values
- State-of-the-art performance on tabular data

---

### 5. Evaluation (`src/evaluation/evaluator.py`)
Generates a full suite of evaluation plots saved to `reports/`.

**Generated plots:**
- `roc_curve_test.png` — AUC-ROC
- `pr_curve_test.png` — Precision-Recall (better for imbalanced data)
- `confusion_matrix_test.png` — TP/TN/FP/FN breakdown
- `score_distribution_test.png` — Predicted probability distributions

**Why AUC over Accuracy**: A model predicting "no default" 100% of the time gets ~78% accuracy. AUC = 0.5 for that model. AUC is honest.

---

### 6. SHAP Explainability (`src/explainability/shap_explainer.py`)
Explains model predictions at global and individual levels.

```python
explainer = SHAPExplainer(model, X_train, config)
# Global: which features matter most
explainer.plot_summary(X_test)
explainer.plot_feature_importance(X_test)
# Local: why was THIS applicant flagged?
explainer.explain_single_prediction(X_test.iloc[:1])
```

**Generated plots:**
- `shap_summary.png` — Feature impact distribution
- `shap_feature_importance.png` — Ranked importance bar chart
- `shap_dependence_PAY_0.png` — Non-linear feature effects
- `shap_local_explanation_0.png` — Single applicant explanation

---

### 7. Drift Detection (`src/drift/drift_detector.py`)
Detects when production data diverges from training distribution.

```python
detector = DriftDetector(config)
results = detector.run(reference_df, simulate=True)
# results["drift_summary"]["overall_drift_detected"] → True/False
```

**Statistical tests used:**
- **KS Test**: p-value < 0.05 → distributions differ significantly
- **PSI (Population Stability Index)**: Banking standard; < 0.1 = stable, > 0.25 = retrain

---

## 🌐 API Reference

### Start the API

```bash
uvicorn api.main:app --reload --port 8000
# Interactive docs: http://localhost:8000/docs
```

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Service info |
| GET | `/health` | Health check |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/model/info` | Model metadata |

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "PAY_AMT6": 2500
  }'
```

### Example Response

```json
{
  "default_probability": 0.0842,
  "risk_label": "NO_DEFAULT",
  "risk_score": 8,
  "risk_tier": "LOW",
  "recommendation": "APPROVE — Low risk applicant",
  "threshold_used": 0.42,
  "model_version": "1.0.0",
  "inference_time_ms": 3.21
}
```

### Python Client Example

```python
import requests

url = "http://localhost:8000/predict"
applicant = {
    "LIMIT_BAL": 200000, "SEX": 1, "EDUCATION": 1,
    "MARRIAGE": 1, "AGE": 35, "PAY_0": 2, "PAY_2": 2,
    "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 180000, "BILL_AMT2": 175000, "BILL_AMT3": 170000,
    "BILL_AMT4": 160000, "BILL_AMT5": 150000, "BILL_AMT6": 140000,
    "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 1000,
    "PAY_AMT4": 1000, "PAY_AMT5": 1000, "PAY_AMT6": 1000,
}

response = requests.post(url, json=applicant)
result = response.json()
print(f"Risk Tier: {result['risk_tier']}")
print(f"Default Probability: {result['default_probability']:.1%}")
print(f"Recommendation: {result['recommendation']}")
```

---

## 🐳 Docker Deployment

```bash
# Build the image
docker build -t credit-risk-api:latest .

# Run standalone
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/configs:/app/configs \
  credit-risk-api:latest

# Run with docker-compose (API + MLflow)
docker-compose up --build

# Check logs
docker-compose logs -f api

# Stop everything
docker-compose down
```

---

## 📊 MLflow Experiment Tracking

```bash
# Start MLflow UI
mlflow ui --port 5000

# Open in browser: http://localhost:5000
```

**What's logged per run:**
- All hyperparameters (n_estimators, max_depth, learning_rate, etc.)
- Train/val AUC metrics
- AUC gap (proxy for overfitting)
- Dataset statistics (size, positive rate, n_features)
- Model artifact (downloadable)
- Evaluation plots (ROC, PR curves)

**Comparing runs:**
1. Open `http://localhost:5000`
2. Select your experiment
3. Check multiple runs → "Compare"
4. View parallel coordinates plot of hyperparameters vs. AUC

---

## 🔬 SHAP Explainability

SHAP (SHapley Additive exPlanations) answers two questions:
1. **Global**: Which features matter most across all predictions?
2. **Local**: Why was this *specific* applicant classified as high-risk?

**Reading the Summary Plot:**
- Each row = one feature (sorted by importance)
- Each dot = one applicant
- **Red** = high feature value, **Blue** = low feature value
- **X-axis position** = contribution to default probability

**Example interpretation:**
> "Applicant with PAY_0=2 (2 months delayed) and high credit utilization had a 73% predicted default probability. Top risk factors: recent payment delays (+0.31 SHAP), high bill-to-limit ratio (+0.18 SHAP)."

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=html

# Run a specific test class
pytest tests/test_pipeline.py::TestDataValidator -v

# Run a single test
pytest tests/test_pipeline.py::TestFeatureEngineer::test_no_data_leakage -v
```

---

## 🚀 Future Improvements

### CI/CD
```yaml
# .github/workflows/train.yml (example)
on: [push]
jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pip install -r requirements.txt
      - run: pytest tests/
      - run: python pipeline.py
      - run: docker build -t credit-risk-api .
```

### Cloud Deployment Options

| Platform | Service | Command |
|----------|---------|---------|
| AWS | ECS/Fargate | `aws ecs create-service ...` |
| GCP | Cloud Run | `gcloud run deploy credit-risk-api ...` |
| Azure | Container Apps | `az containerapp create ...` |

### Additional Improvements
- **Model Registry**: Use MLflow Model Registry to version and promote models (Staging → Production)
- **Feature Store**: Use Feast or Tecton for shared, versioned feature definitions
- **Online serving**: Replace pickle loading with ONNX for faster inference
- **A/B Testing**: Shadow mode deployment to compare model versions
- **Alerting**: Integrate drift detection with PagerDuty/Slack for automatic alerts
- **SMOTE**: Oversample minority class for potentially better recall
- **Calibration**: Platt scaling or isotonic regression for better probability estimates
- **Real UCI data**: Replace synthetic generator with actual UCI download

---

## 🎤 Interview Talking Points

### "Walk me through your pipeline"
> "I built a 7-stage pipeline: ingestion, validation, feature engineering, training, evaluation, explainability, and drift detection. Each stage is modular and independently testable. The key design principle is separation of concerns — each component does one thing well."

### "How do you handle class imbalance?"
> "Three ways: (1) `scale_pos_weight` in XGBoost penalizes missing positive examples more, (2) I use AUC-ROC and AUC-PR instead of accuracy as metrics, (3) I tune the classification threshold based on F1 score rather than using 0.5 blindly."

### "Why XGBoost over a neural network?"
> "For tabular financial data, gradient boosting consistently outperforms neural nets. XGBoost handles missing values natively, doesn't need feature scaling, is interpretable via SHAP, trains 10x faster, and has fewer hyperparameters to tune."

### "How do you prevent data leakage?"
> "I fit all transformers (scaler, encoders) exclusively on training data and apply them to validation and test sets. The split happens BEFORE any fitting. This is enforced by the pipeline structure itself."

### "How would you monitor this in production?"
> "I'd run Evidently drift detection daily on a sample of production requests. PSI > 0.25 or KS p-value < 0.05 triggers a retraining alert. I'd also monitor prediction distribution — if the % of HIGH_RISK predictions suddenly doubles, that's a signal."

### "How do you explain model decisions to non-technical stakeholders?"
> "SHAP local explanations give us: 'This applicant was flagged because they had 2 months of payment delays (most important factor) and 90% credit utilization. Their age and education level reduced the risk slightly.' That's understandable to a loan officer."

---

## 📄 License
MIT License — free to use for learning and portfolio projects.

---

## 🙏 Acknowledgments
- UCI ML Repository for the Credit Card Default dataset
- SHAP library by Scott Lundberg
- Evidently AI for drift detection
- Optuna for hyperparameter optimization
