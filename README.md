# Credit Risk Prediction

This repository contains an end-to-end machine learning project for predicting credit default risk from applicant and payment-history data.

## Project Scope

The project covers the full lifecycle of a binary classification model:
- Data ingestion
- Data validation
- Feature engineering
- Model training
- Model evaluation
- Model explainability
- Data drift detection
- Model serving via API

## Problem Definition

Goal: predict whether a customer is likely to default on the next payment cycle.

Target label in configuration:
- `default_payment_next_month`

Configuration source:
- `configs/config.yaml`

## Repository Structure

- `pipeline.py`: pipeline orchestrator for all ML stages.
- `src/ingestion/data_loader.py`: loads raw data.
- `src/validation/data_validator.py`: validates schema and data quality.
- `src/features/feature_engineer.py`: creates model features and preprocessing outputs.
- `src/training/trainer.py`: trains the classification model.
- `src/evaluation/evaluator.py`: computes evaluation metrics and reports.
- `src/explainability/shap_explainer.py`: produces SHAP-based explainability artifacts.
- `src/drift/drift_detector.py`: runs drift analysis against reference data.
- `api/main.py`: FastAPI inference service.
- `src/utils.py`: shared utilities such as config loading and logging.

## Data and Artifacts

Data directories:
- `data/raw`: raw input dataset.
- `data/processed`: transformed feature dataset.
- `data/reference`: baseline/reference data for drift checks.

Model artifacts:
- `models/credit_risk_model.pkl`: trained model.
- `models/preprocessor.pkl`: preprocessing components used at inference time.

Generated reports:
- `reports/`: evaluation plots, explainability outputs, and drift reports.

## Pipeline Design

The pipeline is modular and stage-based. Each stage is implemented in an isolated module, with centralized settings in `configs/config.yaml`.

Default model settings include:
- Algorithm: XGBoost
- Train/validation/test split controls
- Hyperparameter defaults and tuning search ranges
- MLflow tracking configuration

## API Overview

The API service is implemented with FastAPI and serves model predictions using saved artifacts.

Main capabilities:
- Input schema validation for credit application fields
- Single and batch inference
- Health and service metadata endpoints
- Risk-oriented output fields (probability, label, risk tier, recommendation)

## Testing

Automated tests are located in:
- `tests/test_pipeline.py`

The tests cover pipeline component behavior and integration expectations.

## Technology Stack

Core technologies used in this project:
- Python
- XGBoost
- FastAPI
- SHAP
- MLflow
- Evidently
- Pytest
- Docker
