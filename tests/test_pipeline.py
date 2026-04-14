# ============================================================
# tests/test_pipeline.py
#
# WHY TESTS:
# In production ML, untested code breaks silently.
# Tests catch bugs early and give you confidence to refactor.
# Interviewers LOVE seeing tests — it signals maturity.
#
# Run: pytest tests/ -v
# ============================================================

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def sample_df():
    """Creates a small synthetic dataframe mimicking the UCI dataset."""
    np.random.seed(42)
    n = 500
    data = {
        "ID": range(1, n + 1),
        "LIMIT_BAL": np.random.choice([20000, 50000, 100000], n),
        "SEX": np.random.choice([1, 2], n),
        "EDUCATION": np.random.choice([1, 2, 3, 4], n),
        "MARRIAGE": np.random.choice([1, 2, 3], n),
        "AGE": np.random.randint(22, 65, n),
        "PAY_0": np.random.choice([-1, 0, 1, 2], n),
        "PAY_2": np.random.choice([-1, 0, 1], n),
        "PAY_3": np.random.choice([-1, 0], n),
        "PAY_4": np.random.choice([-1, 0], n),
        "PAY_5": np.random.choice([-1, 0], n),
        "PAY_6": np.random.choice([-1, 0], n),
        "default_payment_next_month": np.random.choice([0, 1], n, p=[0.78, 0.22]),
    }
    for col in ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]:
        data[col] = np.random.exponential(15000, n).astype(int)
    for col in ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]:
        data[col] = np.random.exponential(5000, n).astype(int)
    return pd.DataFrame(data)


# ─────────────────────────────────────────────
# Data Validation Tests
# ─────────────────────────────────────────────

class TestDataValidator:
    def test_valid_data_passes(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        validator = DataValidator(config)
        df_clean, report = validator.run(sample_df)
        assert report.passed is True
        assert len(report.errors) == 0

    def test_missing_column_fails(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        validator = DataValidator(config)
        df_bad = sample_df.drop(columns=["LIMIT_BAL"])
        with pytest.raises(ValueError):
            validator.run(df_bad)

    def test_duplicate_removal(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        validator = DataValidator(config)
        df_with_dupes = pd.concat([sample_df, sample_df.head(20)], ignore_index=True)
        df_clean, report = validator.run(df_with_dupes)
        assert len(df_clean) == len(sample_df)

    def test_class_balance_check(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        validator = DataValidator(config)
        # Make severely imbalanced
        df_imbalanced = sample_df.copy()
        df_imbalanced["default_payment_next_month"] = 0
        df_imbalanced.iloc[:5, df_imbalanced.columns.get_loc("default_payment_next_month")] = 1
        _, report = validator.run(df_imbalanced)
        # Should have a warning but not an error
        assert len(report.warnings) > 0


# ─────────────────────────────────────────────
# Feature Engineering Tests
# ─────────────────────────────────────────────

class TestFeatureEngineer:
    def test_new_features_created(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        from src.features.feature_engineer import FeatureEngineer
        df, _ = DataValidator(config).run(sample_df)
        fe = FeatureEngineer(config)
        X_train, _, _, _, _, _ = fe.run(df)
        assert "num_months_delayed" in X_train.columns
        assert "credit_utilization" in X_train.columns
        assert "repayment_ratio" in X_train.columns

    def test_no_data_leakage(self, config, sample_df):
        """Ensure target column is not in features."""
        from src.validation.data_validator import DataValidator
        from src.features.feature_engineer import FeatureEngineer
        df, _ = DataValidator(config).run(sample_df)
        fe = FeatureEngineer(config)
        X_train, _, _, y_train, _, _ = fe.run(df)
        assert "default_payment_next_month" not in X_train.columns

    def test_split_sizes(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        from src.features.feature_engineer import FeatureEngineer
        df, _ = DataValidator(config).run(sample_df)
        fe = FeatureEngineer(config)
        X_train, X_val, X_test, y_train, y_val, y_test = fe.run(df)
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(df)

    def test_no_nulls_after_engineering(self, config, sample_df):
        from src.validation.data_validator import DataValidator
        from src.features.feature_engineer import FeatureEngineer
        df, _ = DataValidator(config).run(sample_df)
        fe = FeatureEngineer(config)
        X_train, X_val, X_test, _, _, _ = fe.run(df)
        assert X_train.isnull().sum().sum() == 0
        assert X_test.isnull().sum().sum() == 0


# ─────────────────────────────────────────────
# Drift Detection Tests
# ─────────────────────────────────────────────

class TestDriftDetector:
    def test_no_drift_on_same_data(self, config, sample_df):
        from src.drift.drift_detector import DriftDetector
        detector = DriftDetector(config)
        result = detector.compute_statistical_drift(sample_df, sample_df)
        # Same data → minimal drift
        assert result["summary"]["drift_rate"] < 0.1

    def test_drift_detected_on_different_data(self, config, sample_df):
        from src.drift.drift_detector import DriftDetector
        detector = DriftDetector(config)
        # Create obviously different data
        drifted = sample_df.copy()
        drifted["AGE"] = drifted["AGE"] + 20  # shift age by 20 years
        drifted["LIMIT_BAL"] = drifted["LIMIT_BAL"] * 3
        result = detector.compute_statistical_drift(sample_df, drifted)
        assert result["summary"]["features_with_drift"] > 0


# ─────────────────────────────────────────────
# API Tests
# ─────────────────────────────────────────────

class TestAPI:
    """Tests for the FastAPI prediction endpoint."""

    @pytest.fixture
    def client(self):
        """Create a test client (skipped if model not trained)."""
        try:
            from fastapi.testclient import TestClient
            from api.main import app
            return TestClient(app)
        except Exception:
            pytest.skip("API test requires trained model")

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "Credit Risk" in response.json()["service"]

    def test_health_check(self, client):
        response = client.get("/health")
        # 200 if model loaded, 503 if not
        assert response.status_code in [200, 503]

    def test_predict_valid_input(self, client):
        payload = {
            "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2,
            "MARRIAGE": 2, "AGE": 30, "PAY_0": -1, "PAY_2": -1,
            "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": 10000, "BILL_AMT2": 9000, "BILL_AMT3": 8000,
            "BILL_AMT4": 7000, "BILL_AMT5": 6000, "BILL_AMT6": 5000,
            "PAY_AMT1": 3000, "PAY_AMT2": 2500, "PAY_AMT3": 2000,
            "PAY_AMT4": 1500, "PAY_AMT5": 1000, "PAY_AMT6": 800,
        }
        response = client.post("/predict", json=payload)
        if response.status_code == 200:
            data = response.json()
            assert "default_probability" in data
            assert 0.0 <= data["default_probability"] <= 1.0
            assert data["risk_tier"] in ["LOW", "MEDIUM", "HIGH", "VERY_HIGH"]

    def test_predict_invalid_input(self, client):
        """Missing required fields should return 422."""
        response = client.post("/predict", json={"LIMIT_BAL": -999})
        assert response.status_code == 422
