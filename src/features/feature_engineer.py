# ============================================================
# src/features/feature_engineer.py
#
# WHY THIS EXISTS:
# Raw data ≠ good features. Feature engineering is where
# domain knowledge translates into model signal.
# Good features can improve model performance more than
# fancy algorithms. This is critical to discuss in interviews.
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any

from src.utils import get_logger, load_config, ensure_dir

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Handles all feature engineering and preprocessing steps.

    Pipeline:
    1. Clean known data quirks (UCI-specific fixes)
    2. Engineer new meaningful features
    3. Encode categoricals
    4. Scale numericals
    5. Split into train/val/test
    """

    def __init__(self, config: dict):
        self.config = config
        self.target = config["data"]["target_column"]
        self.drop_cols = config["features"]["drop_columns"]
        self.num_features = config["features"]["numerical_features"]
        self.cat_features = config["features"]["categorical_features"]

        # Fitted transformers (saved to disk for inference)
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}

    # ----------------------------------------------------------
    # Step 1: Data Cleaning (dataset-specific fixes)
    # ----------------------------------------------------------
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fix known issues in the UCI Credit Card dataset.

        WHY THESE FIXES:
        - EDUCATION has undocumented values (0, 5, 6) — map to 'other'
        - MARRIAGE has value 0 not in the codebook — map to 'other'
        These are real issues in real datasets. Handling them shows
        attention to data quality, not just model accuracy.
        """
        logger.info("Cleaning data...")
        df = df.copy()

        # EDUCATION: 1=grad school, 2=university, 3=high school, 4=others
        # 0, 5, 6 are undocumented → map to 4 (others)
        if "EDUCATION" in df.columns:
            df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})

        # MARRIAGE: 0 not in codebook → map to 3 (others)
        if "MARRIAGE" in df.columns:
            df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

        # Drop ID column (pure identifier, no signal)
        df = df.drop(columns=[c for c in self.drop_cols if c in df.columns])

        logger.info("Data cleaning complete")
        return df

    # ----------------------------------------------------------
    # Step 2: Feature Engineering (creating NEW features)
    # ----------------------------------------------------------
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create domain-informed features that aren't in the raw data.

        WHY FEATURE ENGINEERING MATTERS:
        The raw columns tell you what happened (bill amount, payment amount).
        Engineered features tell you the STORY (is this person paying off
        their debt? Are they maxing out their credit?). Models learn from
        patterns — better patterns → better predictions.
        """
        logger.info("Engineering new features...")
        df = df.copy()

        pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
        bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                     "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
        pay_amt_cols = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

        # --- Payment Behavior Features ---
        # Number of months with delayed payment (PAY > 0 means delay)
        df["num_months_delayed"] = (df[pay_cols] > 0).sum(axis=1)

        # Maximum delay across all months (worst-case behavior)
        df["max_delay_months"] = df[pay_cols].max(axis=1)

        # Total months with on-time payment
        df["num_months_paid_on_time"] = (df[pay_cols] <= 0).sum(axis=1)

        # --- Credit Utilization ---
        # Utilization = how much of credit limit is being used
        # High utilization = financial stress signal
        df["avg_bill_amt"] = df[bill_cols].mean(axis=1)
        df["credit_utilization"] = (
            df["avg_bill_amt"] / df["LIMIT_BAL"].replace(0, np.nan)
        ).fillna(0).clip(0, 5)  # cap at 5x to handle outliers

        # --- Repayment Ratio ---
        # What fraction of the bill is being paid? Low ratio = risk signal
        df["avg_pay_amt"] = df[pay_amt_cols].mean(axis=1)
        df["repayment_ratio"] = (
            df["avg_pay_amt"] / (df["avg_bill_amt"].replace(0, np.nan))
        ).fillna(0).clip(0, 3)

        # --- Bill Amount Trend ---
        # Is debt growing? (positive trend = worsening situation)
        # We use BILL_AMT1 (most recent) vs BILL_AMT6 (6 months ago)
        if "BILL_AMT1" in df.columns and "BILL_AMT6" in df.columns:
            df["bill_trend"] = df["BILL_AMT1"] - df["BILL_AMT6"]

        # --- Payment Consistency ---
        # Standard deviation of payment amounts (high = erratic behavior)
        df["pay_amt_std"] = df[pay_amt_cols].std(axis=1).fillna(0)

        # --- Age Group (discretize for interaction effects) ---
        df["age_group"] = pd.cut(
            df["AGE"],
            bins=[0, 25, 35, 45, 55, 100],
            labels=[1, 2, 3, 4, 5]
        ).astype(int)

        logger.info(f"Engineered {df.shape[1]} total features")
        return df

    # ----------------------------------------------------------
    # Step 3: Encoding & Scaling
    # ----------------------------------------------------------
    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features.
        For tree-based models (XGBoost, LightGBM), label encoding is fine
        because they don't assume ordinal relationships — they just split on values.
        For linear models, you'd use one-hot encoding instead.
        """
        df = df.copy()
        for col in self.cat_features:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                df[col] = le.transform(df[col].astype(str))
        return df

    def scale_numericals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        StandardScaler: mean=0, std=1.
        XGBoost doesn't strictly need scaling (it's tree-based),
        but scaling helps SHAP values be comparable and makes the
        model work better with regularization.
        """
        df = df.copy()
        num_cols = [c for c in self.num_features if c in df.columns]
        if fit:
            df[num_cols] = self.scaler.fit_transform(df[num_cols])
        else:
            df[num_cols] = self.scaler.transform(df[num_cols])
        return df

    # ----------------------------------------------------------
    # Step 4: Train/Val/Test Split
    # ----------------------------------------------------------
    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
               pd.Series, pd.Series, pd.Series]:
        """
        Stratified split preserves class ratio in each split.
        WHY STRATIFY: Without it, by chance your test set might have
        very different class ratios, making evaluation misleading.
        """
        target = self.config["data"]["target_column"]
        test_size = self.config["data"]["test_size"]
        val_size = self.config["data"]["val_size"]
        random_state = self.config["data"]["random_state"]

        X = df.drop(columns=[target])
        y = df[target]

        # First split off the test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        # Then split train/val from the remaining data
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=random_state
        )

        logger.info(
            f"Split sizes → Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ----------------------------------------------------------
    # Step 5: Save/Load Preprocessor
    # ----------------------------------------------------------
    def save_preprocessor(self, path: str):
        """
        Save fitted transformers to disk.
        WHY: At inference time, we must apply THE SAME transformations
        that were fitted on training data. Never refit on new data.
        This is a common production bug — avoid it.
        """
        ensure_dir(str(Path(path).parent))
        preprocessor = {
            "scaler": self.scaler,
            "label_encoders": self.label_encoders,
            "num_features": self.num_features,
            "cat_features": self.cat_features,
            "drop_cols": self.drop_cols,
            "target": self.target,
        }
        with open(path, "wb") as f:
            pickle.dump(preprocessor, f)
        logger.info(f"Preprocessor saved to {path}")

    @classmethod
    def load_preprocessor(cls, path: str, config: dict) -> "FeatureEngineer":
        """Load a previously fitted preprocessor."""
        with open(path, "rb") as f:
            preprocessor = pickle.load(f)
        fe = cls(config)
        fe.scaler = preprocessor["scaler"]
        fe.label_encoders = preprocessor["label_encoders"]
        logger.info(f"Preprocessor loaded from {path}")
        return fe

    # ----------------------------------------------------------
    # Main entry point
    # ----------------------------------------------------------
    def run(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
               pd.Series, pd.Series, pd.Series]:
        """Full preprocessing pipeline."""
        logger.info("Starting feature engineering pipeline...")

        df = self.clean_data(df)
        df = self.engineer_features(df)

        # Split BEFORE encoding/scaling to prevent data leakage
        # WHY: If you scale before splitting, test set info leaks into
        # the scaler's mean/std. Always fit transformers on train only.
        X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = self.split_data(df)

        # Fit transformers on train, apply to all sets
        X_train = self.encode_categoricals(X_train_raw, fit=True)
        X_train = self.scale_numericals(X_train, fit=True)

        X_val = self.encode_categoricals(X_val_raw, fit=False)
        X_val = self.scale_numericals(X_val, fit=False)

        X_test = self.encode_categoricals(X_test_raw, fit=False)
        X_test = self.scale_numericals(X_test, fit=False)

        # Save preprocessor for inference
        self.save_preprocessor(self.config["model"]["preprocessor_path"])

        logger.info(f"Feature engineering complete. Final feature count: {X_train.shape[1]}")
        return X_train, X_val, X_test, y_train, y_val, y_test
