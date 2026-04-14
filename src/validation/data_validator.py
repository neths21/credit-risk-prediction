# ============================================================
# src/validation/data_validator.py
#
# WHY THIS EXISTS:
# "Garbage in, garbage out." Data validation catches issues
# BEFORE they corrupt your model. In production, bad data
# can silently degrade model performance without any errors.
# This is a common source of production ML failures.
# ============================================================

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass, field

from src.utils import get_logger, load_config

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Structured report from data validation."""
    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, msg: str):
        self.errors.append(msg)
        self.passed = False
        logger.error(f"VALIDATION ERROR: {msg}")

    def add_warning(self, msg: str):
        self.warnings.append(msg)
        logger.warning(f"VALIDATION WARNING: {msg}")

    def summary(self) -> str:
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        return (
            f"\n{'='*50}\n"
            f"VALIDATION REPORT: {status}\n"
            f"Errors: {len(self.errors)}\n"
            f"Warnings: {len(self.warnings)}\n"
            f"{'='*50}\n"
        )


class DataValidator:
    """
    Validates raw data against expected schema and quality rules.

    In production, you'd integrate with tools like:
    - Great Expectations (enterprise-grade)
    - Pandera (lightweight schema validation)
    This manual implementation shows the CONCEPTS clearly.
    """

    # Expected schema: column → (dtype_category, valid_range_or_values)
    SCHEMA = {
        "ID": {"dtype": "numeric"},
        "LIMIT_BAL": {"dtype": "numeric", "min": 0, "max": 1_000_000},
        "SEX": {"dtype": "numeric", "allowed_values": [1, 2]},
        "EDUCATION": {"dtype": "numeric", "allowed_values": [0, 1, 2, 3, 4, 5, 6]},
        "MARRIAGE": {"dtype": "numeric", "allowed_values": [0, 1, 2, 3]},
        "AGE": {"dtype": "numeric", "min": 18, "max": 100},
        "default_payment_next_month": {"dtype": "numeric", "allowed_values": [0, 1]},
    }

    PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    BILL_COLUMNS = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    PAY_AMT_COLUMNS = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                       "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

    def __init__(self, config: dict):
        self.config = config
        self.target = config["data"]["target_column"]

    def check_missing_columns(self, df: pd.DataFrame, report: ValidationReport):
        """Ensure all required columns are present."""
        required = list(self.SCHEMA.keys()) + self.PAY_COLUMNS + self.BILL_COLUMNS + self.PAY_AMT_COLUMNS
        missing = [c for c in required if c not in df.columns]
        if missing:
            report.add_error(f"Missing required columns: {missing}")
        else:
            logger.info("✅ All required columns present")

    def check_null_values(self, df: pd.DataFrame, report: ValidationReport):
        """Check for nulls — critical features must not be null."""
        null_counts = df.isnull().sum()
        null_cols = null_counts[null_counts > 0]

        if len(null_cols) > 0:
            null_pct = (null_cols / len(df) * 100).round(2)
            for col, pct in null_pct.items():
                if pct > 30:
                    report.add_error(f"Column '{col}' has {pct}% nulls (>30% threshold)")
                elif pct > 5:
                    report.add_warning(f"Column '{col}' has {pct}% nulls")
            report.stats["null_summary"] = null_pct.to_dict()
        else:
            logger.info("✅ No null values found")

    def check_data_types(self, df: pd.DataFrame, report: ValidationReport):
        """Verify columns have numeric dtype where expected."""
        for col, rules in self.SCHEMA.items():
            if col not in df.columns:
                continue
            if rules["dtype"] == "numeric" and not pd.api.types.is_numeric_dtype(df[col]):
                report.add_error(f"Column '{col}' expected numeric, got {df[col].dtype}")
        logger.info("✅ Data type checks complete")

    def check_value_ranges(self, df: pd.DataFrame, report: ValidationReport):
        """Check numerical columns are within expected bounds."""
        for col, rules in self.SCHEMA.items():
            if col not in df.columns:
                continue
            if "min" in rules and (df[col] < rules["min"]).any():
                count = (df[col] < rules["min"]).sum()
                report.add_warning(f"Column '{col}' has {count} values below min={rules['min']}")
            if "max" in rules and (df[col] > rules["max"]).any():
                count = (df[col] > rules["max"]).sum()
                report.add_warning(f"Column '{col}' has {count} values above max={rules['max']}")

        # Bill amounts shouldn't be negative (they can be for credits/refunds, warn only)
        for col in self.BILL_COLUMNS:
            if col in df.columns and (df[col] < -100_000).any():
                report.add_warning(f"Column '{col}' has extreme negative values — check for errors")

    def check_class_balance(self, df: pd.DataFrame, report: ValidationReport):
        """
        Warn if target is extremely imbalanced.
        Severe imbalance (>95/5) needs special handling like SMOTE or class weights.
        """
        if self.target not in df.columns:
            return
        dist = df[self.target].value_counts(normalize=True)
        minority_pct = dist.min() * 100
        report.stats["class_distribution"] = dist.to_dict()

        if minority_pct < 5:
            report.add_warning(
                f"Severe class imbalance: minority class is {minority_pct:.1f}% — "
                "consider SMOTE, class_weight, or scale_pos_weight"
            )
        else:
            logger.info(f"✅ Class distribution: {dist.to_dict()}")

    def check_duplicates(self, df: pd.DataFrame, report: ValidationReport):
        """Duplicate rows can bias the model, especially in evaluation."""
        n_dupes = df.duplicated().sum()
        report.stats["duplicate_rows"] = int(n_dupes)
        if n_dupes > 0:
            report.add_warning(f"Found {n_dupes} duplicate rows ({n_dupes/len(df)*100:.2f}%)")
        else:
            logger.info("✅ No duplicate rows")

    def check_row_count(self, df: pd.DataFrame, report: ValidationReport):
        """Minimum row count to train a meaningful model."""
        min_rows = 1000
        report.stats["row_count"] = len(df)
        if len(df) < min_rows:
            report.add_error(f"Only {len(df)} rows — minimum {min_rows} required")
        else:
            logger.info(f"✅ Row count OK: {len(df)}")

    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ValidationReport]:
        """
        Runs all validation checks and returns the (possibly cleaned) df
        and the validation report.
        """
        logger.info("Starting data validation...")
        report = ValidationReport()
        report.stats["shape"] = df.shape

        self.check_missing_columns(df, report)
        self.check_row_count(df, report)
        self.check_null_values(df, report)
        self.check_data_types(df, report)
        self.check_value_ranges(df, report)
        self.check_class_balance(df, report)
        self.check_duplicates(df, report)

        # Auto-fix: drop duplicates silently (safe operation)
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        if len(df) < before:
            logger.info(f"Auto-removed {before - len(df)} duplicate rows")

        print(report.summary())

        if not report.passed:
            raise ValueError(
                f"Data validation FAILED with {len(report.errors)} errors. "
                "Review validation report before proceeding."
            )

        return df, report


if __name__ == "__main__":
    from src.ingestion.data_loader import DataIngestion
    config = load_config()
    df = DataIngestion(config).run()
    validator = DataValidator(config)
    df_clean, report = validator.run(df)
    print(f"Validation stats: {report.stats}")
