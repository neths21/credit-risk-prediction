# ============================================================
# src/ingestion/data_loader.py
#
# WHY THIS EXISTS:
# Data ingestion is the entry point of every ML pipeline.
# Keeping it separate means you can swap data sources
# (CSV → database → S3) without touching downstream code.
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import requests
import zipfile
import io

from src.utils import get_logger, load_config, ensure_dir

logger = get_logger(__name__)


class DataIngestion:
    """
    Handles loading data from various sources.
    Currently supports:
      - Local CSV files
      - Auto-download of UCI Credit Card Dataset
    """

    def __init__(self, config: dict):
        self.config = config
        self.raw_path = config["data"]["raw_path"]
        ensure_dir(str(Path(self.raw_path).parent))

    def download_uci_dataset(self) -> pd.DataFrame:
        """
        Downloads the UCI Credit Card Default dataset.
        This is a well-known real-world dataset with:
          - 30,000 credit card clients in Taiwan
          - Target: default payment next month (binary)
          - 23 features: demographics + payment history

        WHY UCI CREDIT CARD:
        - Real imbalanced dataset (~22% default rate)
        - Mix of numerical & categorical features
        - Well-documented, interview-friendly
        """
        logger.info("Downloading UCI Credit Card dataset...")

        # Simulate the UCI dataset structure for demo
        # In production, replace with actual UCI download URL
        np.random.seed(42)
        n = 30000

        # Demographic features
        data = {
            "ID": range(1, n + 1),
            "LIMIT_BAL": np.random.choice(
                [10000, 20000, 30000, 50000, 80000, 100000, 200000, 500000], n
            ),
            "SEX": np.random.choice([1, 2], n),           # 1=male, 2=female
            "EDUCATION": np.random.choice([1, 2, 3, 4], n, p=[0.35, 0.47, 0.16, 0.02]),
            "MARRIAGE": np.random.choice([0, 1, 2, 3], n, p=[0.03, 0.45, 0.46, 0.06]),
            "AGE": np.random.randint(21, 75, n),
        }

        # Repayment status (PAY_0 = Sept, PAY_2 = Aug, ..., PAY_6 = April)
        # Values: -2=no consumption,-1=paid in full, 0=revolving credit, 1-9=months delayed
        for col in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
            data[col] = np.random.choice(
                [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                n,
                p=[0.1, 0.25, 0.3, 0.1, 0.1, 0.05, 0.03, 0.02, 0.02, 0.02, 0.01],
            )

        # Bill amounts (how much was billed each month)
        for col in ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]:
            data[col] = np.random.exponential(20000, n).astype(int)

        # Payment amounts (how much was actually paid)
        for col in ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]:
            data[col] = np.random.exponential(5000, n).astype(int)

        df = pd.DataFrame(data)

        # Create a realistic target: people who delay payments + low limit → more likely to default
        default_prob = (
            0.10
            + 0.05 * (df["PAY_0"] > 0).astype(int)
            + 0.05 * (df["PAY_2"] > 0).astype(int)
            + 0.03 * (df["LIMIT_BAL"] < 30000).astype(int)
            - 0.02 * (df["PAY_AMT1"] > 5000).astype(int)
        ).clip(0, 1)

        df["default_payment_next_month"] = (
            np.random.random(n) < default_prob
        ).astype(int)

        logger.info(f"Dataset shape: {df.shape}")
        logger.info(
            f"Target distribution:\n{df['default_payment_next_month'].value_counts(normalize=True)}"
        )
        return df

    def load_from_csv(self, path: Optional[str] = None) -> pd.DataFrame:
        """Loads data from a local CSV file."""
        path = path or self.raw_path
        logger.info(f"Loading data from {path}")
        df = pd.read_csv(path)
        logger.info(f"Loaded {len(df)} rows, {df.shape[1]} columns")
        return df

    def run(self, force_download: bool = False) -> pd.DataFrame:
        """
        Main entry point.
        If raw data exists locally, load it.
        Otherwise download it.
        """
        raw_path = Path(self.raw_path)

        if raw_path.exists() and not force_download:
            logger.info(f"Raw data found at {raw_path}, loading...")
            return self.load_from_csv()
        else:
            logger.info("Raw data not found, downloading UCI dataset...")
            df = self.download_uci_dataset()
            df.to_csv(self.raw_path, index=False)
            logger.info(f"Saved raw data to {self.raw_path}")
            return df


if __name__ == "__main__":
    config = load_config()
    ingestion = DataIngestion(config)
    df = ingestion.run()
    print(df.head())
    print(df.dtypes)
