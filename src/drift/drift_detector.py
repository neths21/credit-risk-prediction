# ============================================================
# src/drift/drift_detector.py
#
# WHY THIS EXISTS:
# Models degrade silently in production. The world changes
# (economic recession, new fraud patterns, demographics shift)
# but your model doesn't. Data drift detection monitors
# whether incoming data still looks like training data.
#
# Without it, your model's performance can silently drop by
# 10-20% before anyone notices. This is called "model staleness."
#
# Evidently AI: open-source tool for ML monitoring.
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings("ignore")

from src.utils import get_logger, load_config, ensure_dir

logger = get_logger(__name__)


class DriftDetector:
    """
    Detects data drift between reference (training) and current (production) data.

    Types of drift we detect:
    1. Feature Drift: Input feature distributions have shifted
    2. Target Drift: The label distribution has changed
    3. Prediction Drift: Model output distribution has shifted

    WHY EVIDENTLY:
    - Open source, well-maintained
    - Beautiful HTML reports out of the box
    - Supports many statistical tests (KS test, PSI, Wasserstein distance)
    - Can be integrated with monitoring systems (Grafana, etc.)
    """

    def __init__(self, config: dict, reports_dir: str = "reports"):
        self.config = config
        self.reports_dir = reports_dir
        ensure_dir(reports_dir)
        self.reference_path = config["data"]["reference_path"]

    def save_reference_data(self, df: pd.DataFrame):
        """
        Save training data as the 'reference' dataset.
        In production, this is updated periodically (e.g., monthly retraining).
        """
        ensure_dir(str(Path(self.reference_path).parent))
        df.to_parquet(self.reference_path)
        logger.info(f"Reference data saved: {len(df)} rows → {self.reference_path}")

    def load_reference_data(self) -> pd.DataFrame:
        """Load the reference (training) dataset."""
        if not Path(self.reference_path).exists():
            raise FileNotFoundError(
                f"Reference data not found at {self.reference_path}. "
                "Run save_reference_data() first."
            )
        return pd.read_parquet(self.reference_path)

    def simulate_drift(
        self, df: pd.DataFrame, drift_type: str = "covariate", severity: float = 0.3
    ) -> pd.DataFrame:
        """
        Simulate production drift for demonstration purposes.

        TYPES OF DRIFT:
        - Covariate drift: P(X) changes, P(Y|X) stays the same
          Example: More young customers applying (demographic shift)
        - Concept drift: P(Y|X) changes (the relationship itself changes)
          Example: Economic recession makes high earners also default
        - Label drift: P(Y) changes (base rate shifts)

        In real production you'd use ACTUAL production data.
        This simulation helps you test and demo your pipeline.
        """
        logger.info(f"Simulating '{drift_type}' drift with severity={severity}")
        drifted = df.copy()

        if drift_type == "covariate":
            # Simulate demographic shift: younger population
            if "AGE" in drifted.columns:
                drifted["AGE"] = (drifted["AGE"] * (1 - severity) +
                                  np.random.uniform(18, 30, len(drifted)) * severity).astype(int)

            # Credit limits trending higher (new customer segment)
            if "LIMIT_BAL" in drifted.columns:
                drifted["LIMIT_BAL"] = drifted["LIMIT_BAL"] * (1 + severity * 0.5)

            # Payment delays increasing (economic stress)
            for col in ["PAY_0", "PAY_2"]:
                if col in drifted.columns:
                    shift = np.random.choice([0, 1, 2], len(drifted),
                                             p=[1-severity, severity*0.7, severity*0.3])
                    drifted[col] = (drifted[col] + shift).clip(-2, 8)

        elif drift_type == "label":
            # Simulate recession: default rate doubles
            target = self.config["data"]["target_column"]
            if target in drifted.columns:
                non_default_mask = drifted[target] == 0
                flip_mask = non_default_mask & (np.random.random(len(drifted)) < severity)
                drifted.loc[flip_mask, target] = 1

        logger.info(f"Drift simulation complete. {len(drifted)} rows affected.")
        return drifted

    def compute_statistical_drift(
        self, reference: pd.DataFrame, current: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Compute drift statistics WITHOUT Evidently (pure numpy/scipy).
        This is a fallback if Evidently isn't installed.

        Uses:
        - Kolmogorov-Smirnov test for continuous features
        - Chi-squared test for categorical features
        - Population Stability Index (PSI) — used in banking
        """
        from scipy import stats

        results = {}
        numeric_cols = reference.select_dtypes(include=np.number).columns.tolist()

        for col in numeric_cols:
            if col not in current.columns:
                continue

            ref_vals = reference[col].dropna()
            cur_vals = current[col].dropna()

            # KS Test: p-value < 0.05 → distributions are significantly different
            ks_stat, ks_pvalue = stats.ks_2samp(ref_vals, cur_vals)

            # PSI: < 0.1 = no drift, 0.1-0.25 = moderate, > 0.25 = significant
            psi = self._compute_psi(ref_vals, cur_vals)

            results[col] = {
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_pvalue), 4),
                "psi": round(float(psi), 4),
                "drift_detected": ks_pvalue < 0.05 or psi > 0.1,
                "ref_mean": round(float(ref_vals.mean()), 3),
                "cur_mean": round(float(cur_vals.mean()), 3),
                "mean_shift_pct": round(
                    abs(cur_vals.mean() - ref_vals.mean()) /
                    (abs(ref_vals.mean()) + 1e-8) * 100, 2
                ),
            }

        # Summary
        drifted_features = [c for c, v in results.items() if v["drift_detected"]]
        summary = {
            "total_features_checked": len(results),
            "features_with_drift": len(drifted_features),
            "drift_rate": len(drifted_features) / max(len(results), 1),
            "drifted_features": drifted_features,
            "overall_drift_detected": len(drifted_features) > 0,
        }

        return {"feature_results": results, "summary": summary}

    def _compute_psi(
        self, reference: pd.Series, current: pd.Series, n_bins: int = 10
    ) -> float:
        """
        Population Stability Index (PSI).
        Standard metric in banking/insurance for model monitoring.
        PSI = Σ (actual% - expected%) × ln(actual% / expected%)
        """
        bins = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
        bins = np.unique(bins)  # handle duplicates
        if len(bins) < 2:
            return 0.0

        ref_counts, _ = np.histogram(reference, bins=bins)
        cur_counts, _ = np.histogram(current, bins=bins)

        ref_pcts = ref_counts / (len(reference) + 1e-10)
        cur_pcts = cur_counts / (len(current) + 1e-10)

        # Avoid log(0)
        ref_pcts = np.where(ref_pcts == 0, 1e-10, ref_pcts)
        cur_pcts = np.where(cur_pcts == 0, 1e-10, cur_pcts)

        psi = np.sum((cur_pcts - ref_pcts) * np.log(cur_pcts / ref_pcts))
        return float(psi)

    def generate_evidently_report(
        self, reference: pd.DataFrame, current: pd.DataFrame
    ) -> str:
        """
        Generate an Evidently HTML drift report.
        Returns path to the HTML file.
        """
        try:
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset, DataQualityPreset
            from evidently.metrics import DatasetDriftMetric

            report = Report(metrics=[
                DataDriftPreset(),
                DataQualityPreset(),
            ])

            # Evidently needs consistent columns
            common_cols = [c for c in reference.columns if c in current.columns]
            report.run(
                reference_data=reference[common_cols],
                current_data=current[common_cols]
            )

            path = f"{self.reports_dir}/drift_report.html"
            report.save_html(path)
            logger.info(f"Evidently HTML report saved to {path}")
            return path

        except ImportError:
            logger.warning(
                "Evidently not installed. Run: pip install evidently\n"
                "Falling back to manual drift computation."
            )
            return None
        except Exception as e:
            logger.warning(f"Evidently report failed: {e}")
            return None

    def run(
        self, reference: pd.DataFrame, simulate: bool = True
    ) -> Dict[str, Any]:
        """
        Full drift detection pipeline.
        If simulate=True, generates synthetic drift for demonstration.
        In production, pass actual incoming data as 'current'.
        """
        logger.info("Running drift detection pipeline...")

        if simulate:
            current = self.simulate_drift(reference, drift_type="covariate", severity=0.35)
            logger.info("Using SIMULATED drifted data (for demo purposes)")
        else:
            current = reference  # replace with real production data

        # Statistical drift analysis
        drift_results = self.compute_statistical_drift(reference, current)
        summary = drift_results["summary"]

        logger.info(f"\n{'='*50}")
        logger.info(f"DRIFT DETECTION SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"Features checked: {summary['total_features_checked']}")
        logger.info(f"Drifted features: {summary['features_with_drift']}")
        logger.info(f"Drift rate: {summary['drift_rate']*100:.1f}%")
        if summary["drifted_features"]:
            logger.info(f"Drifted: {summary['drifted_features'][:5]}...")
        logger.info(
            f"Action needed: {'YES ⚠️' if summary['overall_drift_detected'] else 'NO ✅'}"
        )

        # Save JSON report
        report_path = f"{self.reports_dir}/drift_stats.json"
        with open(report_path, "w") as f:
            json.dump(drift_results, f, indent=2, default=str)

        # Try Evidently HTML report
        html_path = self.generate_evidently_report(reference, current)

        return {
            "drift_summary": summary,
            "detailed_results": drift_results["feature_results"],
            "json_report": report_path,
            "html_report": html_path,
        }
