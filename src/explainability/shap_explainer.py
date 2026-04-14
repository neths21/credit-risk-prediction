# ============================================================
# src/explainability/shap_explainer.py
#
# WHY THIS EXISTS:
# Black-box ML models are unacceptable in regulated industries
# like banking and finance. Regulators (Basel III, GDPR, ECOA)
# require models to be explainable.
#
# SHAP (SHapley Additive exPlanations) provides:
# - Global: which features matter most overall
# - Local: why was THIS specific prediction made
# - Fair: SHAP values have mathematical guarantees (from game theory)
# ============================================================

import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Dict, Any

from src.utils import get_logger, load_config, ensure_dir

logger = get_logger(__name__)


class SHAPExplainer:
    """
    Model explainability using SHAP values.

    SHAP = SHapley Additive exPlanations
    Based on Shapley values from cooperative game theory.
    Each feature gets a "contribution score" showing how much
    it pushed the prediction higher or lower from the baseline.

    WHY SHAP OVER OTHER METHODS:
    - Feature importance (built-in): only shows frequency of splits, not direction
    - Permutation importance: slow, doesn't show interaction effects
    - SHAP: shows magnitude AND direction, handles interactions, is locally faithful
    """

    def __init__(self, model, X_train: pd.DataFrame, config: dict, reports_dir: str = "reports"):
        self.model = model
        self.X_train = X_train
        self.config = config
        self.reports_dir = reports_dir
        ensure_dir(reports_dir)

        # TreeExplainer is optimized for XGBoost/LightGBM
        # It computes exact SHAP values (not approximations)
        logger.info("Fitting SHAP TreeExplainer...")
        self.explainer = shap.TreeExplainer(model)
        logger.info("SHAP explainer ready")

    def compute_shap_values(
        self, X: pd.DataFrame, max_samples: int = 2000
    ) -> np.ndarray:
        """
        Compute SHAP values for a dataset.
        Limited to max_samples for performance (SHAP can be slow on large datasets).
        """
        if len(X) > max_samples:
            logger.info(f"Sampling {max_samples} rows for SHAP computation")
            X = X.sample(max_samples, random_state=42)

        logger.info(f"Computing SHAP values for {len(X)} samples...")
        shap_values = self.explainer.shap_values(X)

        # For binary classification, some libs return list [class0, class1]
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # take class 1 (default)

        return shap_values, X

    def plot_summary(self, X: pd.DataFrame, max_samples: int = 2000):
        """
        Summary (Beeswarm) plot: shows distribution of SHAP values for each feature.
        - Features sorted by total importance (top = most important)
        - Each dot = one sample
        - Color = feature value (red=high, blue=low)
        - X-axis = SHAP value (positive = pushes toward default)

        HOW TO READ:
        "PAY_0 = red, SHAP = positive" means:
        When recent payment status is high (delay), it strongly predicts default.
        """
        shap_values, X_sample = self.compute_shap_values(X, max_samples)

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(
            shap_values, X_sample,
            max_display=20,
            show=False,
            plot_type="dot"
        )
        plt.title("SHAP Summary Plot — Top 20 Features", fontsize=14, pad=15)
        plt.tight_layout()

        path = f"{self.reports_dir}/shap_summary.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP summary plot saved to {path}")
        return path

    def plot_feature_importance(self, X: pd.DataFrame, max_samples: int = 2000):
        """
        Bar chart: mean absolute SHAP values per feature.
        This is the most interpretable "global feature importance."
        Unlike built-in importance, SHAP values are comparable across models.
        """
        shap_values, X_sample = self.compute_shap_values(X, max_samples)

        mean_shap = pd.Series(
            np.abs(shap_values).mean(axis=0),
            index=X_sample.columns
        ).sort_values(ascending=True).tail(20)

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(mean_shap)))
        ax.barh(mean_shap.index, mean_shap.values, color=colors)
        ax.set_xlabel("Mean |SHAP Value| (Average Impact on Prediction)", fontsize=12)
        ax.set_title("Feature Importance via SHAP (Top 20)", fontsize=14)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        path = f"{self.reports_dir}/shap_feature_importance.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"SHAP feature importance saved to {path}")
        return path

    def plot_dependence(
        self, X: pd.DataFrame, feature: str, max_samples: int = 2000
    ):
        """
        Dependence plot: how does one feature's SHAP value change
        with its value? Colored by the most interacting feature.
        Reveals non-linear relationships and interactions.
        """
        shap_values, X_sample = self.compute_shap_values(X, max_samples)

        if feature not in X_sample.columns:
            logger.warning(f"Feature '{feature}' not found, skipping dependence plot")
            return None

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.dependence_plot(
            feature, shap_values, X_sample,
            ax=ax, show=False
        )
        ax.set_title(f"SHAP Dependence Plot: {feature}", fontsize=14)
        plt.tight_layout()

        safe_name = feature.replace("/", "_")
        path = f"{self.reports_dir}/shap_dependence_{safe_name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def explain_single_prediction(
        self, X_instance: pd.DataFrame, instance_idx: int = 0
    ) -> Dict[str, Any]:
        """
        Explain a SINGLE prediction (local explanation).

        WHY THIS MATTERS:
        When a bank denies credit to a customer, they must (by law)
        explain the top reasons. This function generates that explanation.

        Returns the top features contributing positively/negatively
        to the default prediction for one applicant.
        """
        single_shap = self.explainer.shap_values(X_instance)
        if isinstance(single_shap, list):
            single_shap = single_shap[1]

        shap_series = pd.Series(
            single_shap[instance_idx],
            index=X_instance.columns
        ).sort_values(key=abs, ascending=False)

        top_positive = shap_series[shap_series > 0].head(5)  # pushing toward default
        top_negative = shap_series[shap_series < 0].head(5)  # reducing default risk

        # Waterfall plot
        fig, ax = plt.subplots(figsize=(12, 6))
        top_features = pd.concat([top_positive, top_negative.abs()])
        colors = ["#F44336" if v > 0 else "#4CAF50" for v in pd.concat([top_positive, top_negative])]
        combined = pd.concat([top_positive, top_negative])
        combined_abs = combined.abs().sort_values()
        color_map = {"positive": "#F44336", "negative": "#4CAF50"}
        bar_colors = ["#F44336" if combined[f] > 0 else "#4CAF50" for f in combined_abs.index]
        ax.barh(combined_abs.index, combined_abs.values, color=bar_colors)
        ax.set_xlabel("SHAP Value Magnitude", fontsize=12)
        ax.set_title(
            f"Local Explanation — Applicant #{instance_idx}\n"
            f"🔴 = Increases Default Risk | 🟢 = Decreases Default Risk",
            fontsize=13
        )
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        path = f"{self.reports_dir}/shap_local_explanation_{instance_idx}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        result = {
            "top_risk_factors": top_positive.to_dict(),
            "top_protective_factors": top_negative.to_dict(),
            "plot_path": path,
        }
        logger.info(f"Local explanation for instance {instance_idx}:")
        logger.info(f"  Top risk factors: {list(top_positive.index[:3])}")
        logger.info(f"  Top protective factors: {list(top_negative.index[:3])}")
        return result

    def run(self, X_test: pd.DataFrame) -> Dict[str, str]:
        """Run full explainability analysis."""
        logger.info("Running SHAP explainability analysis...")

        paths = {
            "summary": self.plot_summary(X_test),
            "importance": self.plot_feature_importance(X_test),
        }

        # Dependence plots for top 3 features
        for feature in ["PAY_0", "LIMIT_BAL", "num_months_delayed"]:
            if feature in X_test.columns:
                p = self.plot_dependence(X_test, feature)
                if p:
                    paths[f"dependence_{feature}"] = p

        # Local explanation for first test sample
        sample = X_test.iloc[:1].copy()
        local_result = self.explain_single_prediction(sample)
        paths["local_explanation"] = local_result["plot_path"]

        logger.info("SHAP analysis complete")
        return paths
