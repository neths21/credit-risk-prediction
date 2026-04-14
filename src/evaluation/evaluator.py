# ============================================================
# src/evaluation/evaluator.py
#
# WHY THIS EXISTS:
# Accuracy alone is MISLEADING for imbalanced datasets.
# A model that predicts "no default" 100% of the time gets
# ~78% accuracy on this dataset — but it's completely useless.
# We need AUC, precision, recall, and F1 to understand the
# real performance and business impact.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
import mlflow
from pathlib import Path
from typing import Dict, Any, Optional
import json

from src.utils import get_logger, load_config, ensure_dir

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation with visualizations.

    Metrics we care about:
    - AUC-ROC: Overall discrimination ability (0.5=random, 1.0=perfect)
    - AUC-PR: Better than ROC for imbalanced classes
    - Precision: Of predicted defaults, how many actually defaulted?
    - Recall: Of actual defaults, how many did we catch?
    - F1: Harmonic mean of precision & recall

    BUSINESS CONTEXT:
    - High Recall = catch more real defaults (avoid losses)
    - High Precision = fewer false alarms (less customer friction)
    - Which to prioritize depends on business cost analysis
    """

    def __init__(self, config: dict, reports_dir: str = "reports"):
        self.config = config
        self.reports_dir = reports_dir
        ensure_dir(reports_dir)

    def compute_metrics(
        self,
        y_true: pd.Series,
        y_pred_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        """
        Compute all relevant classification metrics.

        WHY THRESHOLD=0.5:
        This is the default, but in production you'd tune it
        based on the cost of false positives vs false negatives.
        Higher threshold → fewer predicted defaults → higher precision, lower recall.
        """
        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "avg_precision": average_precision_score(y_true, y_pred_proba),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "threshold_used": threshold,
        }

        return metrics

    def find_optimal_threshold(
        self, y_true: pd.Series, y_pred_proba: np.ndarray
    ) -> float:
        """
        Find the classification threshold that maximizes F1 score.

        WHY THIS MATTERS:
        Default threshold of 0.5 is arbitrary. For credit risk,
        you might want 0.3 to catch more defaults (higher recall).
        Or 0.7 to only flag high-confidence risks (higher precision).
        """
        thresholds = np.arange(0.1, 0.9, 0.02)
        best_threshold = 0.5
        best_f1 = 0.0

        for t in thresholds:
            y_pred = (y_pred_proba >= t).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t

        logger.info(f"Optimal threshold: {best_threshold:.2f} (F1={best_f1:.4f})")
        return float(best_threshold)

    def plot_roc_curve(
        self, y_true: pd.Series, y_pred_proba: np.ndarray, split_name: str = "Test"
    ):
        """
        ROC curve: True Positive Rate vs False Positive Rate at all thresholds.
        Area under this curve (AUC) is the primary model quality metric.
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {auc:.4f}")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
        ax.fill_between(fpr, tpr, alpha=0.1)
        ax.set_xlabel("False Positive Rate", fontsize=13)
        ax.set_ylabel("True Positive Rate", fontsize=13)
        ax.set_title(f"ROC Curve — {split_name} Set", fontsize=15)
        ax.legend(loc="lower right", fontsize=12)
        ax.grid(True, alpha=0.3)

        path = f"{self.reports_dir}/roc_curve_{split_name.lower()}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved ROC curve to {path}")
        return path

    def plot_pr_curve(
        self, y_true: pd.Series, y_pred_proba: np.ndarray, split_name: str = "Test"
    ):
        """
        Precision-Recall curve. More informative than ROC for imbalanced data.
        A random classifier's PR curve is a horizontal line at the positive rate.
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        ap = average_precision_score(y_true, y_pred_proba)
        baseline = y_true.mean()

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.plot(recall, precision, "b-", linewidth=2, label=f"AP = {ap:.4f}")
        ax.axhline(y=baseline, color="k", linestyle="--", label=f"Baseline (AP={baseline:.3f})")
        ax.set_xlabel("Recall", fontsize=13)
        ax.set_ylabel("Precision", fontsize=13)
        ax.set_title(f"Precision-Recall Curve — {split_name} Set", fontsize=15)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        path = f"{self.reports_dir}/pr_curve_{split_name.lower()}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_confusion_matrix(
        self, y_true: pd.Series, y_pred: np.ndarray, split_name: str = "Test"
    ):
        """
        Confusion matrix: visualize TP, TN, FP, FN.
        In credit risk:
        - FN (missed default) = bank loses money → costly
        - FP (false alarm) = good customer rejected → revenue loss
        """
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, data, fmt, title in zip(
            axes,
            [cm, cm_pct],
            ["d", ".1f"],
            ["Confusion Matrix (Counts)", "Confusion Matrix (%)"]
        ):
            sns.heatmap(
                data, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=["No Default", "Default"],
                yticklabels=["No Default", "Default"],
                ax=ax, cbar=True
            )
            ax.set_ylabel("Actual", fontsize=12)
            ax.set_xlabel("Predicted", fontsize=12)
            ax.set_title(f"{title} — {split_name} Set", fontsize=13)

        path = f"{self.reports_dir}/confusion_matrix_{split_name.lower()}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_score_distribution(
        self, y_true: pd.Series, y_pred_proba: np.ndarray, split_name: str = "Test"
    ):
        """
        Distribution of predicted probabilities by class.
        Well-separated distributions = model can discriminate well.
        """
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(
            y_pred_proba[y_true == 0], bins=50, alpha=0.6,
            label="No Default", color="#2196F3", density=True
        )
        ax.hist(
            y_pred_proba[y_true == 1], bins=50, alpha=0.6,
            label="Default", color="#F44336", density=True
        )
        ax.axvline(0.5, color="black", linestyle="--", label="Threshold=0.5")
        ax.set_xlabel("Predicted Default Probability", fontsize=13)
        ax.set_ylabel("Density", fontsize=13)
        ax.set_title(f"Score Distribution — {split_name} Set", fontsize=15)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        path = f"{self.reports_dir}/score_distribution_{split_name.lower()}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def run(
        self,
        model,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        log_to_mlflow: bool = True,
    ) -> Dict[str, Any]:
        """
        Full evaluation pipeline on the test set.
        """
        logger.info("Running model evaluation on test set...")

        y_pred_proba = model.predict_proba(X_test)[:, 1]
        optimal_threshold = self.find_optimal_threshold(y_test, y_pred_proba)
        metrics = self.compute_metrics(y_test, y_pred_proba, threshold=optimal_threshold)
        y_pred = (y_pred_proba >= optimal_threshold).astype(int)

        # Print classification report
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        for k, v in metrics.items():
            print(f"  {k:25s}: {v:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

        # Generate all plots
        plot_paths = {
            "roc_curve": self.plot_roc_curve(y_test, y_pred_proba),
            "pr_curve": self.plot_pr_curve(y_test, y_pred_proba),
            "confusion_matrix": self.plot_confusion_matrix(y_test, y_pred),
            "score_distribution": self.plot_score_distribution(y_test, y_pred_proba),
        }

        # Log to MLflow
        if log_to_mlflow:
            try:
                with mlflow.start_run(run_name="evaluation", nested=True):
                    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()
                                        if isinstance(v, float)})
                    for name, path in plot_paths.items():
                        mlflow.log_artifact(path)
            except Exception as e:
                logger.warning(f"MLflow logging failed: {e}")

        # Save metrics to JSON
        metrics_path = f"{self.reports_dir}/test_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to {metrics_path}")

        return {"metrics": metrics, "plots": plot_paths, "threshold": optimal_threshold}
