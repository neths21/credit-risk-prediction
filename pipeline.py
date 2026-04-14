#!/usr/bin/env python3
# ============================================================
# pipeline.py
#
# Master pipeline orchestrator.
# Runs the entire ML pipeline end-to-end in sequence.
# Each step is independent — you can run any step in isolation.
#
# Usage:
#   python pipeline.py              # Full pipeline
#   python pipeline.py --tune       # With hyperparameter tuning
#   python pipeline.py --skip-drift # Skip drift detection
#   python pipeline.py --step train # Single step
# ============================================================

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import get_logger, load_config
from src.ingestion.data_loader import DataIngestion
from src.validation.data_validator import DataValidator
from src.features.feature_engineer import FeatureEngineer
from src.training.trainer import ModelTrainer
from src.evaluation.evaluator import ModelEvaluator
from src.explainability.shap_explainer import SHAPExplainer
from src.drift.drift_detector import DriftDetector

logger = get_logger("pipeline")


def run_pipeline(tune: bool = False, skip_drift: bool = False, step: str = None):
    """
    Orchestrates the complete ML pipeline.

    Pipeline stages:
    1. Ingest   → Load or download raw data
    2. Validate → Assert data quality
    3. Engineer → Feature creation + preprocessing
    4. Train    → XGBoost with optional tuning + MLflow logging
    5. Evaluate → Full metrics suite + visualizations
    6. Explain  → SHAP feature importance + local explanations
    7. Drift    → Simulate + detect data drift
    """
    config = load_config()
    start = time.time()

    print("\n" + "="*65)
    print(" 🏦  CREDIT RISK PREDICTION — ML PIPELINE")
    print("="*65 + "\n")

    # ── STEP 1: DATA INGESTION ─────────────────────────────
    logger.info("📥  STEP 1/7: DATA INGESTION")
    if step and step != "ingest":
        logger.info("Skipping ingestion (loading from disk)...")
    else:
        ingestion = DataIngestion(config)
        df = ingestion.run()
        logger.info(f"✅  Ingested {len(df):,} rows\n")

    # ── STEP 2: DATA VALIDATION ────────────────────────────
    logger.info("🔍  STEP 2/7: DATA VALIDATION")
    validator = DataValidator(config)
    df, report = validator.run(df)
    logger.info(f"✅  Validation passed | {report.stats}\n")

    # ── STEP 3: FEATURE ENGINEERING ───────────────────────
    logger.info("⚙️   STEP 3/7: FEATURE ENGINEERING")
    fe = FeatureEngineer(config)
    X_train, X_val, X_test, y_train, y_val, y_test = fe.run(df)
    logger.info(
        f"✅  Features ready | "
        f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}\n"
    )

    # ── STEP 4: MODEL TRAINING ─────────────────────────────
    logger.info(f"🚀  STEP 4/7: MODEL TRAINING (tune={tune})")
    trainer = ModelTrainer(config)
    model = trainer.train(X_train, y_train, X_val, y_val, tune=tune)
    logger.info("✅  Model trained and logged to MLflow\n")

    # ── STEP 5: EVALUATION ────────────────────────────────
    logger.info("📊  STEP 5/7: MODEL EVALUATION")
    evaluator = ModelEvaluator(config)
    eval_results = evaluator.run(model, X_test, y_test, log_to_mlflow=True)
    metrics = eval_results["metrics"]
    logger.info(
        f"✅  Evaluation complete\n"
        f"    AUC-ROC  : {metrics['roc_auc']:.4f}\n"
        f"    Precision: {metrics['precision']:.4f}\n"
        f"    Recall   : {metrics['recall']:.4f}\n"
        f"    F1       : {metrics['f1']:.4f}\n"
    )

    # ── STEP 6: EXPLAINABILITY ────────────────────────────
    logger.info("🔬  STEP 6/7: SHAP EXPLAINABILITY")
    explainer = SHAPExplainer(model, X_train, config)
    shap_paths = explainer.run(X_test)
    logger.info(f"✅  SHAP plots generated: {list(shap_paths.keys())}\n")

    # ── STEP 7: DRIFT DETECTION ───────────────────────────
    if not skip_drift:
        logger.info("📡  STEP 7/7: DATA DRIFT DETECTION")

        # Save a portion of training data as reference
        drift_detector = DriftDetector(config)
        reference_df = df.sample(min(5000, len(df)), random_state=42)
        drift_detector.save_reference_data(reference_df)

        drift_results = drift_detector.run(reference_df, simulate=True)
        summary = drift_results["drift_summary"]
        logger.info(
            f"✅  Drift detection complete\n"
            f"    Features drifted: {summary['features_with_drift']} / "
            f"{summary['total_features_checked']}\n"
            f"    Action needed   : {'YES ⚠️' if summary['overall_drift_detected'] else 'NO ✅'}\n"
        )
    else:
        logger.info("⏭️   STEP 7/7: Drift detection skipped\n")

    # ── SUMMARY ────────────────────────────────────────────
    elapsed = time.time() - start
    print("\n" + "="*65)
    print(f"  ✅  PIPELINE COMPLETE in {elapsed:.1f}s")
    print("="*65)
    print(f"\n  Model:        {config['model']['model_path']}")
    print(f"  Reports:      reports/")
    print(f"  MLflow:       mlflow ui --port 5000")
    print(f"  API:          uvicorn api.main:app --reload")
    print(f"  API Docs:     http://localhost:8000/docs")
    print("\n  🎯  Interview tip: Be ready to explain each step!")
    print("="*65 + "\n")

    return {
        "metrics": metrics,
        "model": model,
        "eval_results": eval_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Risk ML Pipeline")
    parser.add_argument(
        "--tune", action="store_true",
        help="Enable hyperparameter tuning with Optuna (adds ~10 mins)"
    )
    parser.add_argument(
        "--skip-drift", action="store_true",
        help="Skip drift detection step"
    )
    parser.add_argument(
        "--step", type=str, default=None,
        choices=["ingest", "validate", "features", "train", "evaluate", "explain", "drift"],
        help="Run a single pipeline step (for debugging)"
    )
    args = parser.parse_args()

    run_pipeline(
        tune=args.tune,
        skip_drift=args.skip_drift,
        step=args.step,
    )
