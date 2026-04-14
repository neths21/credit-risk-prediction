# ============================================================
# src/training/trainer.py
#
# WHY THIS EXISTS:
# Clean, reproducible training with:
# - MLflow for experiment tracking (log everything, compare runs)
# - Optuna for hyperparameter tuning (smarter than grid search)
# - Early stopping to prevent overfitting
# - class weighting for imbalanced data
# ============================================================

import pandas as pd
import numpy as np
import pickle
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import xgboost as xgb
import optuna
from sklearn.metrics import roc_auc_score
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from src.utils import get_logger, load_config, ensure_dir

logger = get_logger(__name__)

# Silence Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


class ModelTrainer:
    """
    Trains XGBoost or LightGBM model with optional hyperparameter tuning.

    MLflow Integration:
    - Every training run is logged as an experiment
    - Parameters, metrics, and the model artifact are all stored
    - You can compare runs via `mlflow ui` in your terminal
    """

    def __init__(self, config: dict):
        self.config = config
        self.model_config = config["model"]
        self.mlflow_config = config["mlflow"]
        self.algorithm = self.model_config["algorithm"]
        self.model = None
        self.best_params = None

        # Setup MLflow
        mlflow.set_tracking_uri(self.mlflow_config["tracking_uri"])
        mlflow.set_experiment(self.mlflow_config["experiment_name"])
        logger.info(
            f"MLflow tracking at: {self.mlflow_config['tracking_uri']} | "
            f"Experiment: {self.mlflow_config['experiment_name']}"
        )

    # ----------------------------------------------------------
    # Hyperparameter Tuning with Optuna
    # ----------------------------------------------------------
    def _objective(
        self,
        trial: optuna.Trial,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> float:
        """
        Optuna objective function.
        Each call trains a model with a new set of hyperparameters
        and returns the validation AUC (higher = better).

        WHY OPTUNA over GridSearch:
        - Bayesian optimization: learns from past trials to suggest better next params
        - Much faster than exhaustive grid search
        - Supports early stopping of bad trials (pruning)
        - Industry standard for ML hyperparameter tuning
        """
        search_space = self.model_config["tuning"]["search_space"]

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", *search_space["n_estimators"]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", *search_space["max_depth"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", *search_space["learning_rate"], log=True
            ),
            "subsample": trial.suggest_float(
                "subsample", *search_space["subsample"]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", *search_space["colsample_bytree"]
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", *search_space["min_child_weight"]
            ),
            "scale_pos_weight": (y_train == 0).sum() / (y_train == 1).sum(),
            "use_label_encoder": False,
            "eval_metric": "auc",
            "random_state": 42,
            "n_jobs": -1,
        }

        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        preds = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, preds)
        return auc

    def tune_hyperparameters(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Dict[str, Any]:
        """
        Runs Optuna hyperparameter search.
        Returns the best parameters found.
        """
        logger.info(
            f"Starting hyperparameter tuning with "
            f"{self.model_config['tuning']['n_trials']} trials..."
        )

        study = optuna.create_study(
            direction="maximize",  # maximize AUC
            sampler=optuna.samplers.TPESampler(seed=42),  # Tree-structured Parzen Estimator
        )

        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train, X_val, y_val),
            n_trials=self.model_config["tuning"]["n_trials"],
            show_progress_bar=True,
        )

        best_params = study.best_params
        logger.info(f"Best AUC from tuning: {study.best_value:.4f}")
        logger.info(f"Best params: {best_params}")
        return best_params

    # ----------------------------------------------------------
    # Build Model
    # ----------------------------------------------------------
    def _build_model(self, params: Optional[Dict] = None):
        """
        Instantiate the model with given (or default) params.
        scale_pos_weight handles class imbalance:
        it tells XGBoost to penalize missing positives more.
        """
        if params is None:
            params = self.model_config["params"]

        if self.algorithm == "xgboost":
            return xgb.XGBClassifier(**params, n_jobs=-1)

        elif self.algorithm == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(**params, n_jobs=-1)

        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

    # ----------------------------------------------------------
    # Main Training Loop
    # ----------------------------------------------------------
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        tune: bool = False,
    ) -> Any:
        """
        Trains the model and logs everything to MLflow.

        WHY LOG TO MLFLOW:
        In real teams, you run dozens of experiments.
        Without tracking, you can't remember which config gave
        the best result 2 weeks ago. MLflow gives you a UI to
        compare all runs side-by-side.

        Command to view: `mlflow ui` → http://localhost:5000
        """
        with mlflow.start_run(run_name=f"{self.algorithm}_training") as run:
            logger.info(f"MLflow Run ID: {run.info.run_id}")

            # --- Hyperparameter Tuning ---
            if tune:
                best_params = self.tune_hyperparameters(X_train, y_train, X_val, y_val)
                # Add fixed params
                best_params["scale_pos_weight"] = (
                    (y_train == 0).sum() / (y_train == 1).sum()
                )
                best_params["use_label_encoder"] = False
                best_params["eval_metric"] = "auc"
                best_params["random_state"] = 42
                self.best_params = best_params
            else:
                best_params = self.model_config["params"]
                self.best_params = best_params

            # --- Train final model ---
            logger.info(f"Training {self.algorithm} with params: {best_params}")
            model = self._build_model(best_params)

            # Early stopping on validation set
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=100,
            )

            # --- Compute metrics ---
            train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
            val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

            logger.info(f"Train AUC: {train_auc:.4f} | Val AUC: {val_auc:.4f}")

            # --- Log to MLflow ---
            # Log all hyperparameters
            mlflow.log_params(best_params)

            # Log dataset info
            mlflow.log_params({
                "train_size": len(X_train),
                "val_size": len(X_val),
                "n_features": X_train.shape[1],
                "positive_rate": float(y_train.mean()),
                "algorithm": self.algorithm,
                "tuning_enabled": tune,
            })

            # Log metrics
            mlflow.log_metrics({
                "train_auc": train_auc,
                "val_auc": val_auc,
                "auc_gap": train_auc - val_auc,  # proxy for overfitting
            })

            # Log feature names (useful for debugging)
            mlflow.log_param("feature_names", list(X_train.columns))

            # Log the model itself as an artifact
            if self.algorithm == "xgboost":
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")

            self.model = model
            self._save_model()

            logger.info(
                f"Training complete. Run ID: {run.info.run_id}\n"
                f"View experiments: `mlflow ui --port 5000`"
            )

        return model

    def _save_model(self):
        """Persist model to disk for the API to load."""
        model_path = self.model_config["model_path"]
        ensure_dir(str(Path(model_path).parent))
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {model_path}")

    @staticmethod
    def load_model(path: str):
        """Load a saved model from disk."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model


if __name__ == "__main__":
    # Quick smoke test
    from src.ingestion.data_loader import DataIngestion
    from src.validation.data_validator import DataValidator
    from src.features.feature_engineer import FeatureEngineer

    config = load_config()
    df = DataIngestion(config).run()
    df, _ = DataValidator(config).run(df)
    X_train, X_val, X_test, y_train, y_val, y_test = FeatureEngineer(config).run(df)

    trainer = ModelTrainer(config)
    model = trainer.train(X_train, y_train, X_val, y_val, tune=False)
    print("Training complete!")
