"""
MLflow Experiment Tracking
===========================
Tracks model experiments, metrics, and parameters using MLflow.
"""

import logging
import os
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.info("MLflow not installed. Tracking will log to console only.")


class ExperimentTracker:
    """
    MLflow-based experiment tracker for demand forecasting models.
    
    Logs model parameters, metrics (MAE, RMSE, MAPE), and artifacts.
    Falls back to console logging when MLflow is unavailable.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        mon_cfg = config["monitoring"]
        self.tracking_uri = mon_cfg["mlflow_tracking_uri"]
        self.experiment_name = mon_cfg["experiment_name"]
        self._runs = []

        if MLFLOW_AVAILABLE:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            logger.info(
                f"MLflow tracking: uri={self.tracking_uri}, "
                f"experiment={self.experiment_name}"
            )

    def start_run(self, run_name: str, params: dict = None) -> str:
        """
        Start a new experiment run.
        
        Parameters
        ----------
        run_name : descriptive name for this run
        params : dict of model parameters to log
        
        Returns
        -------
        run_id : str
        """
        if MLFLOW_AVAILABLE:
            run = mlflow.start_run(run_name=run_name)
            if params:
                mlflow.log_params(params)
            run_id = run.info.run_id
            logger.info(f"[MLflow] Started run: {run_name} ({run_id})")
            return run_id
        else:
            run_id = f"local-{len(self._runs)}"
            self._runs.append(
                {"run_id": run_id, "name": run_name, "params": params or {}}
            )
            logger.info(f"[Console] Started run: {run_name} ({run_id})")
            if params:
                logger.info(f"  Params: {params}")
            return run_id

    def log_metrics(self, metrics: dict, step: int = None):
        """Log metrics for the current run."""
        if MLFLOW_AVAILABLE:
            mlflow.log_metrics(metrics, step=step)
        logger.info(f"  Metrics: {metrics}")

    def log_params(self, params: dict):
        """Log additional parameters."""
        if MLFLOW_AVAILABLE:
            mlflow.log_params(params)
        logger.info(f"  Params: {params}")

    def log_artifact(self, filepath: str):
        """Log a file as an artifact."""
        if MLFLOW_AVAILABLE and os.path.exists(filepath):
            mlflow.log_artifact(filepath)
            logger.info(f"  Artifact: {filepath}")

    def end_run(self):
        """End the current run."""
        if MLFLOW_AVAILABLE:
            mlflow.end_run()
        logger.info("[Tracker] Run ended.")

    def log_model_run(
        self, model_name: str, params: dict, metrics: dict,
        artifacts: list = None
    ):
        """
        Convenience: log a complete model run in one call.
        
        Parameters
        ----------
        model_name : name of the model
        params : hyperparameters
        metrics : evaluation metrics (MAE, RMSE, MAPE)
        artifacts : optional list of file paths to log
        """
        run_id = self.start_run(model_name, params)

        self.log_metrics(metrics)

        if artifacts:
            for path in artifacts:
                self.log_artifact(path)

        self.end_run()
        return run_id

    def get_best_run(self, metric: str = "MAE") -> dict:
        """Get the best run by a specific metric (MLflow only)."""
        if not MLFLOW_AVAILABLE:
            logger.info("MLflow not available for querying runs.")
            return {}

        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return {}

        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} ASC"],
            max_results=1,
        )

        if len(runs) == 0:
            return {}

        best = runs.iloc[0]
        return {
            "run_id": best["run_id"],
            "MAE": best.get(f"metrics.{metric}", None),
            "params": {
                k.replace("params.", ""): v
                for k, v in best.items()
                if k.startswith("params.")
            },
        }
