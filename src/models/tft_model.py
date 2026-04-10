"""
Temporal Fusion Transformer (TFT) Model
========================================
State-of-the-art time-series forecasting using pytorch-forecasting.
Handles multiple time series, static covariates, and known future inputs.
"""

import logging
import warnings
import pandas as pd
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import torch
    import pytorch_lightning as pl
    from pytorch_forecasting import (
        TimeSeriesDataSet,
        TemporalFusionTransformer,
        QuantileLoss,
    )
    from pytorch_forecasting.data import GroupNormalizer
    TFT_AVAILABLE = True
except ImportError:
    TFT_AVAILABLE = False
    logger.warning(
        "pytorch-forecasting not installed. TFT model will not be available."
    )


class TFTDemandModel:
    """
    Temporal Fusion Transformer for multi-horizon demand forecasting.
    
    Leverages:
    - Variable selection networks (auto feature importance)
    - Multi-head attention for temporal patterns
    - Quantile forecasts (uncertainty estimation)
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.model_cfg = config["models"]["tft"]
        self.name = "TFT"
        self.model = None
        self.trainer = None

    def prepare_dataset(
        self, df: pd.DataFrame, max_encoder_length: int = 28,
        max_prediction_length: int = 7
    ) -> "TimeSeriesDataSet":
        """
        Prepare pytorch-forecasting TimeSeriesDataSet.
        
        Parameters
        ----------
        df : DataFrame with columns [store_id, product_id, order_date, demand, ...]
        """
        if not TFT_AVAILABLE:
            logger.error("pytorch-forecasting not installed.")
            return None

        data = df.copy()
        data["order_date"] = pd.to_datetime(data["order_date"])
        data = data.sort_values(["store_id", "product_id", "order_date"])

        # Create a time_idx (integer index per group)
        data["time_idx"] = data.groupby(
            ["store_id", "product_id"]
        ).cumcount()

        # Group identifier
        data["group_id"] = (
            data["store_id"].astype(str) + "_" + data["product_id"].astype(str)
        )

        # Ensure required columns exist
        for col in ["day_of_week", "month", "is_weekend"]:
            if col not in data.columns:
                if col == "day_of_week":
                    data[col] = data["order_date"].dt.dayofweek
                elif col == "month":
                    data[col] = data["order_date"].dt.month
                elif col == "is_weekend":
                    data[col] = (data["order_date"].dt.dayofweek >= 5).astype(int)

        # Convert categorical columns to strings
        data["store_id"] = data["store_id"].astype(str)
        data["product_id"] = data["product_id"].astype(str)

        # Identify time-varying columns available in the data
        time_varying_known = ["day_of_week", "month", "is_weekend"]
        
        time_varying_unknown = ["demand"]
        for col in ["demand_lag_7", "demand_roll_mean_7"]:
            if col in data.columns:
                time_varying_unknown.append(col)

        # Filter to groups with enough data
        min_length = max_encoder_length + max_prediction_length
        group_sizes = data.groupby("group_id")["time_idx"].max()
        valid_groups = group_sizes[group_sizes >= min_length].index
        data = data[data["group_id"].isin(valid_groups)]

        if len(data) == 0:
            logger.warning("No groups with enough data for TFT.")
            return None

        training_cutoff = data["time_idx"].max() - max_prediction_length

        dataset = TimeSeriesDataSet(
            data[data["time_idx"] <= training_cutoff],
            time_idx="time_idx",
            target="demand",
            group_ids=["group_id"],
            max_encoder_length=max_encoder_length,
            max_prediction_length=max_prediction_length,
            static_categoricals=["store_id", "product_id"],
            time_varying_known_categoricals=[],
            time_varying_known_reals=time_varying_known,
            time_varying_unknown_reals=time_varying_unknown,
            target_normalizer=GroupNormalizer(
                groups=["group_id"], transformation="softplus"
            ),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )

        self._dataset = dataset
        self._data = data
        self._training_cutoff = training_cutoff
        self._max_prediction_length = max_prediction_length
        self._max_encoder_length = max_encoder_length

        logger.info(
            f"[{self.name}] Dataset prepared: "
            f"{len(valid_groups)} groups, "
            f"encoder={max_encoder_length}, "
            f"prediction={max_prediction_length}"
        )
        return dataset

    def fit(self, dataset=None) -> "TFTDemandModel":
        """Train the TFT model."""
        if not TFT_AVAILABLE:
            logger.error("pytorch-forecasting not installed.")
            return self

        dataset = dataset or self._dataset
        if dataset is None:
            logger.error("No dataset. Call prepare_dataset() first.")
            return self

        train_loader = dataset.to_dataloader(
            train=True, batch_size=64, num_workers=0
        )

        self.model = TemporalFusionTransformer.from_dataset(
            dataset,
            hidden_size=self.model_cfg["hidden_size"],
            attention_head_size=self.model_cfg["attention_head_size"],
            dropout=self.model_cfg["dropout"],
            hidden_continuous_size=16,
            output_size=7,  # quantiles
            loss=QuantileLoss(),
            learning_rate=self.model_cfg["learning_rate"],
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

        self.trainer = pl.Trainer(
            max_epochs=self.model_cfg["max_epochs"],
            accelerator="auto",
            gradient_clip_val=0.1,
            enable_progress_bar=True,
            enable_model_summary=True,
        )

        logger.info(f"[{self.name}] Starting training...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.trainer.fit(self.model, train_dataloaders=train_loader)

        logger.info(f"[{self.name}] Training complete.")
        return self

    def predict(self) -> pd.DataFrame:
        """Generate predictions on the validation set."""
        if not TFT_AVAILABLE or self.model is None:
            logger.error("Model not available.")
            return pd.DataFrame()

        # Create validation dataset
        val_dataset = TimeSeriesDataSet.from_dataset(
            self._dataset,
            self._data[self._data["time_idx"] > self._training_cutoff
                        - self._max_encoder_length],
            predict=True,
            stop_randomization=True,
        )
        val_loader = val_dataset.to_dataloader(
            train=False, batch_size=128, num_workers=0
        )

        predictions = self.model.predict(val_loader)
        logger.info(f"[{self.name}] Generated predictions shape: {predictions.shape}")

        return predictions

    def evaluate(self, test_df: pd.DataFrame = None) -> dict:
        """Evaluate model performance."""
        if not TFT_AVAILABLE or self.model is None:
            return {"MAE": 0, "RMSE": 0, "MAPE": 0}

        try:
            val_dataset = TimeSeriesDataSet.from_dataset(
                self._dataset,
                self._data[self._data["time_idx"] > self._training_cutoff
                            - self._max_encoder_length],
                predict=True,
                stop_randomization=True,
            )
            val_loader = val_dataset.to_dataloader(
                train=False, batch_size=128, num_workers=0
            )

            actuals = torch.cat(
                [y[0] for x, y in iter(val_loader)]
            ).numpy()
            predictions = self.model.predict(val_loader).numpy()

            # Use median quantile
            if predictions.ndim > 1:
                predictions = predictions[:, predictions.shape[1] // 2]

            errors = actuals.flatten() - predictions.flatten()
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors ** 2))
            mask = actuals.flatten() > 0
            mape = (
                np.mean(np.abs(errors[mask]) / actuals.flatten()[mask]) * 100
                if mask.sum() > 0
                else 0.0
            )

            metrics = {
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "MAPE": round(mape, 2),
            }
            logger.info(f"[{self.name}] Evaluation: {metrics}")
            return metrics
        except Exception as e:
            logger.error(f"[{self.name}] Evaluation error: {e}")
            return {"MAE": 0, "RMSE": 0, "MAPE": 0}
