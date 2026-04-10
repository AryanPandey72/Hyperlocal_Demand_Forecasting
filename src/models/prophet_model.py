"""
Prophet Forecasting Model
=========================
Per-store, per-product demand forecasting using Facebook Prophet.
Captures daily/weekly seasonality and trend changes.
"""

import logging
import warnings
import pandas as pd
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=FutureWarning)


class ProphetModel:
    """
    Prophet-based demand forecaster.
    Trains one model per store-product combination.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.model_cfg = config["models"]["prophet"]
        self.name = "Prophet"
        self._models = {}

    def fit(
        self, train_df: pd.DataFrame, store_product_pairs: list = None
    ) -> "ProphetModel":
        """
        Train Prophet models for specified store-product pairs.
        
        Parameters
        ----------
        train_df : DataFrame with [store_id, product_id, order_date, demand]
        store_product_pairs : list of (store_id, product_id) tuples.
            If None, trains on all pairs found in data.
        """
        from prophet import Prophet

        train_df = train_df.copy()
        train_df["order_date"] = pd.to_datetime(train_df["order_date"])

        if store_product_pairs is None:
            store_product_pairs = (
                train_df.groupby(["store_id", "product_id"])
                .size()
                .reset_index()[["store_id", "product_id"]]
                .values.tolist()
            )

        logger.info(
            f"[{self.name}] Training on {len(store_product_pairs)} "
            f"store-product pairs..."
        )

        for store_id, product_id in store_product_pairs:
            mask = (train_df["store_id"] == store_id) & (
                train_df["product_id"] == product_id
            )
            subset = train_df.loc[mask, ["order_date", "demand"]].rename(
                columns={"order_date": "ds", "demand": "y"}
            )

            if len(subset) < 14:
                continue

            model = Prophet(
                seasonality_mode=self.model_cfg["seasonality_mode"],
                changepoint_prior_scale=self.model_cfg["changepoint_prior_scale"],
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=False,
            )
            model.add_seasonality(name="biweekly", period=14, fourier_order=3)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(subset)

            self._models[(store_id, product_id)] = model

        logger.info(
            f"[{self.name}] Successfully trained {len(self._models)} models"
        )
        return self

    def predict(
        self, store_id: int, product_id: int, horizon: int = None
    ) -> pd.DataFrame:
        """
        Forecast demand for a specific store-product pair.
        
        Returns
        -------
        DataFrame with columns [ds, yhat, yhat_lower, yhat_upper]
        """
        horizon = horizon or self.model_cfg["forecast_horizon"]
        key = (store_id, product_id)

        if key not in self._models:
            logger.warning(f"No model for store={store_id}, product={product_id}")
            return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper"])

        model = self._models[key]
        future = model.make_future_dataframe(periods=horizon, freq="D")
        forecast = model.predict(future)

        result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon)
        # Clip negative values
        result["yhat"] = result["yhat"].clip(lower=0)
        result["yhat_lower"] = result["yhat_lower"].clip(lower=0)

        result["store_id"] = store_id
        result["product_id"] = product_id

        return result

    def predict_all(self, horizon: int = None) -> pd.DataFrame:
        """Predict for all trained store-product pairs."""
        results = []
        for store_id, product_id in self._models:
            pred = self.predict(store_id, product_id, horizon)
            results.append(pred)

        if not results:
            return pd.DataFrame()

        all_preds = pd.concat(results, ignore_index=True)
        logger.info(f"[{self.name}] Generated {len(all_preds):,} total predictions")
        return all_preds

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        """
        Evaluate using held-out test data.
        
        Returns
        -------
        dict with MAE, RMSE, MAPE
        """
        test = test_df.copy()
        test["order_date"] = pd.to_datetime(test["order_date"])

        all_actuals, all_preds = [], []

        for (store_id, product_id), model in self._models.items():
            mask = (test["store_id"] == store_id) & (
                test["product_id"] == product_id
            )
            subset = test.loc[mask].copy()
            if len(subset) == 0:
                continue

            future = pd.DataFrame({"ds": pd.to_datetime(subset["order_date"])})
            forecast = model.predict(future)

            actuals = subset["demand"].values
            preds = forecast["yhat"].clip(lower=0).values[: len(actuals)]

            all_actuals.extend(actuals)
            all_preds.extend(preds)

        actuals = np.array(all_actuals)
        preds = np.array(all_preds)
        errors = actuals - preds

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        mask = actuals > 0
        mape = np.mean(np.abs(errors[mask]) / actuals[mask]) * 100 if mask.sum() > 0 else 0.0

        metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 2)}
        logger.info(f"[{self.name}] Evaluation: {metrics}")
        return metrics
