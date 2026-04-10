"""
Naive Baseline Model
====================
Simple moving-average baseline for A/B testing comparison.
"""

import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NaiveModel:
    """
    Moving-average demand forecast baseline.
    Predicts future demand as the average of the last `window_size` days.
    """

    def __init__(self, window_size: int = 7):
        self.window_size = window_size
        self.name = f"NaiveMA-{window_size}"

    def fit(self, train_df: pd.DataFrame) -> "NaiveModel":
        """
        Store training data for per-store-product averages.
        
        Parameters
        ----------
        train_df : DataFrame with [store_id, product_id, order_date, demand]
        """
        self.train_df = train_df.copy()
        self.train_df["order_date"] = pd.to_datetime(self.train_df["order_date"])

        # Compute trailing average per store-product
        self._baselines = {}
        for (store, product), group in self.train_df.groupby(
            ["store_id", "product_id"]
        ):
            recent = group.sort_values("order_date").tail(self.window_size)
            avg = recent["demand"].mean()
            self._baselines[(store, product)] = avg

        logger.info(
            f"[{self.name}] Fit on {len(self._baselines)} store-product combos"
        )
        return self

    def predict(
        self, store_id: int, product_id: int, horizon: int = 14
    ) -> pd.DataFrame:
        """
        Predict constant demand for the next `horizon` days.
        
        Returns
        -------
        DataFrame with columns [ds, yhat]
        """
        avg = self._baselines.get((store_id, product_id), 0.0)

        last_date = self.train_df[
            (self.train_df["store_id"] == store_id)
            & (self.train_df["product_id"] == product_id)
        ]["order_date"].max()

        if pd.isna(last_date):
            last_date = self.train_df["order_date"].max()

        dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
        )

        return pd.DataFrame({"ds": dates, "yhat": avg})

    def predict_all(self, horizon: int = 14) -> pd.DataFrame:
        """Predict for all store-product combos."""
        results = []
        for (store, product), avg in self._baselines.items():
            preds = self.predict(store, product, horizon)
            preds["store_id"] = store
            preds["product_id"] = product
            results.append(preds)

        all_preds = pd.concat(results, ignore_index=True)
        logger.info(
            f"[{self.name}] Generated {len(all_preds):,} predictions "
            f"for {len(self._baselines)} combos"
        )
        return all_preds

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        """
        Evaluate against test set.
        
        Returns
        -------
        dict with MAE, RMSE, MAPE
        """
        test = test_df.copy()
        test["order_date"] = pd.to_datetime(test["order_date"])

        errors = []
        for (store, product), group in test.groupby(["store_id", "product_id"]):
            avg = self._baselines.get((store, product), 0.0)
            actuals = group["demand"].values
            preds = np.full_like(actuals, avg, dtype=float)
            errors.extend(actuals - preds)

        errors = np.array(errors)
        actuals_all = test["demand"].values

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        # Avoid division by zero for MAPE
        mask = actuals_all > 0
        if mask.sum() > 0:
            mape = np.mean(
                np.abs(errors[mask]) / actuals_all[mask]
            ) * 100
        else:
            mape = 0.0

        metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 2)}
        logger.info(f"[{self.name}] Evaluation: {metrics}")
        return metrics
