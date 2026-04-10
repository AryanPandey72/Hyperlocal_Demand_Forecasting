"""
Feature Engineering Module
==========================
Creates ML-ready features from the demand time series.
Includes lag features, rolling statistics, calendar encodings, and product features.
"""

import logging
import pandas as pd
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Builds features for demand forecasting models."""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.feat_cfg = config["features"]
        self.lag_days = self.feat_cfg["lag_days"]
        self.rolling_windows = self.feat_cfg["rolling_windows"]

    # ------------------------------------------------------------------
    # Main feature pipeline
    # ------------------------------------------------------------------
    def build_features(self, demand_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build all features from the demand time series.
        
        Parameters
        ----------
        demand_df : DataFrame with columns
            [store_id, product_id, order_date, demand, ...]
        
        Returns
        -------
        DataFrame with original columns + engineered features
        """
        df = demand_df.copy()
        df["order_date"] = pd.to_datetime(df["order_date"])
        df = df.sort_values(["store_id", "product_id", "order_date"])

        # Fill missing dates per store-product combination with zero demand
        df = self._fill_missing_dates(df)

        # Calendar features
        df = self._add_calendar_features(df)

        # Lag features
        df = self._add_lag_features(df)

        # Rolling statistics
        df = self._add_rolling_features(df)

        # Product-level features
        df = self._add_product_features(df)

        # Drop rows with NaN from lag/rolling (warmup period)
        initial_len = len(df)
        df = df.dropna().reset_index(drop=True)
        logger.info(
            f"Features built: {len(df):,} rows "
            f"({initial_len - len(df):,} dropped from warmup)"
        )

        return df

    # ------------------------------------------------------------------
    # Fill missing dates
    # ------------------------------------------------------------------
    def _fill_missing_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure continuous daily series per store-product pair."""
        groups = df.groupby(["store_id", "product_id"])

        filled = []
        for (store, product), group in groups:
            date_range = pd.date_range(
                group["order_date"].min(),
                group["order_date"].max(),
                freq="D",
            )
            full = pd.DataFrame({"order_date": date_range})
            full["store_id"] = store
            full["product_id"] = product

            merged = full.merge(group, on=["store_id", "product_id", "order_date"], how="left")
            merged["demand"] = merged["demand"].fillna(0)

            # Forward-fill product name
            if "product_name" in merged.columns:
                merged["product_name"] = merged["product_name"].ffill().bfill()

            filled.append(merged)

        result = pd.concat(filled, ignore_index=True)
        logger.info(f"Filled missing dates: {len(df):,} → {len(result):,} rows")
        return result

    # ------------------------------------------------------------------
    # Calendar / temporal features
    # ------------------------------------------------------------------
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add day-of-week, day-of-month, month, and weekend flags."""
        df["day_of_week"] = df["order_date"].dt.dayofweek  # 0=Mon
        df["day_of_month"] = df["order_date"].dt.day
        df["month"] = df["order_date"].dt.month
        df["week_of_year"] = df["order_date"].dt.isocalendar().week.astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # Cyclical encoding for day-of-week
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Cyclical encoding for month
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        return df

    # ------------------------------------------------------------------
    # Lag features
    # ------------------------------------------------------------------
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lagged demand values."""
        for lag in self.lag_days:
            df[f"demand_lag_{lag}"] = df.groupby(
                ["store_id", "product_id"]
            )["demand"].shift(lag)

        return df

    # ------------------------------------------------------------------
    # Rolling features
    # ------------------------------------------------------------------
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling mean and standard deviation."""
        for window in self.rolling_windows:
            grouped = df.groupby(["store_id", "product_id"])["demand"]

            df[f"demand_roll_mean_{window}"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f"demand_roll_std_{window}"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=1).std()
            )

        return df

    # ------------------------------------------------------------------
    # Product-level features
    # ------------------------------------------------------------------
    def _add_product_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add product-level aggregate features."""
        # Overall product popularity (mean demand across all stores)
        product_avg = (
            df.groupby("product_id")["demand"]
            .mean()
            .reset_index(name="product_avg_demand")
        )
        df = df.merge(product_avg, on="product_id", how="left")

        # Store-level average demand (how busy is this store overall)
        store_avg = (
            df.groupby("store_id")["demand"]
            .mean()
            .reset_index(name="store_avg_demand")
        )
        df = df.merge(store_avg, on="store_id", how="left")

        return df

    # ------------------------------------------------------------------
    # Prepare for specific model formats
    # ------------------------------------------------------------------
    def prepare_prophet_data(
        self, df: pd.DataFrame, store_id: int, product_id: int
    ) -> pd.DataFrame:
        """Format data for Prophet (requires columns: ds, y)."""
        mask = (df["store_id"] == store_id) & (df["product_id"] == product_id)
        prophet_df = df.loc[mask, ["order_date", "demand"]].copy()
        prophet_df = prophet_df.rename(columns={"order_date": "ds", "demand": "y"})
        prophet_df = prophet_df.sort_values("ds").reset_index(drop=True)
        return prophet_df

    def prepare_sequence_data(
        self, df: pd.DataFrame, seq_length: int = 28
    ) -> tuple:
        """
        Create input sequences for LSTM.
        
        Returns
        -------
        X : np.array of shape (n_samples, seq_length, n_features)
        y : np.array of shape (n_samples,)
        """
        feature_cols = [
            c for c in df.columns
            if c not in ["order_date", "demand", "product_name",
                         "store_id", "product_id"]
            and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]
        ]

        sequences_X, sequences_y = [], []

        for (store, product), group in df.groupby(["store_id", "product_id"]):
            values = group[feature_cols].values
            target = group["demand"].values

            for i in range(len(values) - seq_length):
                sequences_X.append(values[i: i + seq_length])
                sequences_y.append(target[i + seq_length])

        X = np.array(sequences_X, dtype=np.float32)
        y = np.array(sequences_y, dtype=np.float32)

        logger.info(f"Sequence data: X={X.shape}, y={y.shape}")
        return X, y
