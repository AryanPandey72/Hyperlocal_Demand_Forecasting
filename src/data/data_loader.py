"""
Data Loader Module
==================
Loads and preprocesses the Instacart Market Basket dataset.
Merges orders with product info and creates time-series aggregations.
"""

import os
import logging
import pandas as pd
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Loads, merges, and preprocesses Instacart data for demand forecasting."""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.data_cfg = self.config["data"]
        self.raw_dir = self.data_cfg["raw_dir"]
        self._dataframes = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_raw_data(self) -> dict:
        """Load all raw CSV files into DataFrames."""
        files = {
            "orders": self.data_cfg["orders_file"],
            "order_products_prior": self.data_cfg["order_products_prior_file"],
            "order_products_train": self.data_cfg["order_products_train_file"],
            "products": self.data_cfg["products_file"],
            "aisles": self.data_cfg["aisles_file"],
            "departments": self.data_cfg["departments_file"],
        }

        for key, filename in files.items():
            path = os.path.join(self.raw_dir, filename)
            logger.info(f"Loading {path} ...")
            self._dataframes[key] = pd.read_csv(path)
            logger.info(f"  -> {len(self._dataframes[key]):,} rows")

        return self._dataframes

    # ------------------------------------------------------------------
    # Sampling (for fast iteration)
    # ------------------------------------------------------------------
    def sample_data(self, frac: float = None) -> dict:
        """Sample a fraction of users to reduce dataset size."""
        frac = frac or self.data_cfg.get("sample_fraction")
        if frac is None or frac >= 1.0:
            logger.info("Using full dataset (no sampling).")
            return self._dataframes

        orders = self._dataframes["orders"]
        sampled_users = orders["user_id"].drop_duplicates().sample(frac=frac, random_state=42)
        logger.info(f"Sampling {len(sampled_users):,} users ({frac*100:.0f}% of total)")

        orders_sampled = orders[orders["user_id"].isin(sampled_users)]
        sampled_order_ids = orders_sampled["order_id"].unique()

        self._dataframes["orders"] = orders_sampled
        self._dataframes["order_products_prior"] = self._dataframes[
            "order_products_prior"
        ][self._dataframes["order_products_prior"]["order_id"].isin(sampled_order_ids)]
        self._dataframes["order_products_train"] = self._dataframes[
            "order_products_train"
        ][self._dataframes["order_products_train"]["order_id"].isin(sampled_order_ids)]

        for key in ["orders", "order_products_prior", "order_products_train"]:
            logger.info(f"  {key}: {len(self._dataframes[key]):,} rows after sampling")

        return self._dataframes

    # ------------------------------------------------------------------
    # Merging & Enrichment
    # ------------------------------------------------------------------
    def merge_data(self) -> pd.DataFrame:
        """
        Merge orders with product details.
        Returns a single DataFrame with order + product + aisle + department info.
        """
        dfs = self._dataframes

        # Merge products with aisles and departments
        products = dfs["products"].merge(dfs["aisles"], on="aisle_id", how="left")
        products = products.merge(dfs["departments"], on="department_id", how="left")

        # Combine prior and train order-products
        order_products = pd.concat(
            [dfs["order_products_prior"], dfs["order_products_train"]],
            ignore_index=True,
        )

        # Merge with orders
        merged = order_products.merge(dfs["orders"], on="order_id", how="left")
        # Merge with enriched products
        merged = merged.merge(products, on="product_id", how="left")

        logger.info(f"Merged dataset: {len(merged):,} rows, {len(merged.columns)} columns")
        self._merged = merged
        return merged

    # ------------------------------------------------------------------
    # Time-series aggregation
    # ------------------------------------------------------------------
    def create_demand_series(
        self, merged_df: pd.DataFrame, store_col: str = "store_id"
    ) -> pd.DataFrame:
        """
        Aggregate to daily demand per product per store.

        Since Instacart doesn't provide actual dates, we simulate a timeline:
        - Each (user, order_number) is mapped to a synthetic date using
          order_dow and days_since_prior_order.
        """
        df = merged_df.copy()

        # --- Build a synthetic date per order ---
        # Sort by user and order number to reconstruct timeline
        order_info = (
            df[["order_id", "user_id", "order_number", "order_dow",
                "order_hour_of_day", "days_since_prior_order"]]
            .drop_duplicates(subset=["order_id"])
            .sort_values(["user_id", "order_number"])
        )

        # Fill first order's gap with median
        median_gap = order_info["days_since_prior_order"].median()
        order_info["days_since_prior_order"] = order_info[
            "days_since_prior_order"
        ].fillna(median_gap)

        # Cumulative days per user → synthetic date offset
        order_info["cum_days"] = order_info.groupby("user_id")[
            "days_since_prior_order"
        ].cumsum()

        # Anchor to a base date
        base_date = pd.Timestamp("2023-01-01")
        order_info["order_date"] = base_date + pd.to_timedelta(
            order_info["cum_days"], unit="D"
        )

        # Merge back
        df = df.merge(
            order_info[["order_id", "order_date"]], on="order_id", how="left"
        )

        # --- Aggregate daily demand ---
        top_n = self.data_cfg.get("top_n_products", 50)
        top_products = (
            df["product_id"].value_counts().head(top_n).index.tolist()
        )
        df = df[df["product_id"].isin(top_products)]

        demand = (
            df.groupby([store_col, "product_id", "order_date"])
            .size()
            .reset_index(name="demand")
        )

        # Add product name for readability
        product_names = (
            df[["product_id", "product_name"]].drop_duplicates()
        )
        demand = demand.merge(product_names, on="product_id", how="left")

        demand = demand.sort_values([store_col, "product_id", "order_date"])
        logger.info(
            f"Demand series: {len(demand):,} rows | "
            f"{demand[store_col].nunique()} stores | "
            f"{demand['product_id'].nunique()} products"
        )

        self._demand = demand
        return demand

    # ------------------------------------------------------------------
    # Train / Test Split
    # ------------------------------------------------------------------
    def train_test_split(
        self, demand_df: pd.DataFrame, test_days: int = 14
    ) -> tuple:
        """Temporal split: last `test_days` days as test set."""
        max_date = demand_df["order_date"].max()
        cutoff = max_date - pd.Timedelta(days=test_days)

        train = demand_df[demand_df["order_date"] <= cutoff].copy()
        test = demand_df[demand_df["order_date"] > cutoff].copy()

        logger.info(
            f"Train: {len(train):,} rows (up to {cutoff.date()}) | "
            f"Test: {len(test):,} rows (after {cutoff.date()})"
        )
        return train, test

    # ------------------------------------------------------------------
    # Convenience pipeline
    # ------------------------------------------------------------------
    def run_pipeline(self, store_assignments: pd.DataFrame = None) -> tuple:
        """
        Full pipeline: load → sample → merge → assign stores → aggregate.
        
        Parameters
        ----------
        store_assignments : DataFrame with columns [user_id, store_id]
            If provided, assigns users to stores before aggregation.
        
        Returns
        -------
        (demand_df, train_df, test_df)
        """
        self.load_raw_data()
        self.sample_data()
        merged = self.merge_data()

        if store_assignments is not None:
            merged = merged.merge(store_assignments, on="user_id", how="left")
            merged["store_id"] = merged["store_id"].fillna(0).astype(int)
        else:
            merged["store_id"] = 0  # single store fallback

        demand = self.create_demand_series(merged, store_col="store_id")
        train, test = self.train_test_split(demand)

        # Save processed data
        processed_dir = self.data_cfg["processed_dir"]
        os.makedirs(processed_dir, exist_ok=True)
        demand.to_csv(os.path.join(processed_dir, "demand_series.csv"), index=False)
        train.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
        test.to_csv(os.path.join(processed_dir, "test.csv"), index=False)
        logger.info(f"Saved processed data to {processed_dir}/")

        return demand, train, test
