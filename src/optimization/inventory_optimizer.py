"""
Inventory Optimization Engine
==============================
Converts demand forecasts into actionable inventory decisions.

Implements:
- Safety Stock calculation (service-level based)
- Economic Order Quantity (EOQ)
- Reorder Point optimization
- Periodic review (R, S) policy
"""

import logging
import math
import pandas as pd
import numpy as np
from scipy import stats
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InventoryOptimizer:
    """
    Inventory optimization per dark store and product.
    
    Uses demand forecasts and their variance to determine:
    - How much safety stock to hold
    - When to reorder (reorder point)
    - How much to order (EOQ)
    - Target stock levels under periodic review
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        inv_cfg = config["inventory"]
        self.service_level = inv_cfg["service_level"]
        self.lead_time = inv_cfg["lead_time_days"]
        self.holding_cost_pct = inv_cfg["holding_cost_pct"]
        self.ordering_cost = inv_cfg["ordering_cost"]
        self.review_period = inv_cfg["review_period_days"]

        # Z-score for service level (e.g., 95% → 1.645)
        self.z_score = stats.norm.ppf(self.service_level)

    # ------------------------------------------------------------------
    # Safety Stock
    # ------------------------------------------------------------------
    def calculate_safety_stock(
        self, demand_std: float, lead_time: float = None
    ) -> float:
        """
        Safety stock = Z × σ_demand × √(lead_time)
        
        Parameters
        ----------
        demand_std : standard deviation of daily demand
        lead_time : lead time in days (uses config default if None)
        
        Returns
        -------
        Safety stock quantity (units)
        """
        lt = lead_time or self.lead_time
        safety = self.z_score * demand_std * math.sqrt(lt)
        return round(max(safety, 0), 1)

    # ------------------------------------------------------------------
    # Reorder Point
    # ------------------------------------------------------------------
    def calculate_reorder_point(
        self, avg_daily_demand: float, demand_std: float,
        lead_time: float = None
    ) -> float:
        """
        Reorder Point = (avg demand × lead time) + safety stock
        
        When inventory drops below this level, place a new order.
        """
        lt = lead_time or self.lead_time
        safety = self.calculate_safety_stock(demand_std, lt)
        rop = avg_daily_demand * lt + safety
        return round(max(rop, 0), 1)

    # ------------------------------------------------------------------
    # Economic Order Quantity (EOQ)
    # ------------------------------------------------------------------
    def calculate_eoq(
        self, annual_demand: float, unit_cost: float = 10.0
    ) -> float:
        """
        EOQ = √(2 × D × S / H)
        
        Parameters
        ----------
        annual_demand : total annual demand in units
        unit_cost : cost per unit
        
        Returns
        -------
        Economic order quantity (units)
        """
        D = max(annual_demand, 1)
        S = self.ordering_cost
        H = unit_cost * self.holding_cost_pct

        eoq = math.sqrt(2 * D * S / H)
        return round(max(eoq, 1), 1)

    # ------------------------------------------------------------------
    # Periodic Review (R, S) Policy
    # ------------------------------------------------------------------
    def calculate_order_up_to_level(
        self, avg_daily_demand: float, demand_std: float,
        review_period: float = None, lead_time: float = None
    ) -> float:
        """
        Order-Up-To Level S = demand during (R + L) + safety stock
        
        Under periodic review, we order every R days to bring
        inventory up to level S.
        
        Parameters
        ----------
        avg_daily_demand : average daily demand
        demand_std : std dev of daily demand
        review_period : review period in days
        lead_time : lead time in days
        """
        R = review_period or self.review_period
        L = lead_time or self.lead_time

        # Demand during review + lead time
        demand_rl = avg_daily_demand * (R + L)
        # Std dev during review + lead time
        std_rl = demand_std * math.sqrt(R + L)
        # Safety stock
        safety = self.z_score * std_rl

        S = demand_rl + safety
        return round(max(S, 0), 1)

    # ------------------------------------------------------------------
    # Full Optimization for a Store
    # ------------------------------------------------------------------
    def optimize_store(
        self, demand_df: pd.DataFrame, store_id: int
    ) -> pd.DataFrame:
        """
        Run inventory optimization for all products at a specific store.
        
        Parameters
        ----------
        demand_df : DataFrame with [store_id, product_id, order_date, demand]
        store_id : store to optimize
        
        Returns
        -------
        DataFrame with inventory recommendations per product
        """
        store_data = demand_df[demand_df["store_id"] == store_id].copy()

        if len(store_data) == 0:
            logger.warning(f"No data for store {store_id}")
            return pd.DataFrame()

        results = []
        for product_id, group in store_data.groupby("product_id"):
            daily_demand = group["demand"]
            avg_demand = daily_demand.mean()
            std_demand = daily_demand.std()
            total_days = (
                pd.to_datetime(group["order_date"]).max()
                - pd.to_datetime(group["order_date"]).min()
            ).days or 1
            annual_demand = avg_demand * 365

            # Get product name if available
            product_name = (
                group["product_name"].iloc[0]
                if "product_name" in group.columns
                else f"Product-{product_id}"
            )

            safety = self.calculate_safety_stock(std_demand)
            rop = self.calculate_reorder_point(avg_demand, std_demand)
            eoq = self.calculate_eoq(annual_demand)
            oul = self.calculate_order_up_to_level(avg_demand, std_demand)

            results.append(
                {
                    "store_id": store_id,
                    "product_id": product_id,
                    "product_name": product_name,
                    "avg_daily_demand": round(avg_demand, 2),
                    "demand_std": round(std_demand, 2),
                    "safety_stock": safety,
                    "reorder_point": rop,
                    "eoq": eoq,
                    "order_up_to_level": oul,
                    "annual_demand_est": round(annual_demand, 0),
                    "service_level": self.service_level,
                    "lead_time_days": self.lead_time,
                }
            )

        result_df = pd.DataFrame(results)
        logger.info(
            f"Store {store_id}: Optimized inventory for "
            f"{len(result_df)} products"
        )
        return result_df

    # ------------------------------------------------------------------
    # Optimize All Stores
    # ------------------------------------------------------------------
    def optimize_all(self, demand_df: pd.DataFrame) -> pd.DataFrame:
        """Run optimization across all stores."""
        stores = demand_df["store_id"].unique()
        all_results = []

        for store_id in stores:
            result = self.optimize_store(demand_df, store_id)
            all_results.append(result)

        combined = pd.concat(all_results, ignore_index=True)
        logger.info(
            f"Optimized {len(combined)} store-product combinations "
            f"across {len(stores)} stores"
        )
        return combined
