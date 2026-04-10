"""
H3 Geo-Binning Module
=====================
Assigns users to synthetic dark store zones using Uber's H3 hexagonal grid.
Simulates a multi-store scenario for hyperlocal demand forecasting.
"""

import logging
import math
import pandas as pd
import numpy as np
import yaml

try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeoBinner:
    """
    Creates synthetic dark store zones and assigns users to them.
    
    Approach:
    - Generate `num_stores` H3 hexagonal cells centered around a reference point
    - Deterministically assign each user_id to one zone
    - Each zone represents a dark store's delivery area (~5 km²)
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.geo_cfg = config["geo"]
        self.num_stores = self.geo_cfg["num_stores"]
        self.h3_resolution = self.geo_cfg["h3_resolution"]
        self.center_lat = self.geo_cfg["center_lat"]
        self.center_lng = self.geo_cfg["center_lng"]
        self.spread_km = self.geo_cfg["spread_km"]

    # ------------------------------------------------------------------
    # H3 Zone Generation
    # ------------------------------------------------------------------
    def generate_store_zones(self) -> pd.DataFrame:
        """
        Generate synthetic dark store locations using H3 hexagons.
        
        Returns DataFrame with columns:
            store_id, h3_index, lat, lng, store_name
        """
        if H3_AVAILABLE:
            return self._generate_h3_zones()
        else:
            logger.warning("h3 library not installed. Using fallback grid.")
            return self._generate_fallback_zones()

    def _generate_h3_zones(self) -> pd.DataFrame:
        """Generate zones using actual H3 hexagonal grid."""
        # Get the center hex
        center_hex = h3.latlng_to_cell(
            self.center_lat, self.center_lng, self.h3_resolution
        )

        # Get surrounding hexagons (k-ring)
        k = max(1, int(math.ceil(math.sqrt(self.num_stores / 3))))
        ring_hexes = list(h3.grid_disk(center_hex, k))

        # Take exactly num_stores hexes
        store_hexes = ring_hexes[: self.num_stores]

        zones = []
        for i, hex_id in enumerate(store_hexes):
            lat, lng = h3.cell_to_latlng(hex_id)
            zones.append(
                {
                    "store_id": i,
                    "h3_index": hex_id,
                    "lat": lat,
                    "lng": lng,
                    "store_name": f"DarkStore-{i:02d}",
                }
            )

        zones_df = pd.DataFrame(zones)
        logger.info(
            f"Generated {len(zones_df)} H3 dark store zones "
            f"(resolution={self.h3_resolution})"
        )
        return zones_df

    def _generate_fallback_zones(self) -> pd.DataFrame:
        """Fallback: generate zones on a regular grid without H3."""
        np.random.seed(42)
        # Approximate: 1 degree ≈ 111 km
        spread_deg = self.spread_km / 111.0
        zones = []
        for i in range(self.num_stores):
            angle = 2 * math.pi * i / self.num_stores
            radius = spread_deg * (0.3 + 0.7 * (i % 3) / 2)
            lat = self.center_lat + radius * math.cos(angle)
            lng = self.center_lng + radius * math.sin(angle)
            zones.append(
                {
                    "store_id": i,
                    "h3_index": f"fallback_{i:02d}",
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "store_name": f"DarkStore-{i:02d}",
                }
            )

        zones_df = pd.DataFrame(zones)
        logger.info(f"Generated {len(zones_df)} fallback zones (H3 not available)")
        return zones_df

    # ------------------------------------------------------------------
    # User-to-Store Assignment
    # ------------------------------------------------------------------
    def assign_users_to_stores(self, user_ids: pd.Series) -> pd.DataFrame:
        """
        Deterministically assign each user to a dark store zone.
        
        Uses hash-based assignment so the same user always maps to the
        same store, creating consistent demand patterns per zone.
        
        Parameters
        ----------
        user_ids : Series of unique user IDs
        
        Returns
        -------
        DataFrame with columns [user_id, store_id]
        """
        unique_users = user_ids.drop_duplicates().reset_index(drop=True)

        # Deterministic assignment using modulo (consistent & reproducible)
        assignments = pd.DataFrame(
            {
                "user_id": unique_users,
                "store_id": unique_users.apply(
                    lambda uid: int(uid) % self.num_stores
                ),
            }
        )

        # Log distribution
        dist = assignments["store_id"].value_counts().sort_index()
        logger.info(
            f"Assigned {len(assignments):,} users to {self.num_stores} stores"
        )
        logger.info(
            f"Users per store: min={dist.min()}, max={dist.max()}, "
            f"mean={dist.mean():.0f}"
        )

        return assignments

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def get_store_summary(
        self, zones_df: pd.DataFrame, assignments_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Merge zone info with user counts for a summary view."""
        user_counts = (
            assignments_df.groupby("store_id")
            .size()
            .reset_index(name="num_users")
        )
        summary = zones_df.merge(user_counts, on="store_id", how="left")
        summary["num_users"] = summary["num_users"].fillna(0).astype(int)
        return summary
