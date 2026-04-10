"""
Drift Monitor
==============
Detect concept drift in demand patterns using Evidently.
Monitors for distribution shifts that indicate model staleness.
"""

import logging
import pandas as pd
import numpy as np
import yaml
import json
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    logger.info("Evidently not installed. Drift detection uses statistical fallback.")


class DriftMonitor:
    """
    Monitors demand distribution shifts between reference and current data.
    
    Uses Evidently for comprehensive drift reports when available,
    or a simple KS-test fallback otherwise.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        mon_cfg = config["monitoring"]
        self.confidence = mon_cfg.get("drift_confidence", 0.95)
        self.significance = 1 - self.confidence

    # ------------------------------------------------------------------
    # Evidently-based Drift Detection
    # ------------------------------------------------------------------
    def detect_drift_evidently(
        self, reference_df: pd.DataFrame, current_df: pd.DataFrame,
        output_path: str = None
    ) -> dict:
        """
        Run Evidently data drift report.
        
        Parameters
        ----------
        reference_df : historical/training data
        current_df : recent/production data
        output_path : optional path to save HTML report
        
        Returns
        -------
        dict with drift detection results
        """
        if not EVIDENTLY_AVAILABLE:
            logger.warning("Evidently not installed. Using statistical fallback.")
            return self.detect_drift_statistical(reference_df, current_df)

        # Select numeric columns for drift detection
        numeric_cols = reference_df.select_dtypes(include=[np.number]).columns
        common_cols = [c for c in numeric_cols if c in current_df.columns]

        ref = reference_df[common_cols].copy()
        curr = current_df[common_cols].copy()

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=curr)

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            report.save_html(output_path)
            logger.info(f"Drift report saved to {output_path}")

        # Extract results
        result_json = report.as_dict()
        
        drift_results = {
            "tool": "evidently",
            "num_features": len(common_cols),
            "report": result_json,
        }

        # Try to extract overall drift flag
        try:
            metrics = result_json.get("metrics", [])
            for metric in metrics:
                result = metric.get("result", {})
                if "dataset_drift" in result:
                    drift_results["dataset_drift"] = result["dataset_drift"]
                    drift_results["share_drifted"] = result.get(
                        "share_of_drifted_columns", 0
                    )
                    break
        except Exception:
            pass

        logger.info(f"Evidently drift detection complete: {len(common_cols)} features analyzed")
        return drift_results

    # ------------------------------------------------------------------
    # Statistical Fallback (KS-Test)
    # ------------------------------------------------------------------
    def detect_drift_statistical(
        self, reference_df: pd.DataFrame, current_df: pd.DataFrame
    ) -> dict:
        """
        Kolmogorov-Smirnov test for each numeric feature.
        
        Returns
        -------
        dict with per-feature drift results
        """
        from scipy.stats import ks_2samp

        numeric_cols = reference_df.select_dtypes(include=[np.number]).columns
        common_cols = [c for c in numeric_cols if c in current_df.columns]

        results = {}
        n_drifted = 0

        for col in common_cols:
            ref_values = reference_df[col].dropna().values
            curr_values = current_df[col].dropna().values

            if len(ref_values) < 10 or len(curr_values) < 10:
                continue

            stat, p_value = ks_2samp(ref_values, curr_values)
            is_drifted = p_value < self.significance

            results[col] = {
                "ks_statistic": round(stat, 4),
                "p_value": round(p_value, 6),
                "is_drifted": is_drifted,
            }

            if is_drifted:
                n_drifted += 1

        drift_results = {
            "tool": "ks_test",
            "num_features": len(results),
            "num_drifted": n_drifted,
            "share_drifted": round(n_drifted / max(len(results), 1), 3),
            "dataset_drift": n_drifted > len(results) * 0.5,
            "feature_results": results,
        }

        logger.info(
            f"Statistical drift detection: "
            f"{n_drifted}/{len(results)} features drifted "
            f"(threshold p<{self.significance})"
        )
        return drift_results

    # ------------------------------------------------------------------
    # Demand-Specific Drift Check
    # ------------------------------------------------------------------
    def check_demand_drift(
        self, historical_demand: pd.Series, recent_demand: pd.Series
    ) -> dict:
        """
        Quick check if demand distribution has shifted significantly.
        
        Parameters
        ----------
        historical_demand : demand values from training period
        recent_demand : demand values from recent window
        """
        from scipy.stats import ks_2samp

        stat, p_value = ks_2samp(
            historical_demand.dropna().values,
            recent_demand.dropna().values,
        )

        is_drifted = p_value < self.significance
        result = {
            "ks_statistic": round(stat, 4),
            "p_value": round(p_value, 6),
            "is_drifted": is_drifted,
            "historical_mean": round(historical_demand.mean(), 2),
            "recent_mean": round(recent_demand.mean(), 2),
            "mean_shift_pct": round(
                abs(recent_demand.mean() - historical_demand.mean())
                / max(historical_demand.mean(), 0.01) * 100, 1
            ),
        }

        status = "⚠️ DRIFT DETECTED" if is_drifted else "✅ No drift"
        logger.info(f"Demand drift check: {status} (p={p_value:.4f})")
        return result
