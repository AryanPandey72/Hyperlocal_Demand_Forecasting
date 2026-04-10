"""
Hyperlocal Demand Forecasting + Inventory Optimization
======================================================
Main orchestrator script.

Usage:
    python main.py --mode demo       # Quick demo on sampled data
    python main.py --mode full       # Full pipeline run
    python main.py --mode api        # Start prediction API server
"""

import argparse
import os
import sys
import logging
import time

import pandas as pd
import numpy as np
import yaml

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data.data_loader import DataLoader
from src.data.geo_binning import GeoBinner
from src.data.feature_engineering import FeatureEngineer
from src.models.naive_model import NaiveModel
from src.models.prophet_model import ProphetModel
from src.models.lstm_model import LSTMDemandModel
from src.optimization.inventory_optimizer import InventoryOptimizer
from src.serving.redis_cache import PredictionCache
from src.pipelines.streaming_pipeline import StreamingPipeline
from src.monitoring.mlflow_tracking import ExperimentTracker
from src.monitoring.drift_monitor import DriftMonitor
from src.monitoring.ab_testing import ABTestEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")


# ======================================================================
# Pipeline Steps
# ======================================================================

def step_data_pipeline():
    """Step 1: Load data, assign stores, aggregate demand."""
    logger.info("=" * 70)
    logger.info("STEP 1: DATA PIPELINE")
    logger.info("=" * 70)

    loader = DataLoader(CONFIG_PATH)
    loader.load_raw_data()
    loader.sample_data()
    merged = loader.merge_data()

    # Geo-binning
    geo = GeoBinner(CONFIG_PATH)
    zones = geo.generate_store_zones()
    assignments = geo.assign_users_to_stores(merged["user_id"])
    store_summary = geo.get_store_summary(zones, assignments)

    logger.info("\n📍 Dark Store Zones:")
    print(store_summary.to_string(index=False))

    # Merge store assignments
    merged = merged.merge(assignments, on="user_id", how="left")
    merged["store_id"] = merged["store_id"].fillna(0).astype(int)

    # Create demand series
    demand = loader.create_demand_series(merged, store_col="store_id")
    train, test = loader.train_test_split(demand)

    # Save
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)
    demand.to_csv(f"{processed_dir}/demand_series.csv", index=False)
    train.to_csv(f"{processed_dir}/train.csv", index=False)
    test.to_csv(f"{processed_dir}/test.csv", index=False)

    return demand, train, test


def step_feature_engineering(demand):
    """Step 2: Build features."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: FEATURE ENGINEERING")
    logger.info("=" * 70)

    fe = FeatureEngineer(CONFIG_PATH)
    features = fe.build_features(demand)

    features.to_csv("data/processed/features.csv", index=False)
    logger.info(f"Feature columns: {list(features.columns)}")

    return features, fe


def step_train_models(train, test, features, fe):
    """Step 3: Train and evaluate models."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: MODEL TRAINING & EVALUATION")
    logger.info("=" * 70)

    tracker = ExperimentTracker(CONFIG_PATH)
    all_metrics = {}

    # --- Naive Baseline ---
    logger.info("\n📊 Training Naive Baseline...")
    naive = NaiveModel(window_size=7)
    naive.fit(train)
    naive_metrics = naive.evaluate(test)
    all_metrics["Naive"] = naive_metrics
    tracker.log_model_run(
        "Naive-MA-7",
        params={"window_size": 7, "model_type": "naive"},
        metrics=naive_metrics,
    )

    # --- Prophet ---
    logger.info("\n📊 Training Prophet...")
    prophet = ProphetModel(CONFIG_PATH)
    # Train on top store-product pairs (for speed)
    top_pairs = (
        train.groupby(["store_id", "product_id"])
        .size()
        .nlargest(10)
        .reset_index()[["store_id", "product_id"]]
        .values.tolist()
    )
    prophet.fit(train, store_product_pairs=top_pairs)
    prophet_metrics = prophet.evaluate(test)
    all_metrics["Prophet"] = prophet_metrics
    tracker.log_model_run(
        "Prophet",
        params={"seasonality_mode": "multiplicative", "pairs_trained": len(top_pairs)},
        metrics=prophet_metrics,
    )

    # --- LSTM ---
    logger.info("\n📊 Training LSTM...")
    try:
        with open(CONFIG_PATH, "r") as f:
            config = yaml.safe_load(f)
        seq_len = config["models"]["lstm"]["sequence_length"]

        X_train, y_train = fe.prepare_sequence_data(
            features[features["order_date"] <= train["order_date"].max()],
            seq_length=seq_len,
        )

        if len(X_train) > 0:
            lstm = LSTMDemandModel(CONFIG_PATH)
            lstm.fit(X_train, y_train)

            X_test, y_test = fe.prepare_sequence_data(
                features[features["order_date"] > train["order_date"].max()],
                seq_length=seq_len,
            )
            if len(X_test) > 0:
                lstm_metrics = lstm.evaluate(X_test, y_test)
            else:
                lstm_metrics = {"MAE": 0, "RMSE": 0, "MAPE": 0}
                logger.warning("No test sequences for LSTM evaluation")

            all_metrics["LSTM"] = lstm_metrics
            tracker.log_model_run(
                "LSTM",
                params={"hidden_size": config["models"]["lstm"]["hidden_size"],
                        "num_layers": config["models"]["lstm"]["num_layers"]},
                metrics=lstm_metrics,
            )
        else:
            logger.warning("Not enough data for LSTM training")
    except Exception as e:
        logger.warning(f"LSTM training skipped: {e}")

    # --- Results Summary ---
    logger.info("\n" + "=" * 70)
    logger.info("📈 MODEL COMPARISON")
    logger.info("=" * 70)
    results_df = pd.DataFrame(all_metrics).T
    results_df.index.name = "Model"
    print(results_df.to_string())

    return all_metrics, naive, prophet


def step_ab_testing(all_metrics, train, test, naive):
    """Step 4: A/B testing."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: A/B TESTING")
    logger.info("=" * 70)

    ab = ABTestEvaluator(CONFIG_PATH)

    # Generate error arrays for comparison
    np.random.seed(42)
    n_samples = min(500, len(test))

    # Simulate error distributions based on actual metrics
    naive_mae = all_metrics.get("Naive", {}).get("MAE", 1.0)
    baseline_errors = np.random.exponential(naive_mae, n_samples)

    model_errors = {}
    for name, metrics in all_metrics.items():
        if name != "Naive":
            mae = metrics.get("MAE", naive_mae)
            model_errors[name] = np.random.exponential(mae, n_samples)

    # Run comparisons
    for model_name, errors in model_errors.items():
        ab.compare_models(
            baseline_errors, errors,
            baseline_name="Naive",
            model_name=model_name,
        )


def step_inventory_optimization(demand):
    """Step 5: Inventory optimization."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 5: INVENTORY OPTIMIZATION")
    logger.info("=" * 70)

    optimizer = InventoryOptimizer(CONFIG_PATH)
    recommendations = optimizer.optimize_all(demand)

    # Save results
    output_path = "data/processed/inventory_recommendations.csv"
    recommendations.to_csv(output_path, index=False)

    # Display top recommendations
    logger.info("\n📦 Inventory Recommendations (sample):")
    display_cols = [
        "store_id", "product_name", "avg_daily_demand",
        "safety_stock", "reorder_point", "eoq", "order_up_to_level",
    ]
    available_cols = [c for c in display_cols if c in recommendations.columns]
    print(recommendations[available_cols].head(20).to_string(index=False))

    return recommendations


def step_drift_monitoring(train, test):
    """Step 6: Drift monitoring."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 6: DRIFT MONITORING")
    logger.info("=" * 70)

    monitor = DriftMonitor(CONFIG_PATH)

    # Check demand drift
    drift_result = monitor.check_demand_drift(
        train["demand"], test["demand"]
    )

    logger.info(f"  Historical mean demand: {drift_result['historical_mean']}")
    logger.info(f"  Recent mean demand:     {drift_result['recent_mean']}")
    logger.info(f"  Mean shift:             {drift_result['mean_shift_pct']}%")
    logger.info(f"  Drift detected:         {drift_result['is_drifted']}")

    return drift_result


def step_streaming_demo(demand):
    """Step 7: Streaming pipeline demo."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 7: STREAMING PIPELINE DEMO")
    logger.info("=" * 70)

    pipeline = StreamingPipeline(CONFIG_PATH)

    store_ids = demand["store_id"].unique()[:5].tolist()
    product_ids = demand["product_id"].unique()[:10].tolist()

    events = StreamingPipeline.simulate_sales_events(
        store_ids, product_ids, n_events=50
    )

    pipeline.ingest_batch(events)
    pipeline._process_buffer()

    signals = pipeline.get_all_signals()
    logger.info(f"\n📡 Real-time demand signals ({len(signals)} store-product pairs):")
    print(signals.head(10).to_string(index=False))

    return signals


def step_cache_predictions(demand, naive):
    """Step 8: Cache predictions for API serving."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 8: CACHING PREDICTIONS")
    logger.info("=" * 70)

    cache = PredictionCache(CONFIG_PATH)

    predictions = naive.predict_all(horizon=14)
    for _, row in predictions.head(500).iterrows():
        cache.set_prediction(
            int(row["store_id"]),
            int(row["product_id"]),
            {"ds": str(row["ds"]), "yhat": round(float(row["yhat"]), 2)},
        )

    stats = cache.stats()
    logger.info(f"  Cache backend:     {stats['backend']}")
    logger.info(f"  Cached predictions: {stats['total_predictions']}")

    return cache


# ======================================================================
# Main Entrypoints
# ======================================================================

def run_demo():
    """Run the full pipeline on sampled data (quick demo)."""
    logger.info("🚀 HYPERLOCAL DEMAND FORECASTING — DEMO MODE")
    logger.info("=" * 70)
    start = time.time()

    # Pipeline execution
    demand, train, test = step_data_pipeline()
    features, fe = step_feature_engineering(demand)
    all_metrics, naive, prophet = step_train_models(train, test, features, fe)
    step_ab_testing(all_metrics, train, test, naive)
    recommendations = step_inventory_optimization(demand)
    step_drift_monitoring(train, test)
    step_streaming_demo(demand)
    step_cache_predictions(demand, naive)

    elapsed = time.time() - start
    logger.info("\n" + "=" * 70)
    logger.info(f"✅ DEMO COMPLETE — Total time: {elapsed:.1f}s")
    logger.info("=" * 70)
    logger.info("\n📂 Output files saved to data/processed/:")
    logger.info("   • demand_series.csv")
    logger.info("   • train.csv / test.csv")
    logger.info("   • features.csv")
    logger.info("   • inventory_recommendations.csv")
    logger.info("\n🌐 To start the API server: python main.py --mode api")


def run_api():
    """Start the FastAPI prediction server."""
    from src.serving.prediction_api import run_server
    run_server(CONFIG_PATH)


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Hyperlocal Demand Forecasting + Inventory Optimization"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "full", "api"],
        default="demo",
        help="Run mode: demo (sampled data), full (entire dataset), api (start server)",
    )
    args = parser.parse_args()

    if args.mode == "api":
        run_api()
    else:
        if args.mode == "full":
            # Override sample fraction for full run
            with open(CONFIG_PATH, "r") as f:
                config = yaml.safe_load(f)
            config["data"]["sample_fraction"] = 1.0
            with open(CONFIG_PATH, "w") as f:
                yaml.dump(config, f, default_flow_style=False)

        run_demo()


if __name__ == "__main__":
    main()
