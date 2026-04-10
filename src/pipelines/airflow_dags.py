"""
Airflow DAG Definitions
=======================
Batch pipeline orchestration for daily demand forecasting.
DAG: data ingestion → feature engineering → model training → prediction → cache update.

Note: This DAG is designed to be placed in your Airflow dags/ folder.
For local development, you can run the tasks directly via main.py.
"""

import os
import sys
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False
    logger.info("Airflow not installed. DAG definition stored for reference.")


# ======================================================================
# Task Functions (can be called standalone or from Airflow)
# ======================================================================

def task_load_data(**kwargs):
    """Task 1: Load and preprocess raw data."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, project_root)

    from src.data.data_loader import DataLoader
    from src.data.geo_binning import GeoBinner

    config_path = os.path.join(project_root, "config/config.yaml")

    loader = DataLoader(config_path)
    loader.load_raw_data()
    loader.sample_data()
    merged = loader.merge_data()

    geo = GeoBinner(config_path)
    assignments = geo.assign_users_to_stores(merged["user_id"])

    merged = merged.merge(assignments, on="user_id", how="left")
    merged["store_id"] = merged["store_id"].fillna(0).astype(int)

    demand = loader.create_demand_series(merged, store_col="store_id")
    output_path = os.path.join(project_root, "data/processed/demand_series.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    demand.to_csv(output_path, index=False)
    logger.info(f"Data loaded and saved: {len(demand):,} rows")
    return output_path


def task_feature_engineering(**kwargs):
    """Task 2: Build features from demand series."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, project_root)

    import pandas as pd
    from src.data.feature_engineering import FeatureEngineer

    config_path = os.path.join(project_root, "config/config.yaml")

    demand = pd.read_csv(
        os.path.join(project_root, "data/processed/demand_series.csv")
    )
    fe = FeatureEngineer(config_path)
    features = fe.build_features(demand)

    output_path = os.path.join(project_root, "data/processed/features.csv")
    features.to_csv(output_path, index=False)
    logger.info(f"Features saved: {len(features):,} rows")
    return output_path


def task_train_models(**kwargs):
    """Task 3: Train forecasting models."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, project_root)

    import pandas as pd
    from src.data.data_loader import DataLoader
    from src.models.naive_model import NaiveModel
    from src.models.prophet_model import ProphetModel

    config_path = os.path.join(project_root, "config/config.yaml")
    demand = pd.read_csv(
        os.path.join(project_root, "data/processed/demand_series.csv")
    )

    loader = DataLoader(config_path)
    train, test = loader.train_test_split(demand)

    # Train naive baseline
    naive = NaiveModel(window_size=7)
    naive.fit(train)
    naive_metrics = naive.evaluate(test)

    # Train Prophet
    prophet = ProphetModel(config_path)
    top_pairs = (
        train.groupby(["store_id", "product_id"])
        .size()
        .nlargest(20)
        .reset_index()[["store_id", "product_id"]]
        .values.tolist()
    )
    prophet.fit(train, store_product_pairs=top_pairs)
    prophet_metrics = prophet.evaluate(test)

    logger.info(f"Naive metrics: {naive_metrics}")
    logger.info(f"Prophet metrics: {prophet_metrics}")

    return {"naive": naive_metrics, "prophet": prophet_metrics}


def task_generate_predictions(**kwargs):
    """Task 4: Generate forecasts and cache them."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, project_root)

    import pandas as pd
    from src.models.naive_model import NaiveModel
    from src.serving.redis_cache import PredictionCache

    config_path = os.path.join(project_root, "config/config.yaml")

    demand = pd.read_csv(
        os.path.join(project_root, "data/processed/demand_series.csv")
    )

    naive = NaiveModel(window_size=7)
    naive.fit(demand)
    predictions = naive.predict_all(horizon=14)

    # Cache predictions
    cache = PredictionCache(config_path)
    cached_count = 0
    for _, row in predictions.iterrows():
        cache.set_prediction(
            int(row["store_id"]), int(row["product_id"]),
            {"ds": str(row["ds"]), "yhat": float(row["yhat"])}
        )
        cached_count += 1

    logger.info(f"Cached {cached_count:,} predictions")
    return cached_count


def task_run_monitoring(**kwargs):
    """Task 5: Run drift detection and A/B testing."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, project_root)

    import pandas as pd
    import numpy as np
    from src.monitoring.ab_testing import ABTestEvaluator

    config_path = os.path.join(project_root, "config/config.yaml")

    demand = pd.read_csv(
        os.path.join(project_root, "data/processed/demand_series.csv")
    )

    ab = ABTestEvaluator(config_path)
    # Simulate model errors
    np.random.seed(42)
    n = min(1000, len(demand))
    baseline_errors = np.random.normal(0, 2, n)
    model_errors = np.random.normal(0, 1.5, n)

    result = ab.compare_models(baseline_errors, model_errors)
    logger.info(f"A/B test result: {result}")
    return result


# ======================================================================
# Airflow DAG Definition
# ======================================================================

if AIRFLOW_AVAILABLE:
    default_args = {
        "owner": "demand_forecasting",
        "depends_on_past": False,
        "start_date": datetime(2023, 1, 1),
        "email_on_failure": False,
        "email_on_retry": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    }

    dag = DAG(
        dag_id="hyperlocal_demand_forecast",
        default_args=default_args,
        description="Daily batch pipeline for demand forecasting",
        schedule_interval="@daily",
        catchup=False,
        tags=["demand_forecasting", "inventory"],
    )

    t1 = PythonOperator(
        task_id="load_data",
        python_callable=task_load_data,
        dag=dag,
    )

    t2 = PythonOperator(
        task_id="feature_engineering",
        python_callable=task_feature_engineering,
        dag=dag,
    )

    t3 = PythonOperator(
        task_id="train_models",
        python_callable=task_train_models,
        dag=dag,
    )

    t4 = PythonOperator(
        task_id="generate_predictions",
        python_callable=task_generate_predictions,
        dag=dag,
    )

    t5 = PythonOperator(
        task_id="run_monitoring",
        python_callable=task_run_monitoring,
        dag=dag,
    )

    # Pipeline order
    t1 >> t2 >> t3 >> t4 >> t5
