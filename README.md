<<<<<<< HEAD
# Hyperlocal_Demand_Forecasting
=======
# Hyperlocal Demand Forecasting + Inventory Optimization

Predict product demand per dark store location and optimize inventory levels using the Instacart Market Basket dataset.

## 🎯 Project Overview

| Capability | Implementation |
|------------|---------------|
| **Forecasting** | Prophet, LSTM, Temporal Fusion Transformer |
| **Spatial Data** | H3 hex-based geo-clusters (simulated dark stores) |
| **Real-Time System** | Streaming pipeline + FastAPI server |
| **Monitoring** | Evidently drift detection + MLflow tracking |
| **A/B Testing** | Statistical model comparison (Welch's t-test) |
| **High Throughput** | Redis-cached predictions + batch inference |

## 📁 Project Structure

```
Operations_Project/
├── config/
│   └── config.yaml                 # Central configuration
├── data/
│   ├── aisles.csv                  # Instacart aisles
│   ├── departments.csv             # Product departments
│   ├── products.csv                # Product catalog
│   ├── orders.csv                  # Order metadata
│   ├── order_products__prior.csv   # Prior order items
│   ├── order_products__train.csv   # Train order items
│   └── processed/                  # Generated outputs
├── src/
│   ├── data/
│   │   ├── data_loader.py          # Data loading & preprocessing
│   │   ├── geo_binning.py          # H3 dark store zone assignment
│   │   └── feature_engineering.py  # Lag, rolling, calendar features
│   ├── models/
│   │   ├── naive_model.py          # Moving average baseline
│   │   ├── prophet_model.py        # Facebook Prophet
│   │   ├── lstm_model.py           # PyTorch LSTM
│   │   └── tft_model.py            # Temporal Fusion Transformer
│   ├── pipelines/
│   │   ├── airflow_dags.py         # Airflow DAG definitions
│   │   └── streaming_pipeline.py   # Real-time event processing
│   ├── serving/
│   │   ├── redis_cache.py          # Prediction caching
│   │   └── prediction_api.py       # FastAPI REST API
│   ├── optimization/
│   │   └── inventory_optimizer.py  # Safety stock, EOQ, reorder point
│   └── monitoring/
│       ├── mlflow_tracking.py      # Experiment tracking
│       ├── drift_monitor.py        # Concept drift detection
│       └── ab_testing.py           # Statistical model comparison
├── main.py                         # Pipeline orchestrator
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

## 🚀 Quick Start

### 1. Set Up Environment

```bash
cd e:\Operations_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Demo Pipeline

```bash
python main.py --mode demo
```

This runs the full pipeline on a sampled subset (5% of users) and outputs:
- Demand forecasts per store per product
- Model comparison (Naive vs Prophet vs LSTM)
- A/B test results
- Inventory optimization recommendations
- Drift monitoring report

### 3. Start Prediction API

```bash
python main.py --mode api
```

Endpoints:
- `GET /health` — Health check
- `GET /predict/{store_id}/{product_id}` — Single prediction
- `POST /predict/batch` — Batch predictions
- `GET /stores` — List stores with cached predictions

### 4. Run Full Pipeline (entire dataset)

```bash
python main.py --mode full
```

## 🛠️ Tech Stack

- **Forecasting**: Prophet, PyTorch (LSTM), pytorch-forecasting (TFT)
- **Geo-Binning**: H3 (Uber's hexagonal grid)
- **Orchestration**: Apache Airflow
- **Serving**: FastAPI + Redis
- **Tracking**: MLflow
- **Monitoring**: Evidently
- **Optimization**: SciPy (statistics for inventory models)

## 📊 Output Files

After running the pipeline, check `data/processed/` for:

| File | Description |
|------|------------|
| `demand_series.csv` | Daily demand per store per product |
| `train.csv` / `test.csv` | Temporal train/test split |
| `features.csv` | Engineered features for ML models |
| `inventory_recommendations.csv` | Safety stock, reorder points, EOQ per product |

## 📈 Models

| Model | Type | Use Case |
|-------|------|----------|
| **Naive MA** | Moving Average | Baseline for A/B testing |
| **Prophet** | Additive/Multiplicative | Trend + seasonality capture |
| **LSTM** | Deep Learning | Complex temporal patterns |
| **TFT** | Transformer | Multi-horizon + feature importance |
>>>>>>> 76b86ed (Initial commit: Hyperlocal Demand Forecasting + Inventory Optimization project)
