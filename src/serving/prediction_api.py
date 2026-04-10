"""
Prediction API Server
=====================
FastAPI-based REST API for serving demand forecasts.
Supports single and batch prediction endpoints.
"""

import logging
import yaml
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    logger.warning("FastAPI not installed. API server will not be available.")

from src.serving.redis_cache import PredictionCache


# ======================================================================
# Request / Response Models
# ======================================================================
if FASTAPI_AVAILABLE:
    class PredictionRequest(BaseModel):
        store_id: int
        product_id: int
        horizon: int = 14

    class BatchPredictionRequest(BaseModel):
        requests: list[PredictionRequest]

    class PredictionResponse(BaseModel):
        store_id: int
        product_id: int
        prediction: dict | None
        source: str  # "cache" or "model"

    class HealthResponse(BaseModel):
        status: str
        cache_stats: dict


# ======================================================================
# App Factory
# ======================================================================
def create_app(config_path: str = "config/config.yaml") -> "FastAPI":
    """Create and configure the FastAPI application."""
    if not FASTAPI_AVAILABLE:
        logger.error("FastAPI not installed. Cannot create app.")
        return None

    app = FastAPI(
        title="Hyperlocal Demand Forecast API",
        description="Real-time demand predictions per dark store and product",
        version="1.0.0",
    )

    cache = PredictionCache(config_path)

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check with cache stats."""
        return HealthResponse(
            status="healthy",
            cache_stats=cache.stats(),
        )

    @app.get("/predict/{store_id}/{product_id}")
    async def get_prediction(store_id: int, product_id: int):
        """Get demand prediction for a specific store-product pair."""
        prediction = cache.get_prediction(store_id, product_id)

        if prediction is None:
            raise HTTPException(
                status_code=404,
                detail=f"No prediction found for store={store_id}, "
                       f"product={product_id}. Run the pipeline first.",
            )

        return {
            "store_id": store_id,
            "product_id": product_id,
            "prediction": prediction,
            "source": "cache",
        }

    @app.post("/predict/batch")
    async def batch_prediction(request: BatchPredictionRequest):
        """Get predictions for multiple store-product pairs."""
        results = []
        for req in request.requests:
            pred = cache.get_prediction(req.store_id, req.product_id)
            results.append(
                {
                    "store_id": req.store_id,
                    "product_id": req.product_id,
                    "prediction": pred,
                    "source": "cache" if pred else "not_found",
                }
            )
        return {"predictions": results}

    @app.get("/stores")
    async def list_stores():
        """List all stores with cached predictions."""
        keys = cache.get_all_keys()
        stores = set()
        for key in keys:
            parts = key.split(":") if isinstance(key, str) else key.decode().split(":")
            if len(parts) == 3:
                stores.add(int(parts[1]))
        return {"stores": sorted(stores), "count": len(stores)}

    @app.get("/cache/stats")
    async def cache_stats():
        """Get cache statistics."""
        return cache.stats()

    @app.post("/cache/flush")
    async def flush_cache():
        """Flush all cached predictions."""
        cache.flush()
        return {"status": "flushed"}

    return app


# ======================================================================
# Run Standalone
# ======================================================================
def run_server(config_path: str = "config/config.yaml"):
    """Run the API server using uvicorn."""
    try:
        import uvicorn
    except ImportError:
        logger.error("uvicorn not installed. Cannot start server.")
        return

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    host = config["serving"]["api_host"]
    port = config["serving"]["api_port"]

    app = create_app(config_path)
    if app:
        logger.info(f"Starting API server on {host}:{port}")
        uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
