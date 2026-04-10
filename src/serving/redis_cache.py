"""
Redis Prediction Cache
======================
Fast prediction lookup using Redis (with in-memory dict fallback).
Caches demand forecasts for rapid serving via the API.
"""

import json
import logging
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class PredictionCache:
    """
    Prediction cache with Redis backend and in-memory fallback.
    
    Keys are formatted as: pred:{store_id}:{product_id}
    Values are JSON-encoded prediction dicts.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.serve_cfg = config["serving"]
        self.ttl = self.serve_cfg.get("cache_ttl_seconds", 3600)

        self._redis = None
        self._fallback = {}

        if REDIS_AVAILABLE:
            try:
                self._redis = redis.Redis(
                    host=self.serve_cfg["redis_host"],
                    port=self.serve_cfg["redis_port"],
                    db=self.serve_cfg["redis_db"],
                    decode_responses=True,
                    socket_connect_timeout=2,
                )
                self._redis.ping()
                logger.info(
                    f"Connected to Redis at "
                    f"{self.serve_cfg['redis_host']}:{self.serve_cfg['redis_port']}"
                )
            except (redis.ConnectionError, redis.TimeoutError):
                logger.warning(
                    "Redis unavailable. Using in-memory fallback cache."
                )
                self._redis = None
        else:
            logger.info("redis-py not installed. Using in-memory fallback cache.")

    # ------------------------------------------------------------------
    # Key formatting
    # ------------------------------------------------------------------
    @staticmethod
    def _make_key(store_id: int, product_id: int) -> str:
        return f"pred:{store_id}:{product_id}"

    # ------------------------------------------------------------------
    # Set / Get / Delete
    # ------------------------------------------------------------------
    def set_prediction(
        self, store_id: int, product_id: int, prediction: dict
    ):
        """Cache a prediction for a store-product pair."""
        key = self._make_key(store_id, product_id)
        value = json.dumps(prediction)

        if self._redis:
            self._redis.setex(key, self.ttl, value)
        else:
            self._fallback[key] = value

    def get_prediction(
        self, store_id: int, product_id: int
    ) -> dict | None:
        """Retrieve a cached prediction."""
        key = self._make_key(store_id, product_id)

        if self._redis:
            value = self._redis.get(key)
        else:
            value = self._fallback.get(key)

        if value:
            return json.loads(value)
        return None

    def delete_prediction(self, store_id: int, product_id: int):
        """Remove a cached prediction."""
        key = self._make_key(store_id, product_id)
        if self._redis:
            self._redis.delete(key)
        else:
            self._fallback.pop(key, None)

    # ------------------------------------------------------------------
    # Bulk Operations
    # ------------------------------------------------------------------
    def set_batch(self, predictions: list):
        """
        Cache multiple predictions at once.
        
        Parameters
        ----------
        predictions : list of dicts with keys:
            store_id, product_id, and prediction data
        """
        count = 0
        if self._redis:
            pipe = self._redis.pipeline()
            for pred in predictions:
                key = self._make_key(pred["store_id"], pred["product_id"])
                value = json.dumps(
                    {k: v for k, v in pred.items()
                     if k not in ("store_id", "product_id")}
                )
                pipe.setex(key, self.ttl, value)
                count += 1
            pipe.execute()
        else:
            for pred in predictions:
                key = self._make_key(pred["store_id"], pred["product_id"])
                value = json.dumps(
                    {k: v for k, v in pred.items()
                     if k not in ("store_id", "product_id")}
                )
                self._fallback[key] = value
                count += 1

        logger.info(f"Cached {count} predictions")

    def get_all_keys(self) -> list:
        """List all cached prediction keys."""
        if self._redis:
            return self._redis.keys("pred:*")
        return list(self._fallback.keys())

    def flush(self):
        """Clear all cached predictions."""
        if self._redis:
            keys = self._redis.keys("pred:*")
            if keys:
                self._redis.delete(*keys)
        else:
            self._fallback.clear()
        logger.info("Cache flushed.")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Get cache statistics."""
        keys = self.get_all_keys()
        return {
            "backend": "redis" if self._redis else "in-memory",
            "total_predictions": len(keys),
            "ttl_seconds": self.ttl,
        }
