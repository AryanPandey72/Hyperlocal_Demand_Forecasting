"""
Streaming Pipeline
==================
Near real-time sales event processing for demand signal updates.
Simulates a streaming ingestion pipeline using an in-memory queue.

In production, this would use Kafka/Kinesis for event ingestion.
"""

import logging
import time
import threading
import queue
import json
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StreamingPipeline:
    """
    Simulated streaming pipeline for near real-time demand updates.
    
    Architecture:
    - Event Queue: receives sale events (store_id, product_id, quantity, timestamp)
    - Buffer: accumulates events over a configurable interval
    - Processor: aggregates buffered events and updates demand signals
    - Trigger: optionally triggers re-prediction when demand shifts significantly
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        stream_cfg = config.get("streaming", {})
        self.batch_interval = stream_cfg.get("batch_interval_seconds", 60)
        self.buffer_size = stream_cfg.get("buffer_size", 1000)

        self._event_queue = queue.Queue(maxsize=self.buffer_size)
        self._demand_accumulator = defaultdict(float)
        self._event_count = 0
        self._running = False
        self._process_thread = None
        self._callbacks = []

    # ------------------------------------------------------------------
    # Event Ingestion
    # ------------------------------------------------------------------
    def ingest_event(self, event: dict):
        """
        Add a sale event to the processing queue.
        
        Parameters
        ----------
        event : dict with keys:
            store_id, product_id, quantity, timestamp
        """
        required = ["store_id", "product_id", "quantity"]
        for key in required:
            if key not in event:
                raise ValueError(f"Event missing required key: {key}")

        if "timestamp" not in event:
            event["timestamp"] = datetime.now().isoformat()

        try:
            self._event_queue.put_nowait(event)
            self._event_count += 1
        except queue.Full:
            logger.warning("Event queue full. Dropping event.")

    def ingest_batch(self, events: list):
        """Ingest multiple events at once."""
        for event in events:
            self.ingest_event(event)
        logger.info(f"Ingested batch of {len(events)} events")

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def _process_buffer(self):
        """Drain the queue and aggregate events."""
        batch = []
        while not self._event_queue.empty():
            try:
                event = self._event_queue.get_nowait()
                batch.append(event)
            except queue.Empty:
                break

        if not batch:
            return

        # Aggregate demand by store-product
        for event in batch:
            key = (event["store_id"], event["product_id"])
            self._demand_accumulator[key] += event["quantity"]

        logger.info(
            f"Processed {len(batch)} events | "
            f"Active store-products: {len(self._demand_accumulator)}"
        )

        # Trigger callbacks (e.g., re-prediction, alerting)
        for callback in self._callbacks:
            try:
                callback(batch, dict(self._demand_accumulator))
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def _run_loop(self):
        """Background processing loop."""
        logger.info(
            f"Streaming pipeline started "
            f"(interval={self.batch_interval}s)"
        )
        while self._running:
            time.sleep(self.batch_interval)
            self._process_buffer()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self):
        """Start the background processing thread."""
        if self._running:
            logger.warning("Pipeline already running.")
            return

        self._running = True
        self._process_thread = threading.Thread(
            target=self._run_loop, daemon=True
        )
        self._process_thread.start()
        logger.info("Streaming pipeline started.")

    def stop(self):
        """Stop the pipeline and process remaining events."""
        self._running = False
        self._process_buffer()  # Flush remaining
        if self._process_thread:
            self._process_thread.join(timeout=5)
        logger.info(
            f"Streaming pipeline stopped. "
            f"Total events processed: {self._event_count}"
        )

    def register_callback(self, callback):
        """
        Register a callback for each processed batch.
        
        callback(batch: list[dict], accumulator: dict) -> None
        """
        self._callbacks.append(callback)

    # ------------------------------------------------------------------
    # Demand Signal Access
    # ------------------------------------------------------------------
    def get_demand_signal(self, store_id: int, product_id: int) -> float:
        """Get accumulated demand for a store-product pair."""
        return self._demand_accumulator.get((store_id, product_id), 0.0)

    def get_all_signals(self) -> pd.DataFrame:
        """Get all accumulated demand signals as a DataFrame."""
        if not self._demand_accumulator:
            return pd.DataFrame(columns=["store_id", "product_id", "demand"])

        records = [
            {"store_id": k[0], "product_id": k[1], "demand": v}
            for k, v in self._demand_accumulator.items()
        ]
        return pd.DataFrame(records)

    def reset_accumulator(self):
        """Reset demand accumulator (e.g., at end of day)."""
        self._demand_accumulator.clear()
        logger.info("Demand accumulator reset.")

    # ------------------------------------------------------------------
    # Simulation Helper
    # ------------------------------------------------------------------
    @staticmethod
    def simulate_sales_events(
        store_ids: list, product_ids: list, n_events: int = 100,
        seed: int = 42
    ) -> list:
        """
        Generate synthetic sale events for testing.
        
        Returns list of event dicts.
        """
        np.random.seed(seed)
        events = []
        for _ in range(n_events):
            events.append(
                {
                    "store_id": int(np.random.choice(store_ids)),
                    "product_id": int(np.random.choice(product_ids)),
                    "quantity": int(np.random.poisson(3) + 1),
                    "timestamp": datetime.now().isoformat(),
                }
            )
        return events
