"""
LSTM Demand Forecasting Model
==============================
PyTorch LSTM for sequence-to-sequence demand prediction.
"""

import logging
import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed. LSTM model will not be available.")


# ======================================================================
# PyTorch Model Definition
# ======================================================================
if TORCH_AVAILABLE:
    class LSTMNetwork(nn.Module):
        """Multi-layer LSTM with fully connected output."""

        def __init__(
            self, input_size: int, hidden_size: int, num_layers: int,
            dropout: float
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, 1),
            )

        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            last_hidden = lstm_out[:, -1, :]
            return self.fc(last_hidden).squeeze(-1)


# ======================================================================
# Model Wrapper
# ======================================================================
class LSTMDemandModel:
    """
    LSTM-based demand forecasting model.
    
    Wraps PyTorch LSTM with training loop, prediction, and evaluation.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.model_cfg = config["models"]["lstm"]
        self.name = "LSTM"
        self.model = None
        self._scaler_mean = None
        self._scaler_std = None

        if TORCH_AVAILABLE:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LSTMDemandModel":
        """
        Train the LSTM model.
        
        Parameters
        ----------
        X_train : np.array of shape (n_samples, seq_length, n_features)
        y_train : np.array of shape (n_samples,)
        """
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available. Cannot train LSTM.")
            return self

        # Normalize
        self._scaler_mean = X_train.mean(axis=(0, 1))
        self._scaler_std = X_train.std(axis=(0, 1)) + 1e-8
        X_norm = (X_train - self._scaler_mean) / self._scaler_std

        X_tensor = torch.FloatTensor(X_norm).to(self.device)
        y_tensor = torch.FloatTensor(y_train).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(
            dataset,
            batch_size=self.model_cfg["batch_size"],
            shuffle=True,
        )

        input_size = X_train.shape[2]
        self.model = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.model_cfg["hidden_size"],
            num_layers=self.model_cfg["num_layers"],
            dropout=self.model_cfg["dropout"],
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.model_cfg["learning_rate"]
        )
        criterion = nn.MSELoss()

        self.model.train()
        epochs = self.model_cfg["epochs"]

        for epoch in range(epochs):
            total_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                predictions = self.model(X_batch)
                loss = criterion(predictions, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(
                    f"[{self.name}] Epoch {epoch+1}/{epochs} | "
                    f"Loss: {avg_loss:.4f}"
                )

        logger.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions.
        
        Parameters
        ----------
        X : np.array of shape (n_samples, seq_length, n_features)
        
        Returns
        -------
        np.array of predictions
        """
        if not TORCH_AVAILABLE or self.model is None:
            logger.error("Model not available or not trained.")
            return np.zeros(len(X))

        X_norm = (X - self._scaler_mean) / self._scaler_std
        X_tensor = torch.FloatTensor(X_norm).to(self.device)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy()

        return np.clip(preds, 0, None)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test data.
        
        Returns
        -------
        dict with MAE, RMSE, MAPE
        """
        preds = self.predict(X_test)
        errors = y_test - preds

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        mask = y_test > 0
        mape = (
            np.mean(np.abs(errors[mask]) / y_test[mask]) * 100
            if mask.sum() > 0
            else 0.0
        )

        metrics = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "MAPE": round(mape, 2),
        }
        logger.info(f"[{self.name}] Evaluation: {metrics}")
        return metrics
