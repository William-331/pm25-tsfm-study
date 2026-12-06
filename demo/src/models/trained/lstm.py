"""Target-only LSTM-MSE forecaster for development experiments.

The model receives Training only through ``fit`` and receives one read-only
72-hour context per forecast origin through ``predict``. It does not load files
or access the data-access layer. Each horizon has a separate direct-output
LSTM, making horizon selection explicit and preventing future target leakage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class LSTMSettings:
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 0.001
    epochs: int = 30
    batch_size: int = 128
    seed: int = 3003


class _LSTMRegressor(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(values)
        return self.output(sequence[:, -1, :]).squeeze(-1)


class LSTMMSERowForecaster:
    """One direct LSTM-MSE model for one forecast horizon."""

    def __init__(self, settings: LSTMSettings) -> None:
        self.settings = settings
        self.network: _LSTMRegressor | None = None
        self.training_loss: list[float] = []
        self.mean = 0.0
        self.scale = 1.0

    def fit(self, contexts: np.ndarray, targets: np.ndarray) -> "LSTMMSERowForecaster":
        x = np.asarray(contexts, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        if not valid.any():
            raise ValueError("No finite training samples")
        x = x[valid]
        y = y[valid]
        if x.ndim != 2 or x.shape[1] != 72:
            raise ValueError("LSTM expects complete 72-hour contexts")

        # Standardize with Training statistics only; an unscaled LSTM cannot
        # reach high PM2.5 values because its hidden state is bounded.
        self.mean = float(x.mean())
        self.scale = float(x.std()) or 1.0
        x = (x - self.mean) / self.scale
        y = (y - self.mean) / self.scale

        torch.manual_seed(self.settings.seed)
        self.network = _LSTMRegressor(
            self.settings.hidden_size, self.settings.num_layers, self.settings.dropout
        )
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.settings.learning_rate)
        loss_fn = nn.MSELoss()
        features = torch.from_numpy(x[:, :, None])
        labels = torch.from_numpy(y)
        generator = torch.Generator().manual_seed(self.settings.seed)
        self.training_loss = []
        for _ in range(self.settings.epochs):
            order = torch.randperm(len(features), generator=generator)
            self.network.train()
            total = 0.0
            for start in range(0, len(order), self.settings.batch_size):
                batch = order[start : start + self.settings.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.network(features[batch]), labels[batch])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            self.training_loss.append(total / len(features))
        return self

    def predict(self, contexts: np.ndarray) -> np.ndarray:
        if self.network is None:
            raise RuntimeError("LSTM model has not been fitted")
        x = np.asarray(contexts, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 72 or not np.isfinite(x).all():
            raise ValueError("LSTM expects complete 72-hour contexts")
        mean, scale = getattr(self, "mean", 0.0), getattr(self, "scale", 1.0)
        x = ((x - mean) / scale).astype(np.float32)
        self.network.eval()
        with torch.no_grad():
            values = self.network(torch.from_numpy(x[:, :, None]))
        return values.detach().cpu().numpy().astype(float) * scale + mean


class LSTMForecaster:
    """Direct multi-horizon LSTM-MSE forecaster using target-only context."""

    def __init__(self, horizons, *, settings: LSTMSettings | None = None,
                 name: str = "lstm_mse") -> None:
        self.name = name
        self.horizons = tuple(int(h) for h in horizons)
        self.settings = settings or LSTMSettings()
        self.models: dict[int, LSTMMSERowForecaster] = {}

    def fit(self, train) -> None:
        from src.data.sample_builder import build_samples

        samples = build_samples(train, context_length=72, horizons=self.horizons)
        self.models = {}
        for horizon in self.horizons:
            rows = samples.loc[(samples.horizon == horizon) & samples.target_valid]
            model = LSTMMSERowForecaster(self.settings)
            model.fit(np.stack(rows.inputs.to_list()), rows.target.to_numpy(dtype=float))
            self.models[horizon] = model

    def predict(self, requests) -> np.ndarray:
        output = np.full(len(requests), np.nan, dtype=float)
        for horizon, model in self.models.items():
            indices = [i for i, request in enumerate(requests) if request.horizon == horizon]
            if indices:
                contexts = np.stack([requests[i].context for i in indices])
                output[indices] = model.predict(contexts)
        return output
