"""Chronos-2 point statistic adapter with local-only CPU inference."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np

_ALLOWED = (1, 6, 12, 24)


class Chronos2Forecaster:
    name = "chronos_2"

    def __init__(self, model_dir: str | Path, horizons: Sequence[int] = _ALLOWED, point_statistic: str = "median", device: str = "cpu"):
        self.model_dir = str(model_dir)
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        self.device = device
        self.horizons = tuple(int(h) for h in horizons)
        if not self.horizons or any(h not in _ALLOWED for h in self.horizons):
            raise ValueError("horizons must be non-empty and drawn from 1, 6, 12, 24")
        if point_statistic not in {"median", "mean"}:
            raise ValueError("point_statistic must be median or mean")
        self.point_statistic = point_statistic
        self._pipeline = None

    def fit(self, train) -> None:
        if train is None:
            raise ValueError("fit requires a Training frame for protocol compatibility")

    def _load(self):
        if self._pipeline is None:
            from chronos import Chronos2Pipeline
            self._pipeline = Chronos2Pipeline.from_pretrained(
                self.model_dir, device_map=self.device, local_files_only=True
            )
        return self._pipeline

    def predict(self, requests) -> np.ndarray:
        requests = list(requests)
        if not requests:
            return np.empty(0, dtype=float)
        unique, positions = [], {}
        for r in requests:
            context = np.asarray(r.context, dtype=float)
            if context.shape != (72,) or r.horizon not in self.horizons or not np.isfinite(context).all():
                raise ValueError("requests require finite 72-value contexts and supported horizons")
            key = context.tobytes()
            positions.setdefault(key, len(unique))
            if positions[key] == len(unique):
                unique.append(context)
        pipeline = self._load()
        outputs = {}
        for horizon in self.horizons:
            # External tensor conversion requires writable storage. Give each call
            # private copies; libraries must not mutate requests or later horizons.
            raw = pipeline.predict([context.copy() for context in unique],
                                   prediction_length=horizon, batch_size=256, context_length=72)
            values = []
            for forecast in raw:
                array = forecast.detach().cpu().numpy() if hasattr(forecast, "detach") else np.asarray(forecast)
                # Chronos-2 shape: (variates, quantiles, horizon); quantile axis includes 0.5.
                point = np.median(array[0, :, horizon - 1]) if self.point_statistic == "median" else np.mean(array[0, :, horizon - 1])
                values.append(point)
            outputs[horizon] = np.asarray(values, dtype=float)
        return np.asarray([outputs[r.horizon][positions[np.asarray(r.context, dtype=float).tobytes()]] for r in requests], dtype=float)
