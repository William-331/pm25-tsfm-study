"""TimesFM 2.5 point-forecast adapter; model code receives requests only."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np

_ALLOWED = (1, 6, 12, 24)


class TimesFMForecaster:
    name = "timesfm_2p5"

    def __init__(self, model_dir: str | Path, horizons: Sequence[int] = _ALLOWED, device: str = "cpu"):
        self.model_dir = str(model_dir)
        self.device = self._validate_device(device)
        self.horizons = tuple(int(h) for h in horizons)
        if not self.horizons or any(h not in _ALLOWED for h in self.horizons):
            raise ValueError("horizons must be non-empty and drawn from 1, 6, 12, 24")
        self._model = None

    @staticmethod
    def _validate_device(device: str) -> str:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        return device

    def fit(self, train) -> None:
        if train is None:
            raise ValueError("fit requires a Training frame for protocol compatibility")

    def _load(self):
        if self._model is None:
            import timesfm
            self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                self.model_dir, local_files_only=True, torch_compile=False
            )
            if self.device == "cpu":
                import torch
                self._model.model.device = torch.device("cpu")
                self._model.model.device_count = 1
                self._model.model.to(torch.device("cpu"))
            # TimesFM selects CUDA during construction; force the requested device
            # before compile so its device_count and decode caches are consistent.
            elif str(self._model.model.device) != "cuda:0":
                import torch
                self._model.model.device = torch.device("cuda:0")
                self._model.model.device_count = torch.cuda.device_count()
                self._model.model.to(torch.device("cuda:0"))
            self._model.compile(timesfm.ForecastConfig(
                max_context=72, max_horizon=max(self.horizons), normalize_inputs=True,
                use_continuous_quantile_head=True, force_flip_invariance=True,
                infer_is_positive=True, fix_quantile_crossing=True,
            ))
        return self._model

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
        model = self._load()
        forecasts = {}
        for horizon in self.horizons:
            # Private writable buffers also isolate one horizon from the next.
            point, _ = model.forecast(horizon=horizon, inputs=[context.copy() for context in unique])
            forecasts[horizon] = np.asarray(point)[:, horizon - 1]
        return np.asarray([forecasts[r.horizon][positions[np.asarray(r.context, dtype=float).tobytes()]] for r in requests], dtype=float)
