"""Leakage-safe naive forecasts using only authorized historical context."""
from __future__ import annotations

import numpy as np


def persistence(context: np.ndarray, horizon: int) -> float:
    """Forecast every horizon with the latest observed context value."""
    del horizon
    values = np.asarray(context, dtype=float)
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return float("nan")
    return float(valid[-1])


def seasonal_naive(context: np.ndarray, horizon: int, season_length: int = 24) -> float:
    """Use the value one daily season before the target, if available.

    The value is selected from the authorized context only. If the exact
    seasonal lag is unavailable or missing, the forecast is invalid rather
    than filled with future information.
    """
    values = np.asarray(context, dtype=float)
    if horizon < 1 or horizon > season_length:
        return float("nan")
    # Target time is origin + horizon. The seasonal source is 24 hours
    # earlier, so its distance from the context end is season_length -
    # horizon hours; -1 denotes the context value at the origin.
    distance_from_end = season_length - horizon + 1
    if values.size < distance_from_end:
        return float("nan")
    value = values[-distance_from_end]
    return float(value) if np.isfinite(value) else float("nan")


def predict_samples(samples, predictor) :
    """Apply a baseline predictor to sample rows without reading targets."""
    return np.asarray(
        [predictor(row.inputs, int(row.horizon)) for row in samples.itertuples()],
        dtype=float,
    )


class NaiveForecaster:
    """Origin-scoped wrapper; naive rules need no training."""

    def __init__(self, name: str, rule) -> None:
        self.name = name
        self.rule = rule

    def fit(self, train) -> None:
        del train

    def predict(self, requests) -> np.ndarray:
        return np.asarray([self.rule(r.context, r.horizon) for r in requests], dtype=float)


def persistence_forecaster() -> NaiveForecaster:
    return NaiveForecaster("persistence", persistence)


def seasonal_naive_forecaster() -> NaiveForecaster:
    return NaiveForecaster("seasonal_naive", seasonal_naive)
