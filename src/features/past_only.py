"""Create model-ready past-only features from one authorized partition."""
from __future__ import annotations

import numpy as np
import pandas as pd


NUMERIC_WEATHER = ("DEWP", "TEMP", "PRES", "Iws", "Is", "Ir")


def build_past_only_features(frame: pd.DataFrame, *, lags=(1, 2, 3, 6, 12, 24, 48, 72)) -> pd.DataFrame:
    """Add right-aligned lag and rolling features without future information."""
    required = {"timestamp", "pm2.5", "cbwd"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("Frame must be sorted by timestamp")
    result = frame.copy()
    result["hour_sin"] = np.sin(2 * np.pi * result["timestamp"].dt.hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["timestamp"].dt.hour / 24)
    result["month_sin"] = np.sin(2 * np.pi * (result["timestamp"].dt.month - 1) / 12)
    result["month_cos"] = np.cos(2 * np.pi * (result["timestamp"].dt.month - 1) / 12)
    result["dow"] = result["timestamp"].dt.dayofweek
    result["cbwd_code"] = pd.Categorical(result["cbwd"], categories=["N", "NW", "SE", "cv"]).codes

    target = result["pm2.5"]
    for lag in lags:
        if lag < 1:
            raise ValueError("Lags must be positive")
        result[f"pm25_lag{lag}"] = target.shift(lag)
    for window in (3, 6, 12, 24):
        result[f"pm25_roll{window}"] = target.shift(1).rolling(window, min_periods=window).mean()
    for column in NUMERIC_WEATHER:
        if column in result:
            result[f"{column}_missing"] = result[column].isna().astype(int)
    result["pm25_missing"] = target.isna().astype(int)
    return result


def fit_numeric_scaler(train_features: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Fit feature scaling parameters on Training only."""
    parameters: dict[str, dict[str, float]] = {}
    for column in columns:
        if column not in train_features:
            raise ValueError(f"Missing scaler column: {column}")
        values = pd.to_numeric(train_features[column], errors="coerce")
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
            raise ValueError(f"Cannot fit scaler for {column}")
        parameters[column] = {"mean": mean, "std": std}
    return parameters


def apply_numeric_scaler(frame: pd.DataFrame, parameters: dict[str, dict[str, float]]) -> pd.DataFrame:
    result = frame.copy()
    for column, stats in parameters.items():
        if column not in result:
            raise ValueError(f"Missing transform column: {column}")
        result[column] = (result[column] - stats["mean"]) / stats["std"]
    return result
