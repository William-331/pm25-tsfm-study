"""Build leakage-safe rolling forecasting samples.

The builder accepts one already-authorized partition at a time. It never loads
raw files and never crosses a partition boundary. All input timestamps are at
or before the forecast origin; targets are future labels for development
partitions only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForecastSample:
    origin: pd.Timestamp
    target_time: pd.Timestamp
    horizon: int
    inputs: np.ndarray
    target: float | None
    target_valid: bool
    input_valid: bool


def _validate_frame(frame: pd.DataFrame) -> None:
    required = {"timestamp", "pm2.5"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Authorized frame is missing columns: {sorted(missing)}")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("Authorized frame must be sorted by timestamp")
    times = pd.DatetimeIndex(frame["timestamp"])
    if times.hasnans or (len(times) > 1 and not (times[1:] - times[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("Authorized frame must have a complete hourly timestamp grid")
    years = set(times.year)
    if sum(bool(years & partition) for partition in ({2010, 2011, 2012}, {2013}, {2014})) > 1:
        raise ValueError("A frame must not cross partition boundaries")


def build_samples(
    frame: pd.DataFrame,
    *,
    context_length: int = 72,
    horizons: Iterable[int] = (1, 6, 12, 24),
    target_column: str = "pm2.5",
    require_complete_context: bool = True,
) -> pd.DataFrame:
    """Create one row per valid origin and horizon.

    ``frame`` must be a single authorized partition returned by the data
    access layer. The function does not perform interpolation. Missing target
    values remain invalid, and incomplete contexts are excluded by default.
    """
    if context_length < 1:
        raise ValueError("context_length must be positive")
    horizon_values = tuple(sorted(set(int(value) for value in horizons)))
    if not horizon_values or min(horizon_values) < 1:
        raise ValueError("horizons must contain positive integers")
    if target_column not in frame.columns:
        raise ValueError(f"Target column is missing: {target_column}")

    _validate_frame(frame)
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    target_values = frame[target_column].to_numpy(dtype=float)
    rows: list[dict[str, object]] = []

    for origin_index in range(context_length - 1, len(frame)):
        context_start = origin_index - context_length + 1
        context = target_values[context_start : origin_index + 1]
        context_valid = bool(np.isfinite(context).all())
        if require_complete_context and not context_valid:
            continue

        # A sample is created only when the target belongs to this same
        # authorized partition. No future values are placed in inputs.
        for horizon in horizon_values:
            target_index = origin_index + horizon
            if target_index >= len(frame):
                continue
            target = target_values[target_index]
            rows.append(
                {
                    "forecast_origin": timestamps[origin_index],
                    "target_time": timestamps[target_index],
                    "horizon": horizon,
                    "input_start": timestamps[context_start],
                    "input_end": timestamps[origin_index],
                    "target": target if np.isfinite(target) else np.nan,
                    "target_valid": bool(np.isfinite(target)),
                    "input_valid": context_valid,
                    "inputs": context.copy(),
                }
            )

    return pd.DataFrame(rows)


def flatten_samples(samples: pd.DataFrame) -> pd.DataFrame:
    """Expand input arrays into lag columns for tabular baseline models."""
    if samples.empty:
        return samples.copy()
    input_arrays = samples["inputs"].tolist()
    width = len(input_arrays[0])
    result = samples.drop(columns=["inputs"]).copy()
    for offset in range(width):
        result[f"lag_{width - offset}"] = [values[offset] for values in input_arrays]
    return result
