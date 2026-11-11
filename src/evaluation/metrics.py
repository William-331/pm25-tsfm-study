"""Metrics for development and final evaluation prediction tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _valid_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")
    mask = np.isfinite(frame["target"].to_numpy(dtype=float)) & np.isfinite(
        frame["prediction"].to_numpy(dtype=float)
    )
    return frame.loc[mask]


def regression_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    """Calculate MAE and RMSE only over finite target/prediction pairs."""
    valid = _valid_pairs(frame)
    if valid.empty:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "bias": float("nan")}
    error = valid["prediction"].to_numpy(float) - valid["target"].to_numpy(float)
    return {
        "n": int(len(error)),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "bias": float(error.mean()),
    }


def metrics_by_horizon(frame: pd.DataFrame) -> pd.DataFrame:
    if "horizon" not in frame.columns:
        raise ValueError("Missing metric column: horizon")
    rows = []
    for horizon, group in frame.groupby("horizon", sort=True):
        rows.append({"horizon": int(horizon), **regression_metrics(group)})
    return pd.DataFrame(rows)


def high_concentration_metrics(
    frame: pd.DataFrame, *, threshold: float, target_column: str = "target"
) -> dict[str, float | int]:
    """Evaluate errors where the observed target exceeds a fixed threshold."""
    if target_column not in frame.columns:
        raise ValueError(f"Missing target column: {target_column}")
    high = frame.loc[frame[target_column] > threshold]
    return regression_metrics(high)
