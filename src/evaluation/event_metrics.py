"""Thresholds and event metrics without loading sealed Test targets."""
from __future__ import annotations

import numpy as np
import pandas as pd


def training_quantile_thresholds(train_frame: pd.DataFrame) -> dict[str, float]:
    if "pm2.5" not in train_frame.columns:
        raise ValueError("Training frame must contain pm2.5")
    values = train_frame["pm2.5"].dropna().to_numpy(float)
    if values.size == 0:
        raise ValueError("Training frame has no valid targets")
    return {"Q90": float(np.percentile(values, 90)), "Q95": float(np.percentile(values, 95))}


def event_flags(values, threshold: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (values > threshold)


def binary_event_metrics(
    target, prediction, *, threshold: float
) -> dict[str, float | int]:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape:
        raise ValueError("target and prediction must have the same shape")
    valid = np.isfinite(target) & np.isfinite(prediction)
    actual = event_flags(target[valid], threshold)
    predicted = event_flags(prediction[valid], threshold)
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": int(valid.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def find_episodes(values, threshold: float, max_gap: int = 0) -> list[tuple[int, int]]:
    """Return (first, last) index pairs of exceedance episodes.

    An episode is a run of values strictly above ``threshold``. Up to
    ``max_gap`` finite below-threshold values may be bridged. A missing value
    (NaN) always ends an episode. Indices must refer to a complete hourly grid.
    """
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    values = np.asarray(values, dtype=float)
    high = event_flags(values, threshold)
    episodes: list[tuple[int, int]] = []
    first = last = None
    for index, value in enumerate(values):
        if high[index]:
            if last is not None and index - last - 1 > max_gap:
                episodes.append((first, last))
                first = None
            if first is None:
                first = index
            last = index
        elif not np.isfinite(value) and first is not None:
            episodes.append((first, last))
            first = last = None
    if first is not None:
        episodes.append((first, last))
    return episodes


def count_episodes(values, threshold: float, max_gap: int = 0):
    """Summary counts of the episodes defined by ``find_episodes``."""
    episodes = find_episodes(values, threshold, max_gap)
    if not episodes:
        return {"events": 0, "longest_span": 0, "mean_size": 0.0}
    high = event_flags(values, threshold)
    sizes = [int(high[a:b + 1].sum()) for a, b in episodes]
    return {
        "events": len(episodes),
        "longest_span": max(b - a + 1 for a, b in episodes),
        "mean_size": float(sum(sizes) / len(episodes)),
    }
