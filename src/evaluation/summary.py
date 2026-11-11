"""Metric summary shared by development runs and the final evaluation."""
from __future__ import annotations

import pandas as pd

from src.evaluation.event_metrics import binary_event_metrics
from src.evaluation.metrics import high_concentration_metrics, regression_metrics


def summarize(predictions: pd.DataFrame, thresholds: dict, partition: str) -> pd.DataFrame:
    rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon"]):
        base = {"partition": partition, "model": model, "horizon": int(horizon)}
        rows.append({**base, "scope": "overall", **regression_metrics(group)})
        for name, threshold in thresholds.items():
            regression = high_concentration_metrics(group, threshold=threshold)
            detection = binary_event_metrics(group.target, group.prediction, threshold=threshold)
            # These are pointwise exceedance scores, NOT matched episode metrics.
            rows.append({**base, "scope": name, "threshold": threshold,
                         **regression, **{f"pointwise_{k}": v for k, v in detection.items()}})
    return pd.DataFrame(rows)
