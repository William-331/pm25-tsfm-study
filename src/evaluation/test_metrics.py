"""Unit tests for leakage-safe development metrics."""
from __future__ import annotations

import pandas as pd

from src.evaluation.metrics import high_concentration_metrics, metrics_by_horizon, regression_metrics


def test_regression_metrics() -> None:
    frame = pd.DataFrame({"target": [1.0, 3.0], "prediction": [2.0, 1.0]})
    result = regression_metrics(frame)
    assert result["n"] == 2
    assert result["mae"] == 1.5
    assert result["bias"] == -0.5


def test_metrics_ignore_missing_pairs() -> None:
    frame = pd.DataFrame({"target": [1.0, None], "prediction": [1.0, 3.0]})
    assert regression_metrics(frame)["n"] == 1


def test_metrics_by_horizon() -> None:
    frame = pd.DataFrame(
        {"horizon": [1, 1, 6], "target": [1.0, 2.0, 4.0], "prediction": [1.0, 4.0, 2.0]}
    )
    result = metrics_by_horizon(frame)
    assert list(result["horizon"]) == [1, 6]
    assert list(result["n"]) == [2, 1]


def test_high_concentration_uses_observed_target() -> None:
    frame = pd.DataFrame({"target": [100.0, 300.0], "prediction": [200.0, 250.0]})
    result = high_concentration_metrics(frame, threshold=218.0)
    assert result["n"] == 1
    assert result["mae"] == 50.0
