"""Tests for the leakage-safe rolling sample builder."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data.sample_builder import build_samples


def make_frame(size: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2010-01-01", periods=size, freq="h"),
            "pm2.5": np.arange(size, dtype=float),
        }
    )


def test_input_ends_at_forecast_origin() -> None:
    samples = build_samples(make_frame(), context_length=4, horizons=(1,))
    first = samples.iloc[0]
    assert first["input_end"] == first["forecast_origin"]
    assert first["target_time"] > first["forecast_origin"]
    np.testing.assert_array_equal(first["inputs"], np.array([0.0, 1.0, 2.0, 3.0]))
    assert first["target"] == 4.0


def test_future_target_changes_do_not_change_input() -> None:
    original = make_frame()
    changed = original.copy()
    changed.loc[10:, "pm2.5"] += 10000
    left = build_samples(original, context_length=4, horizons=(1,))
    right = build_samples(changed, context_length=4, horizons=(1,))
    np.testing.assert_array_equal(left.iloc[0]["inputs"], right.iloc[0]["inputs"])


def test_missing_context_is_excluded_by_default() -> None:
    frame = make_frame()
    frame.loc[2, "pm2.5"] = np.nan
    samples = build_samples(frame, context_length=4, horizons=(1,))
    assert not (samples["forecast_origin"] == pd.Timestamp("2010-01-01 03:00:00")).any()


def test_missing_target_is_retained_but_invalid() -> None:
    frame = make_frame()
    frame.loc[10, "pm2.5"] = np.nan
    samples = build_samples(frame, context_length=4, horizons=(1,))
    row = samples.loc[samples["target_time"] == pd.Timestamp("2010-01-01 10:00:00")].iloc[0]
    assert not row["target_valid"]
    assert pd.isna(row["target"])


def test_unsorted_timestamps_are_rejected() -> None:
    frame = make_frame().iloc[::-1].reset_index(drop=True)
    with unittest.TestCase().assertRaisesRegex(ValueError, "sorted"):
        build_samples(frame, context_length=4, horizons=(1,))
