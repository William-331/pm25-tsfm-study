"""Checks for past-only feature construction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from past_only import build_past_only_features


def make_frame(size=20):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2010-01-01", periods=size, freq="h"),
            "pm2.5": np.arange(size, dtype=float),
            "cbwd": ["NW"] * size,
            "DEWP": [0.0] * size,
            "TEMP": [10.0] * size,
            "PRES": [1000.0] * size,
            "Iws": [1.0] * size,
            "Is": [0.0] * size,
            "Ir": [0.0] * size,
        }
    )


def main():
    original = make_frame()
    changed = original.copy()
    changed.loc[10:, "pm2.5"] += 1000
    left = build_past_only_features(original)
    right = build_past_only_features(changed)
    for index in range(10):
        for column in ("pm25_lag1", "pm25_roll3"):
            left_value = left.loc[index, column]
            right_value = right.loc[index, column]
            if pd.isna(left_value) and pd.isna(right_value):
                continue
            assert left_value == right_value
    assert left.loc[11, "pm25_lag1"] != right.loc[11, "pm25_lag1"]
    assert left.loc[5, "pm25_roll3"] == (2 + 3 + 4) / 3
    print("PASS: past-only feature checks")


if __name__ == "__main__":
    main()
