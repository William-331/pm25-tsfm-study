"""Audit the split partition files without unlocking Test labels.

Checks that the split files match their recorded hashes, that the partitions
are chronological, disjoint, hourly, and exhaustive for the 43,824-row dataset,
and that development access does not expose the Test target column.
It does not open data/raw/ or data/sealed/ contents.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_access import (
    PARTITION_YEARS, TARGET, load_inputs_for_development, split_file_hashes,
)


def main() -> None:
    for name, digest in split_file_hashes().items():
        print(f"{name}: sha256={digest}")

    partitions = {name: load_inputs_for_development(name) for name in PARTITION_YEARS}
    for name, frame in partitions.items():
        steps = frame["timestamp"].diff().dropna()
        if not (steps == pd.Timedelta(hours=1)).all():
            raise AssertionError(f"{name} is not a complete hourly grid")
        first, last = PARTITION_YEARS[name]
        if not frame["year"].between(first, last).all():
            raise AssertionError(f"{name} contains rows outside {first}-{last}")
        print(f"{name}: rows={len(frame)}, start={frame['timestamp'].min()}, "
              f"end={frame['timestamp'].max()}, target_visible={TARGET in frame.columns}")

    if TARGET in partitions["test"].columns:
        raise AssertionError("Development access exposed Test targets")
    if sum(len(f) for f in partitions.values()) != 43824:
        raise AssertionError("Partitions are not exhaustive for the expected dataset")
    ordered = [partitions[n]["timestamp"] for n in ("train", "validation", "test")]
    for earlier, later in zip(ordered, ordered[1:]):
        if earlier.max() >= later.min():
            raise AssertionError("Partitions overlap or are out of order")

    train = partitions["train"]
    print(f"training_valid_targets: {int(train[TARGET].notna().sum())}")
    print(f"training_target_mean: {float(train[TARGET].mean()):.6f}")
    print(f"training_target_std_population: {float(train[TARGET].std(ddof=0)):.6f}")
    print("PASS: split files verified; partitions disjoint; Test targets sealed")


if __name__ == "__main__":
    main()
