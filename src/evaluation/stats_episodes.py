"""Training-only exploratory statistics.

This legacy module formerly read the complete raw CSV and printed 2014 Test
statistics at import time. That behavior violated the project access policy.
Use the controlled Training partition only; Test episode statistics belong in
the separate final-evaluation workflow after an approved freeze.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_access import load_partition
from src.evaluation.event_metrics import count_episodes, training_quantile_thresholds


def main() -> None:
    train = load_partition("train")
    train_pm = train["pm2.5"].dropna().to_numpy(dtype=float)
    thresholds = training_quantile_thresholds(train)
    print(f"training rows: {len(train)}")
    print(f"training valid pm2.5 obs: {len(train_pm)}")
    print(f"training missing pm2.5: {int(train['pm2.5'].isna().sum())}")
    for name, threshold in thresholds.items():
        print(f"\n=== Training threshold {name} = {threshold:.2f} ug/m3 ===")
        for gap in (0, 1, 2):
            episode_stats = count_episodes(train_pm, threshold, max_gap=gap)
            print(
                f"  max_gap={gap}: events={episode_stats['events']}, "
                f"longest span={episode_stats['longest_span']} h, "
                f"mean size={episode_stats['mean_size']:.1f} h"
            )
    print("PASS: no Validation or Test labels were requested")


if __name__ == "__main__":
    main()
