"""Small deterministic checks for event definitions and threshold provenance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.event_metrics import binary_event_metrics, count_episodes, training_quantile_thresholds


def main() -> None:
    values = np.array([np.nan, 3.0, 4.0, 1.0, np.nan, 5.0, 6.0])
    result = count_episodes(values, threshold=2.0, max_gap=0)
    assert result == {"events": 2, "longest_span": 2, "mean_size": 2.0}

    bridged = count_episodes(np.array([3.0, 1.0, 4.0]), threshold=2.0, max_gap=1)
    assert bridged["events"] == 1 and bridged["longest_span"] == 3

    train = pd.DataFrame({"pm2.5": [1.0, 2.0, 3.0, 4.0, np.nan]})
    thresholds = training_quantile_thresholds(train)
    assert thresholds["Q90"] <= thresholds["Q95"] + 1e-12

    scores = binary_event_metrics([1.0, 3.0, 4.0], [2.0, 2.0, 5.0], threshold=2.5)
    assert scores["tp"] == 1 and scores["fp"] == 0 and scores["fn"] == 1
    print("PASS: event metric checks")


if __name__ == "__main__":
    main()
