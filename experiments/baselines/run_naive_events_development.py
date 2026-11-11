"""Development baseline evaluation with Training-only high-concentration thresholds."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_access import load_inputs_for_development
from src.evaluation.event_metrics import binary_event_metrics, training_quantile_thresholds
from src.models.baselines.naive import persistence, predict_samples, seasonal_naive
from src.data.sample_builder import build_samples

OUTPUT = PROJECT_ROOT / "results" / "tables" / "development_naive_event_metrics.csv"


def main() -> None:
    train = load_inputs_for_development("train")
    validation = load_inputs_for_development("validation")
    thresholds = training_quantile_thresholds(train)
    rows = []
    for partition_name, frame in (("train", train), ("validation", validation)):
        samples = build_samples(frame, context_length=72, horizons=(1, 6, 12, 24))
        for model_name, predictor in (("persistence", persistence), ("seasonal_naive", seasonal_naive)):
            scored = samples.copy()
            scored["prediction"] = predict_samples(scored, predictor)
            for horizon, group in scored.groupby("horizon", sort=True):
                for threshold_name, threshold in thresholds.items():
                    result = binary_event_metrics(
                        group["target"], group["prediction"], threshold=threshold
                    )
                    rows.append(
                        {
                            "partition": partition_name,
                            "model": model_name,
                            "horizon": int(horizon),
                            "threshold_name": threshold_name,
                            "threshold": threshold,
                            **result,
                        }
                    )
    result = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(result.to_string(index=False))
    print(f"Saved development-only event metrics: {OUTPUT}")
    print("Thresholds were fitted on Training only; Test targets were not loaded.")


if __name__ == "__main__":
    main()
