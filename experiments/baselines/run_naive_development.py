"""Run naive baselines on Training and Validation only.

This development runner cannot read Test targets. It writes a compact CSV of
Training/Validation metrics and is not a final evaluation command.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_access import load_inputs_for_development
from src.evaluation.metrics import metrics_by_horizon, regression_metrics
from src.models.baselines.naive import persistence, predict_samples, seasonal_naive
from src.data.sample_builder import build_samples

OUTPUT = PROJECT_ROOT / "results" / "tables" / "development_naive_metrics.csv"


def evaluate_partition(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    samples = build_samples(frame, context_length=72, horizons=(1, 6, 12, 24))
    outputs = []
    for model_name, predictor in (
        ("persistence", persistence),
        ("seasonal_naive", seasonal_naive),
    ):
        predictions = predict_samples(samples, predictor)
        scored = samples[["horizon", "target", "target_valid"]].copy()
        scored["prediction"] = predictions
        scored = scored.loc[scored["target_valid"]]
        summary = metrics_by_horizon(scored)
        summary.insert(0, "model", model_name)
        summary.insert(0, "partition", name)
        outputs.append(summary)
    return pd.concat(outputs, ignore_index=True)


def main() -> None:
    # This is deliberately the only data access used by the development run.
    train = load_inputs_for_development("train")
    validation = load_inputs_for_development("validation")
    result = pd.concat(
        [evaluate_partition("train", train), evaluate_partition("validation", validation)],
        ignore_index=True,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(result.to_string(index=False))
    print(f"Saved development-only metrics: {OUTPUT}")
    print("Test targets were not loaded.")


if __name__ == "__main__":
    main()
