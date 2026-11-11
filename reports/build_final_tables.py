"""Build the final six-model Test result tables from saved final outputs.

Reads the run recorded as completed in the current freeze record, and only
files whose SHA-256 matches that run's manifest; it never reads data files.

Usage (from the project root):
    python reports/build_final_tables.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FREEZE_RECORD = ROOT / "experiments" / "final_evaluation" / "freeze_record.json"
OUT = ROOT / "results" / "tables"
NAMES = {"hist_gradient_boosting": "HistGradientBoosting", "lstm_mse": "LSTM-MSE",
         "timesfm_2p5": "TimesFM 2.5", "chronos_2": "Chronos-2",
         "persistence": "Persistence", "seasonal_naive": "Seasonal Naive"}
ORDER = ["Persistence", "Seasonal Naive", "HistGradientBoosting", "LSTM-MSE", "TimesFM 2.5", "Chronos-2"]


def verified(run: Path, name: str) -> pd.DataFrame:
    expected = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["outputs"][name]
    if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"{run.name}/{name} does not match its manifest hash")
    return pd.read_csv(run / name)


def final_run() -> Path:
    record = json.loads(FREEZE_RECORD.read_text(encoding="utf-8"))
    done = [a for a in record["attempts"] if a["status"] == "completed"]
    if len(done) != 1:
        raise ValueError("The current freeze record has no single completed final evaluation")
    return ROOT / done[0]["output"].replace("\\", "/")


def combine(name: str) -> pd.DataFrame:
    frame = verified(final_run(), name)
    frame["model"] = frame["model"].map(NAMES)
    if frame["model"].isna().any():
        raise ValueError("Unexpected model name in final outputs")
    frame["model"] = pd.Categorical(frame["model"], ORDER, ordered=True)
    keys = [c for c in ("model", "horizon", "scope") if c in frame]
    return frame.sort_values(keys, kind="stable").reset_index(drop=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = combine("metrics.csv")
    episodes = combine("episode_metrics.csv")
    leads = combine("episode_lead_times.csv")
    if sorted(metrics.model.unique()) != sorted(ORDER):
        raise ValueError("Final tables must contain exactly the six models")
    metrics.to_csv(OUT / "final_test_metrics.csv", index=False)
    episodes.to_csv(OUT / "final_test_episode_metrics.csv", index=False)
    leads.to_csv(OUT / "final_test_episode_lead_times.csv", index=False)

    overall = metrics.loc[metrics.scope == "overall"]
    for value in ("mae", "rmse", "bias"):
        overall.pivot(index="model", columns="horizon", values=value).round(2).to_csv(
            OUT / f"final_test_overall_{value}.csv")
    for scope in ("Q90", "Q95"):
        part = episodes.loc[episodes.scope == scope]
        part.pivot(index="model", columns="horizon", values="csi").round(3).to_csv(
            OUT / f"final_test_{scope.lower()}_episode_csi.csv")
        hi = metrics.loc[metrics.scope == scope]
        hi.pivot(index="model", columns="horizon", values="mae").round(2).to_csv(
            OUT / f"final_test_{scope.lower()}_mae.csv")
    print(f"Saved final tables to {OUT}")


if __name__ == "__main__":
    main()
