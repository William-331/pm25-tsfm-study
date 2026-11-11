"""Run the target-only LSTM-MSE development experiment.

Only Training and Validation are loaded. Validation selects one predeclared
configuration per horizon; no Test labels are accessible from this runner.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import load_config, sha256
from src.data.data_access import load_inputs_for_development, split_file_hashes
from src.evaluation.event_metrics import training_quantile_thresholds
from src.evaluation.harness import fit_forecaster, make_requests, run_forecaster
from src.evaluation.episode_metrics import episode_summary
from src.evaluation.metrics import regression_metrics
from src.evaluation.summary import summarize
from src.models.checkpoint import load_checkpoint, save_checkpoint
from src.models.trained.lstm import LSTMForecaster, LSTMSettings

CANDIDATES = [
    LSTMSettings(hidden_size=32, epochs=30, seed=3003),
    LSTMSettings(hidden_size=64, epochs=30, seed=3003),
]


def main() -> None:
    config = load_config()
    if config["context_length_hours"] != 72:
        raise ValueError("This experiment requires 72-hour contexts")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = PROJECT_ROOT / "results" / "development" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": run_id, "status": "running", "purpose": "development_only",
        "model": "lstm_mse", "candidates": [s.__dict__ for s in CANDIDATES],
        "scaling": "training_mean_std_standardization",
        "selection_metric": "validation_mae", "feature_policy": "target_only_72h",
        "access_interface": "origin_scoped_harness", "partitions_requested": ["train", "validation"],
        "split_file_sha256": split_file_hashes(), "torch": torch.__version__,
        "python": platform.python_version(),
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)): sha256(p)
                          for p in list((PROJECT_ROOT / "src").rglob("*.py")) + [Path(__file__)]},
        "limitations": ["Validation is used for candidate selection; scores are development scores",
                        "Isolation is code-level, not OS permissions",
                        "Historical 2014 exploratory summaries were previously inspected"],
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        train = load_inputs_for_development("train")
        validation = load_inputs_for_development("validation")
        horizons = config["forecast_horizons_hours"]
        thresholds = training_quantile_thresholds(train)
        requests, held_out = make_requests(validation, horizons)
        candidate_tables, models, scores = [], [], []
        for candidate_id, settings in enumerate(CANDIDATES):
            model = LSTMForecaster(horizons, settings=settings)
            fit_forecaster(model, train)
            table = run_forecaster(model, requests, held_out, "validation")
            models.append(model)
            candidate_tables.append(table)
            for horizon, group in table.groupby("horizon"):
                scores.append({"candidate": candidate_id, "horizon": int(horizon),
                               **settings.__dict__, **regression_metrics(group)})
            print(f"candidate={candidate_id} complete", flush=True)
        score_frame = pd.DataFrame(scores)
        selected = []
        selected_models = {}
        prediction_parts = []
        for horizon in horizons:
            rows = score_frame.loc[score_frame.horizon == horizon]
            best = int(rows.loc[rows.mae.idxmin(), "candidate"])
            selected.append({"horizon": int(horizon), "candidate": best,
                             **CANDIDATES[best].__dict__})
            selected_models[int(horizon)] = models[best].models[int(horizon)]
            prediction_parts.append(candidate_tables[best].loc[candidate_tables[best].horizon == horizon])
        selected_forecaster = LSTMForecaster(horizons, settings=CANDIDATES[0])
        selected_forecaster.models = selected_models
        # Preserve each selected direct model's settings in a serializable map.
        selected_forecaster.selected_settings = {str(h): models[c["candidate"]].settings.__dict__
                                                 for h, c in ((r["horizon"], r) for r in selected)}
        checkpoint = output / "checkpoints" / "lstm_mse.joblib"
        checkpoint_sha = save_checkpoint(selected_forecaster, checkpoint)
        reloaded = load_checkpoint(checkpoint, checkpoint_sha)
        selected_predictions = pd.concat(prediction_parts, ignore_index=True)
        replay = run_forecaster(reloaded, requests, held_out, "validation")
        merged = selected_predictions.merge(replay, on=["forecast_origin", "horizon"], suffixes=("", "_reloaded"))
        if len(merged) != len(selected_predictions) or not np.array_equal(
                merged.prediction.to_numpy(), merged.prediction_reloaded.to_numpy()):
            raise AssertionError("Reloaded LSTM checkpoint does not reproduce Validation predictions")
        predictions = pd.concat([selected_predictions], ignore_index=True)
        predictions.to_csv(output / "validation_predictions.csv", index=False)
        score_frame.to_csv(output / "candidate_scores.csv", index=False)
        summarize(predictions, thresholds, partition="validation").to_csv(output / "metrics.csv", index=False)
        rule = config["event_rule"]
        episodes, leads = episode_summary(predictions, thresholds, "validation",
                                          max_gap=rule["max_gap_hours"],
                                          tolerance=rule["match_tolerance_hours"])
        episodes.to_csv(output / "episode_metrics.csv", index=False)
        leads.to_csv(output / "episode_lead_times.csv", index=False)
        manifest.update(status="completed", thresholds=thresholds, selected=selected,
                        checkpoint={"path": str(checkpoint.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                                    "sha256": checkpoint_sha, "reload_verified": True},
                        artifacts={p.name: sha256(p) for p in output.glob("*.csv")},
                        finished_at=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Saved: {output}")
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
