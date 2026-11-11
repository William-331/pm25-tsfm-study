"""Reproducible target-only development comparison; never requests Test data.

Run from the project root with:
    python experiments/trained_models/run_tree_development.py
Artifacts go to a new unique directory; previous results are not overwritten.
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
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import load_config, sha256
from src.data.data_access import load_inputs_for_development, split_file_hashes
from src.evaluation.harness import fit_forecaster, make_requests, run_forecaster
from src.evaluation.metrics import regression_metrics
from src.evaluation.event_metrics import training_quantile_thresholds
from src.evaluation.summary import summarize
from src.evaluation.episode_metrics import episode_summary
from src.models.baselines.naive import persistence_forecaster, seasonal_naive_forecaster
from src.models.checkpoint import load_checkpoint, save_checkpoint
from src.models.trained.hist_gradient_boosting import TargetOnlyTreeForecaster, combine_selected

# A small predeclared grid; selection metric is overall Validation MAE.
CANDIDATES = [
    {"max_leaf_nodes": 15, "max_iter": 150},
    {"max_leaf_nodes": 31, "max_iter": 150},
]


def evaluate(predictions, thresholds):
    return summarize(predictions, thresholds, partition="validation")


def main():
    config = load_config()
    if config["context_length_hours"] != 72:
        raise ValueError("This feature design requires 72-hour contexts")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = PROJECT_ROOT / "results" / "development" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": run_id, "status": "running", "purpose": "development_only",
        "config": config, "candidates": CANDIDATES, "selection_metric": "validation_mae",
        "feature_policy": "target_only_72h_shared_origins",
        "access_interface": "origin_scoped_harness", "seed": 3003,
        "partitions_requested": ["train", "validation"],
        "split_file_sha256": split_file_hashes(),
        "early_stopping": False, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)): sha256(p)
                          for p in list((PROJECT_ROOT / "src").rglob("*.py")) + [Path(__file__)]},
        "limitations": ["Isolation is code-level (split files + static scan), not OS permissions",
                        "Historical 2014 exploratory summaries were previously inspected",
                        "Validation is used for candidate selection; its scores are development scores"],
    }
    manifest_path = output / "manifest.json"
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save_manifest()
    try:
        train = load_inputs_for_development("train")
        validation = load_inputs_for_development("validation")
        horizons = config["forecast_horizons_hours"]
        thresholds = training_quantile_thresholds(train)
        # Models see Training in fit() and only per-origin 72-hour contexts in predict().
        requests, held_out = make_requests(validation, horizons)
        scores, selection, predictions = [], [], []
        candidate_tables, candidate_models = [], {}
        for candidate_id, settings in enumerate(CANDIDATES):
            model = TargetOnlyTreeForecaster(horizons, **settings)
            fit_forecaster(model, train)
            candidate_models[candidate_id] = model
            table = run_forecaster(model, requests, held_out, "validation")
            candidate_tables.append(table)
            for horizon, group in table.groupby("horizon"):
                scores.append({"horizon": int(horizon), "candidate": candidate_id, **settings,
                               **regression_metrics(group)})
        score_frame = pd.DataFrame(scores)
        for horizon in horizons:
            rows = score_frame.loc[score_frame.horizon == horizon]
            best = int(rows.loc[rows.mae.idxmin(), "candidate"])  # first minimum wins ties
            selection.append({"horizon": horizon, "candidate": best, **CANDIDATES[best]})
            predictions.append(candidate_tables[best].loc[candidate_tables[best].horizon == horizon])
            print(f"horizon={horizon}: selected candidate {best}, "
                  f"validation MAE={rows.mae.min():.4f}", flush=True)
        selected = combine_selected(candidate_models, {r["horizon"]: r["candidate"] for r in selection})
        checkpoint = output / "checkpoints" / "hist_gradient_boosting.joblib"
        checkpoint_sha = save_checkpoint(selected, checkpoint)
        reloaded = load_checkpoint(checkpoint, checkpoint_sha)
        tree_table = pd.concat(predictions, ignore_index=True)
        replay = run_forecaster(reloaded, requests, held_out, "validation")
        merged = tree_table.merge(replay, on=["forecast_origin", "horizon"], suffixes=("", "_reloaded"))
        if len(merged) != len(tree_table) or not (merged.prediction == merged.prediction_reloaded).all():
            raise AssertionError("Reloaded checkpoint does not reproduce Validation predictions")
        print("checkpoint reload: identical predictions", flush=True)
        for baseline in (persistence_forecaster(), seasonal_naive_forecaster()):
            fit_forecaster(baseline, train)
            predictions.append(run_forecaster(baseline, requests, held_out, "validation"))
        prediction_table = pd.concat(predictions, ignore_index=True)
        prediction_table.to_csv(output / "validation_predictions.csv", index=False)
        score_frame.to_csv(output / "candidate_scores.csv", index=False)
        summary = evaluate(prediction_table, thresholds)
        summary.to_csv(output / "metrics.csv", index=False)
        rule = config["event_rule"]
        episodes, leads = episode_summary(prediction_table, thresholds, "validation",
                                          max_gap=rule["max_gap_hours"],
                                          tolerance=rule["match_tolerance_hours"])
        episodes.to_csv(output / "episode_metrics.csv", index=False)
        leads.to_csv(output / "episode_lead_times.csv", index=False)
        manifest.update(status="completed", thresholds=thresholds, selected=selection,
                        finished_at=datetime.now(timezone.utc).isoformat(),
                        artifacts={p.name: sha256(p) for p in output.glob("*.csv")},
                        checkpoint={"path": str(checkpoint.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                                    "sha256": checkpoint_sha, "reload_verified": True,
                                    "selected_settings": {str(h): v for h, v in selected.settings.items()}})
        save_manifest()
        print(summary.loc[summary.scope == "overall"].to_string(index=False))
        print(episodes[["model", "horizon", "scope", "observed_episodes", "hits", "false_alarms",
                        "hit_rate", "false_alarm_ratio", "csi", "peak_bias", "peak_timing_mae_h"]]
              .to_string(index=False))
        print(f"Saved: {output}")
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        save_manifest()
        raise


if __name__ == "__main__":
    main()
