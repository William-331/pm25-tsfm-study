"""One-time evaluation of the frozen model on the 2014 Test partition.

The script refuses to run unless the freeze record matches the current
configuration, code, split files, and checkpoint exactly. It records the
attempt in the freeze record before it opens the Test labels. A completed
evaluation can never be repeated. A failed attempt can be retried only with
``--rerun-reason``, and the reason is kept in the record.

Usage (from the project root, only after freeze.py):
    python experiments/final_evaluation/run_final_evaluation.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.final_evaluation.freeze import (
    CONFIG_PATH, RECORD_PATH, file_sha256, read_record, verify_record, write_record,
)
from src.data.data_access import (
    load_inputs_for_development, load_test_targets_for_final_evaluation, split_file_hashes,
)
from src.evaluation.event_metrics import training_quantile_thresholds
from src.evaluation.harness import fit_forecaster, make_requests, run_forecaster
from src.evaluation.summary import summarize
from src.evaluation.episode_metrics import episode_summary
from src.models.baselines.naive import persistence_forecaster, seasonal_naive_forecaster
from src.models.checkpoint import load_checkpoint
from src.models.tsfm import TimesFMForecaster, Chronos2Forecaster

TSFM_CLASSES = {"TimesFMForecaster": TimesFMForecaster, "Chronos2Forecaster": Chronos2Forecaster,
                "timesfm_2p5": TimesFMForecaster, "chronos_2": Chronos2Forecaster}


def check_attempts(record: dict, rerun_reason: str | None) -> None:
    attempts = record["attempts"]
    if any(a["status"] == "completed" for a in attempts):
        raise SystemExit("The final evaluation has already been completed; it cannot be repeated.")
    if attempts and not (rerun_reason and rerun_reason.strip()):
        raise SystemExit("A previous attempt exists; retry only with --rerun-reason.")


def main(rerun_reason: str | None = None) -> None:
    record_path = PROJECT_ROOT / RECORD_PATH
    if not record_path.is_file():
        raise SystemExit("No freeze record: run freeze.py before the final evaluation.")
    record = read_record(record_path)
    problems = verify_record(PROJECT_ROOT, record, split_file_hashes())
    if problems:
        raise SystemExit("Refusing to run:\n  " + "\n  ".join(problems))
    check_attempts(record, rerun_reason)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt = {"run_id": run_id, "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "status": "started", "rerun_reason": rerun_reason}
    record["attempts"].append(attempt)
    write_record(record_path, record)  # logged before any Test label is read

    try:
        config = read_record(PROJECT_ROOT / CONFIG_PATH)
        horizons = config["forecast_horizons_hours"]
        train = load_inputs_for_development("train")
        thresholds = training_quantile_thresholds(train)
        test = load_test_targets_for_final_evaluation(record["approval_token"])
        requests, held_out = make_requests(test, horizons)

        tables = []
        for spec in record.get("models", []):
            if spec["kind"] == "joblib":
                model = load_checkpoint(PROJECT_ROOT / spec["checkpoint"]["path"], spec["checkpoint"]["sha256"])
            elif spec["kind"] == "tsfm":
                cls = TSFM_CLASSES.get(spec.get("class"))
                if cls is None: raise ValueError(f"Unsupported TSFM class: {spec.get('class')}")
                kwargs = {"horizons": spec.get("horizons", horizons), "device": spec.get("device", "cpu")}
                if cls is Chronos2Forecaster:
                    kwargs["point_statistic"] = spec.get("point_statistic", "median")
                model = cls(PROJECT_ROOT / spec["model_dir"], **kwargs)
            else:
                raise ValueError(f"Unsupported model artifact kind: {spec.get('kind')}")
            table = run_forecaster(model, requests, held_out, "test")
            table["model"] = spec["id"]
            tables.append(table)
        for baseline in (persistence_forecaster(), seasonal_naive_forecaster()):
            fit_forecaster(baseline, train)
            tables.append(run_forecaster(baseline, requests, held_out, "test"))
        predictions = pd.concat(tables, ignore_index=True)

        output = PROJECT_ROOT / "results" / "final" / run_id
        output.mkdir(parents=True, exist_ok=False)
        predictions.to_csv(output / "test_predictions.csv", index=False)
        summarize(predictions, thresholds, partition="test").to_csv(output / "metrics.csv", index=False)
        rule = config["event_rule"]
        episodes, leads = episode_summary(predictions, thresholds, "test",
                                          max_gap=rule["max_gap_hours"],
                                          tolerance=rule["match_tolerance_hours"])
        episodes.to_csv(output / "episode_metrics.csv", index=False)
        leads.to_csv(output / "episode_lead_times.csv", index=False)
        manifest = {"thresholds": thresholds,
                    "development_run_id": record["development_run_id"],
                    "checkpoint": record["checkpoint"],
                    "outputs": {p.name: file_sha256(p) for p in output.glob("*.csv")}}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        attempt.update(status="completed", output=str(output.relative_to(PROJECT_ROOT)),
                       finished_at_utc=datetime.now(timezone.utc).isoformat())
        print(f"Final evaluation saved: {output}")
    except Exception as exc:
        attempt.update(status="failed", error=repr(exc))
        raise
    finally:
        write_record(record_path, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun-reason")
    main(parser.parse_args().rerun_reason)
