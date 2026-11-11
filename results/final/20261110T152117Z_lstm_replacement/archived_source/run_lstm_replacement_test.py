"""One-time Test evaluation of the corrected (standardized) LSTM-MSE.

The original LSTM checkpoint had an implementation defect (no input/target
standardization, outputs capped near 69 ug/m3, visible on Validation). It is
replaced by a retrained LSTM selected on Validation only. This script
evaluates that checkpoint once on the 2014 Test partition, with the same
requests, thresholds and event rules as the main final evaluation.

Usage (from the project root):
    python experiments/final_evaluation/run_lstm_replacement_test.py --run-id <dev run id>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.final_evaluation.freeze import CONFIG_PATH, RECORD_PATH, file_sha256, read_record, write_record
from src.data.data_access import load_inputs_for_development, load_test_targets_for_final_evaluation
from src.evaluation.episode_metrics import episode_summary
from src.evaluation.event_metrics import training_quantile_thresholds
from src.evaluation.harness import make_requests, run_forecaster
from src.evaluation.summary import summarize
from src.models.checkpoint import load_checkpoint

REPLACEMENT_RECORD = PROJECT_ROOT / "experiments" / "final_evaluation" / "lstm_replacement_record.json"
ORIGINAL_LSTM_ID = "20261110T035554Z_6f5a6d12"


def main(dev_run_id: str) -> None:
    if REPLACEMENT_RECORD.exists():
        raise SystemExit("The LSTM replacement Test evaluation has already been run; it cannot be repeated.")
    freeze = read_record(PROJECT_ROOT / RECORD_PATH)
    main_attempt = next((a for a in freeze["attempts"] if a["status"] == "completed"), None)
    if main_attempt is None:
        raise SystemExit("The main final evaluation has not completed.")
    dev = read_record(PROJECT_ROOT / "results" / "development" / dev_run_id / "manifest.json")
    ckpt = dev.get("checkpoint") or {}
    if dev.get("status") != "completed" or dev.get("model") != "lstm_mse" or not ckpt.get("reload_verified"):
        raise SystemExit("Development run is not a completed, reload-verified LSTM run.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_lstm_replacement"
    record = {"run_id": run_id, "development_run_id": dev_run_id,
              "checkpoint": {"path": ckpt["path"], "sha256": ckpt["sha256"]},
              "replaces": ORIGINAL_LSTM_ID,
              "reason": "original LSTM lacked standardization; outputs capped near 69 ug/m3 (visible on Validation)",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "started"}
    write_record(REPLACEMENT_RECORD, record)  # logged before any Test label is read
    try:
        config = read_record(PROJECT_ROOT / CONFIG_PATH)
        model = load_checkpoint(PROJECT_ROOT / ckpt["path"], ckpt["sha256"])
        train = load_inputs_for_development("train")
        thresholds = training_quantile_thresholds(train)
        test = load_test_targets_for_final_evaluation(freeze["approval_token"])
        requests, held_out = make_requests(test, config["forecast_horizons_hours"])
        table = run_forecaster(model, requests, held_out, "test")
        table["model"] = "lstm_mse"

        output = PROJECT_ROOT / "results" / "final" / run_id
        output.mkdir(parents=True, exist_ok=False)
        table.to_csv(output / "test_predictions.csv", index=False)

        summarize(table, thresholds, partition="test").to_csv(output / "metrics.csv", index=False)
        rule = config["event_rule"]
        episodes, leads = episode_summary(table, thresholds, "test", max_gap=rule["max_gap_hours"],
                                          tolerance=rule["match_tolerance_hours"])
        episodes.to_csv(output / "episode_metrics.csv", index=False)
        leads.to_csv(output / "episode_lead_times.csv", index=False)
        manifest = {"thresholds": thresholds, "lstm_development_run_id": dev_run_id,
                    "lstm_checkpoint": record["checkpoint"], "base_final_run": main_attempt["output"],
                    "replaced_model": ORIGINAL_LSTM_ID,
                    "outputs": {p.name: file_sha256(p) for p in output.glob("*.csv")}}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        record.update(status="completed", output=str(output.relative_to(PROJECT_ROOT)),
                      finished_at_utc=datetime.now(timezone.utc).isoformat())
        print(f"Saved: {output}")
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        write_record(REPLACEMENT_RECORD, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    main(parser.parse_args().run_id)
