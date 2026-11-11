"""Run local zero-shot TimesFM and Chronos-2 Validation development evaluation."""
from __future__ import annotations
import argparse
import gc, json, platform, sys, time
from importlib.metadata import version, PackageNotFoundError
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.config import load_config, sha256
from src.data.data_access import load_inputs_for_development, split_file_hashes
from src.evaluation.harness import make_requests, run_forecaster
from src.evaluation.metrics import regression_metrics
from src.evaluation.summary import summarize
from src.evaluation.event_metrics import training_quantile_thresholds
from src.evaluation.episode_metrics import episode_summary
from src.models.tsfm import TimesFMForecaster, Chronos2Forecaster

MODELS = {
    "timesfm_2p5": (TimesFMForecaster, ROOT / "pretrained_downloads_28fa52bdd1fe" / "timesfm", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"),
    "chronos_2": (Chronos2Forecaster, ROOT / "pretrained_downloads_28fa52bdd1fe" / "chronos2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
}


def runtime_metadata(device="cpu"):
    packages = {}
    for name in ("numpy", "pandas", "torch", "timesfm", "chronos-forecasting", "transformers", "safetensors"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    actual = device
    cuda = None
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        cuda = {"device_count": torch.cuda.device_count(), "name": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0)}
    return {"python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform(), "packages": packages, "device": actual, "cuda": cuda}


def model_metadata(model, revision, device="cpu"):
    """Record the local artifacts and reconstruction fields consumed by preparation gates."""
    path = Path(model.model_dir).resolve()
    return {"class": type(model).__name__, "model_dir": path.relative_to(ROOT).as_posix(),
            "revision": revision, "weights_sha256": sha256(path / "model.safetensors"),
            "config_sha256": sha256(path / "config.json"), "horizons": list(model.horizons),
            "context_length": 72, "device": device, "local_files_only": True,
            "point_statistic": getattr(model, "point_statistic", "model_point"),
            "reload_verified": False, "checkpoint": {"type": "metadata_only", "reload_verified": False}}


def reload_model(metadata):
    classes = {"TimesFMForecaster": TimesFMForecaster, "Chronos2Forecaster": Chronos2Forecaster}
    kwargs = {"horizons": metadata["horizons"], "device": metadata.get("device", "cpu")}
    if metadata["class"] == "Chronos2Forecaster":
        kwargs["point_statistic"] = metadata["point_statistic"]
    return classes[metadata["class"]](ROOT / metadata["model_dir"], **kwargs)


def main(device="cpu"):
    config = load_config()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    out = ROOT / "results" / "development" / run_id
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"run_id": run_id, "status": "running", "purpose": "development_only",
                "partitions_requested": ["train", "validation"], "config": config,
                "split_file_sha256": split_file_hashes(), "python": platform.python_version(),
                "runtime": runtime_metadata(device),
                "models": {}, "source_sha256": {str(p.relative_to(ROOT)): sha256(p)
                    for p in list((ROOT / "src").rglob("*.py")) + [Path(__file__)]}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    train = load_inputs_for_development("train")
    validation = load_inputs_for_development("validation")
    requests, held = make_requests(validation, config["forecast_horizons_hours"])
    # Replay checks cover every request, including unscored/missing targets.
    replay_held = held.assign(target_valid=True)
    thresholds = training_quantile_thresholds(train)
    tables = []
    for name, (cls, path, revision) in MODELS.items():
        model = cls(path, horizons=config["forecast_horizons_hours"], device=device)
        metadata = model_metadata(model, revision, device)
        start = time.perf_counter(); model.fit(train); prediction = run_forecaster(model, requests, replay_held, "validation")
        elapsed = time.perf_counter() - start
        # Release the loaded weights before constructing the independent replay.
        del model
        gc.collect()
        replay_model = reload_model(metadata)
        replay = run_forecaster(replay_model, requests, replay_held, "validation")
        if not prediction.equals(replay):
            raise AssertionError(f"{name} reload replay mismatch")
        del replay_model
        gc.collect()
        prediction = prediction.loc[held["target_valid"].to_numpy()].reset_index(drop=True)
        tables.append(prediction)
        metadata.update(inference_seconds=elapsed, reload_verified=True,
                        replay_request_count=len(requests), replay_scored_rows=len(prediction))
        metadata["checkpoint"]["reload_verified"] = True
        manifest["models"][name] = metadata
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    predictions = pd.concat(tables, ignore_index=True)
    predictions.to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame([{"model": m, **regression_metrics(g)} for m, g in predictions.groupby("model")]).to_csv(out / "metrics.csv", index=False)
    summarize(predictions, thresholds, partition="validation").to_csv(out / "metrics_by_horizon.csv", index=False)
    rule = config["event_rule"]
    episodes, leads = episode_summary(predictions, thresholds, "validation", max_gap=rule["max_gap_hours"], tolerance=rule["match_tolerance_hours"])
    episodes.to_csv(out / "episode_metrics.csv", index=False); leads.to_csv(out / "episode_lead_times.csv", index=False)
    manifest.update(status="completed", thresholds=thresholds, artifacts={p.name: sha256(p) for p in out.glob("*.csv")}, finished_at=datetime.now(timezone.utc).isoformat())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(parser.parse_args().device)
