"""Validate and (only when explicitly confirmed) freeze selected development models."""
from __future__ import annotations
import argparse, hashlib, json, secrets, sys
from datetime import datetime, timezone
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
FREEZE_FIELDS = ("status", "final_evaluation_approval")
FROZEN_STATUS = "frozen_for_final_evaluation"
CONFIG_PATH = Path("experiments") / "experiment_config.json"
RECORD_PATH = Path("experiments") / "final_evaluation" / "freeze_record.json"
DEVELOPMENT_DIR = Path("results") / "development"

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()

def read_record(path: Path) -> dict: return json.loads(Path(path).read_text(encoding="utf-8"))
def write_record(path: Path, data: dict) -> None: Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
def config_fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps({k:v for k,v in config.items() if k not in FREEZE_FIELDS}, sort_keys=True).encode()).hexdigest()
def source_hashes(root: Path) -> dict[str,str]:
    files = [p for folder in ("src","experiments") for p in sorted((root/folder).rglob("*.py"))]
    return {p.relative_to(root).as_posix(): file_sha256(p) for p in files}

def _safe_artifact(root: Path, value: str | Path) -> Path:
    p = Path(str(value))
    if p.is_absolute() or ".." in p.parts: raise ValueError("model artifact path must be project-relative")
    result = (root / p).resolve()
    if root.resolve() not in result.parents: raise ValueError("model artifact escapes project")
    return result

def _model_records(root: Path, run_id: str) -> list[dict]:
    run_dir = root / DEVELOPMENT_DIR / run_id
    manifest = read_record(run_dir / "manifest.json")
    if manifest.get("status") != "completed": raise ValueError(f"Run {run_id} is not completed")
    records = []
    checkpoint = manifest.get("checkpoint")
    if checkpoint:
        if not checkpoint.get("reload_verified"): raise ValueError(f"Run {run_id} has no reload-verified checkpoint")
        path = _safe_artifact(root, checkpoint.get("path", ""))
        if not path.is_file() or file_sha256(path) != checkpoint.get("sha256"): raise ValueError("Checkpoint file does not match its recorded hash")
        records.append({"id": path.stem, "run_id": run_id, "kind": "joblib", "class": manifest.get("model", run_id), "point_statistic": manifest.get("point_statistic", "model_point"), "checkpoint": {"path": path.relative_to(root).as_posix(), "sha256": checkpoint["sha256"]}})
    for name, item in (manifest.get("models") or {}).items():
        if not item.get("reload_verified") or item.get("checkpoint", {}).get("type") not in ("metadata_only", "local_weights"):
            raise ValueError(f"Run {run_id} model {name} lacks reload verification")
        model_dir = _safe_artifact(root, item.get("model_dir", ""))
        weights = _safe_artifact(root, Path(item.get("model_dir", "")) / "model.safetensors")
        config = _safe_artifact(root, Path(item.get("model_dir", "")) / "config.json")
        if not model_dir.is_dir() or not weights.is_file() or not config.is_file(): raise ValueError(f"Run {run_id} model {name} has missing local artifacts")
        if file_sha256(weights) != item.get("weights_sha256") or file_sha256(config) != item.get("config_sha256"): raise ValueError(f"Run {run_id} model {name} artifact hash mismatch")
        records.append({"id": name, "run_id": run_id, "kind": "tsfm", "class": item.get("class"), "revision": item.get("revision"), "device": item.get("device", "cpu"), "horizons": item.get("horizons"), "point_statistic": item.get("point_statistic"), "model_dir": model_dir.relative_to(root).as_posix(), "weights_sha256": item["weights_sha256"], "config_sha256": item["config_sha256"]})
    if not records: raise ValueError(f"Run {run_id} has no supported model artifact")
    return records

def build_record(root: Path, run_id: str | list[str], signed_by: str, split_hashes: dict) -> dict:
    if not signed_by.strip(): raise ValueError("A freeze must be signed")
    run_ids = [run_id] if isinstance(run_id, str) else list(run_id)
    if not run_ids: raise ValueError("At least one development run is required")
    models = [m for rid in run_ids for m in _model_records(root, rid)]
    config = read_record(root / CONFIG_PATH)
    return {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "signed_by": signed_by, "development_run_id": run_ids[0], "development_run_ids": run_ids, "models": models, "checkpoint": next((m["checkpoint"] for m in models if m["kind"] == "joblib"), None), "config_sha256": config_fingerprint(config), "source_sha256": source_hashes(root), "split_file_sha256": split_hashes, "approval_token": secrets.token_hex(16), "attempts": []}

def verify_record(root: Path, record: dict, split_hashes: dict) -> list[str]:
    problems=[]; config=read_record(root/CONFIG_PATH)
    if config.get("status") != FROZEN_STATUS: problems.append("configuration status is not frozen")
    if config.get("final_evaluation_approval") != record["approval_token"]: problems.append("configuration approval token does not match the freeze record")
    if config_fingerprint(config) != record["config_sha256"]: problems.append("configuration changed after freezing")
    current=source_hashes(root)
    for p in sorted(set(current)|set(record["source_sha256"])):
        if current.get(p)!=record["source_sha256"].get(p): problems.append(f"source changed after freezing: {p}")
    if split_hashes != record["split_file_sha256"]: problems.append("split files changed after freezing")
    for model in record.get("models", []):
        if model.get("kind")=="joblib":
            p=_safe_artifact(root,model["checkpoint"]["path"])
            if not p.is_file() or file_sha256(p)!=model["checkpoint"]["sha256"]: problems.append(f"checkpoint changed after freezing: {model['id']}")
        else:
            try:
                d=_safe_artifact(root,model["model_dir"]); w=d/"model.safetensors"; c=d/"config.json"
                if file_sha256(w)!=model["weights_sha256"] or file_sha256(c)!=model["config_sha256"]: problems.append(f"TSFM artifacts changed after freezing: {model['id']}")
            except (OSError, ValueError): problems.append(f"TSFM artifacts missing after freezing: {model['id']}")
    return problems

def freeze(root: Path, run_id: str | list[str], signed_by: str, split_hashes: dict) -> dict:
    if (root/RECORD_PATH).exists(): raise FileExistsError("A freeze record already exists; freezing is one-way")
    config=read_record(root/CONFIG_PATH)
    if config.get("status")==FROZEN_STATUS: raise ValueError("Configuration is already frozen")
    record=build_record(root,run_id,signed_by,split_hashes); write_record(root/RECORD_PATH,record)
    config.update(status=FROZEN_STATUS,final_evaluation_approval=record["approval_token"]); write_record(root/CONFIG_PATH,config); return record

HISTORY_DIR = Path("experiments") / "final_evaluation" / "freeze_history"

def amend(root: Path, run_id: str | list[str], signed_by: str, reason: str, split_hashes: dict) -> dict:
    """Replace the freeze with a new one; the old record is archived, never deleted."""
    if not reason.strip(): raise ValueError("An amended freeze needs a written reason")
    record_path = root / RECORD_PATH
    if not record_path.exists(): raise FileNotFoundError("No freeze record to amend; use a normal freeze")
    old = read_record(record_path)
    archive = root / HISTORY_DIR / ("freeze_record_" + old["frozen_at_utc"].replace(":", "").replace("+", "_") + ".json")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists(): raise FileExistsError(f"{archive} already exists")
    write_record(archive, old)
    record = build_record(root, run_id, signed_by, split_hashes)
    record.update(amendment_reason=reason, supersedes={"archived_record": archive.relative_to(root).as_posix(),
                                                      "frozen_at_utc": old["frozen_at_utc"],
                                                      "attempts": old.get("attempts", [])})
    write_record(record_path, record)
    config = read_record(root / CONFIG_PATH)
    config.update(status=FROZEN_STATUS, final_evaluation_approval=record["approval_token"])
    write_record(root / CONFIG_PATH, config)
    return record

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--run-id",action="append",required=True); p.add_argument("--signed-by",required=True); p.add_argument("--confirm",action="store_true"); p.add_argument("--amend-reason"); a=p.parse_args()
    if not a.confirm: raise SystemExit("Refusing to freeze without --confirm. Freezing ends model development.")
    from src.data.data_access import split_file_hashes
    if a.amend_reason is not None:
        record=amend(PROJECT_ROOT,a.run_id,a.signed_by,a.amend_reason,split_file_hashes()); print(f"Amended freeze: {len(record['models'])} model artifacts")
    else:
        record=freeze(PROJECT_ROOT,a.run_id,a.signed_by,split_file_hashes()); print(f"Frozen {len(record['models'])} model artifacts")
if __name__ == "__main__": main()
