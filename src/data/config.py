"""Load and validate the frozen development experiment configuration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "experiments" / "experiment_config.json"


def load_config() -> dict:
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    required = {
        "canonical_raw_file",
        "canonical_raw_sha256",
        "partitions",
        "context_length_hours",
        "forecast_horizons_hours",
        "target_column",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Configuration is missing keys: {sorted(missing)}")
    return config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_canonical_file(config: dict | None = None) -> None:
    config = config or load_config()
    path = PROJECT_ROOT / config["canonical_raw_file"]
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    expected = config["canonical_raw_sha256"]
    if actual.lower() != expected.lower():
        raise ValueError(f"Canonical file hash mismatch: expected {expected}, got {actual}")


if __name__ == "__main__":
    config = load_config()
    verify_canonical_file(config)
    print(f"PASS: configuration and canonical hash verified ({config['status']})")
