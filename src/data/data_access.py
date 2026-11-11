"""Controlled access to the physically separated PM2.5 partition files.

Model and experiment code must obtain data only through this module. The
module never opens the canonical raw CSV. It reads the split files written by
``src/data/split_data.py`` and verifies each file's SHA-256 against the split
manifest before use.

Development code can read Training and Validation (with pm2.5) and Test inputs
(without pm2.5). Test labels live in ``data/sealed/`` and are read only by
``load_test_targets_for_final_evaluation`` after the configuration is frozen.

Limitation: this is code-level isolation enforced by tests
(``src/data/test_data_isolation.py``), not operating-system permissions. A
process with filesystem access could still open ``data/raw/`` or
``data/sealed/`` directly.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import load_config, sha256

PartitionName = Literal["train", "validation", "test"]
AccessMode = Literal["development", "final_evaluation"]

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
SPLIT_MANIFEST = SPLIT_DIR / "split_manifest.json"
ACCESS_LOG = PROJECT_ROOT / "results" / "data_audit" / "access_log.jsonl"
PARTITION_YEARS: dict[PartitionName, tuple[int, int]] = {
    "train": (2010, 2012), "validation": (2013, 2013), "test": (2014, 2014)
}
TARGET = "pm2.5"


@dataclass(frozen=True)
class DataAccessPolicy:
    """Capability requested by a caller; final access needs a frozen config."""

    mode: AccessMode = "development"
    approval: str | None = None

    @property
    def can_read_test_targets(self) -> bool:
        return self.mode == "final_evaluation"


class DataAccessError(RuntimeError):
    """Raised when a caller requests data outside its permitted scope."""


def _audit(action: str, partition: str, allowed: bool, reason: str = "") -> None:
    ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "action": action,
              "partition": partition, "allowed": allowed, "reason": reason}
    with ACCESS_LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def _manifest() -> dict:
    if not SPLIT_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Split manifest missing: {SPLIT_MANIFEST}. Run python src/data/split_data.py"
        )
    return json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))


def _read_split(name: str) -> pd.DataFrame:
    """Read one split file after verifying its recorded hash."""
    entry = _manifest()["files"][name]
    path = PROJECT_ROOT / entry["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if actual != entry["sha256"]:
        raise DataAccessError(f"Hash mismatch for {entry['path']}: file was modified")
    frame = pd.read_csv(path, na_values=["NA"], keep_default_na=False,
                        parse_dates=["timestamp"])
    if len(frame) != entry["rows"]:
        raise DataAccessError(f"Row count mismatch for {entry['path']}")
    return frame


def _final_access_is_authorized(policy: DataAccessPolicy) -> bool:
    """Require an explicit frozen configuration and matching approval token."""
    config = load_config()
    expected = config.get("final_evaluation_approval")
    return (config.get("status") == "frozen_for_final_evaluation"
            and expected is not None and policy.approval == expected)


def load_partition(
    partition: PartitionName,
    *,
    policy: DataAccessPolicy | None = None,
    include_target: bool = True,
) -> pd.DataFrame:
    """Return one authorized chronological partition.

    Development mode never returns Test pm2.5. Final mode is denied unless the
    configuration has status ``frozen_for_final_evaluation`` and the caller
    supplies the recorded approval token.
    """
    policy = policy or DataAccessPolicy()
    if partition not in PARTITION_YEARS:
        raise ValueError(f"Unknown partition: {partition}")

    if partition != "test":
        _audit("read_input", partition, True)
        frame = _read_split(partition)
        return frame if include_target else frame.drop(columns=[TARGET])

    if not include_target:
        _audit("read_input", partition, True)
        return _read_split("test_inputs")

    if not policy.can_read_test_targets:
        _audit("read_target", partition, False, "development_mode")
        raise DataAccessError("Test target values are sealed during development")
    if not _final_access_is_authorized(policy):
        _audit("read_target", partition, False, "configuration_not_frozen_or_bad_approval")
        raise DataAccessError(
            "Final Test access requires a frozen configuration and approval token"
        )
    _audit("read_target", partition, True, "final_evaluation")
    inputs = _read_split("test_inputs")
    labels = _read_split("test_labels")
    if not inputs["timestamp"].equals(labels["timestamp"]):
        raise DataAccessError("Test inputs and sealed labels are not aligned")
    return inputs.assign(**{TARGET: labels[TARGET].to_numpy()})


def load_inputs_for_development(partition: PartitionName) -> pd.DataFrame:
    """Load development data; Test target values are always removed."""
    if partition not in PARTITION_YEARS:
        raise ValueError(f"Unknown partition: {partition}")
    return load_partition(partition, include_target=partition != "test")


def load_test_targets_for_final_evaluation(approval: str | None = None) -> pd.DataFrame:
    """Load Test labels only for an explicitly frozen final evaluation."""
    return load_partition(
        "test", policy=DataAccessPolicy("final_evaluation", approval), include_target=True
    )


def split_file_hashes() -> dict[str, str]:
    """Hashes of the split files, for experiment manifests (no data is read)."""
    return {name: entry["sha256"] for name, entry in _manifest()["files"].items()}


def fit_training_target_scaler() -> tuple[float, float]:
    """Return mean and standard deviation fitted on Training only."""
    train = load_partition("train")
    values = train[TARGET].dropna()
    mean, std = float(values.mean()), float(values.std(ddof=0))
    if std == 0 or pd.isna(std):
        raise ValueError("Training target standard deviation is invalid")
    return mean, std


if __name__ == "__main__":
    for name in ("train", "validation", "test"):
        frame = load_inputs_for_development(name)
        print(f"{name}: rows={len(frame)}, columns={len(frame.columns)}, "
              f"target_visible={TARGET in frame.columns}")
    print("Training-only scaler:", fit_training_target_scaler())
    print("Test targets: SEALED")
