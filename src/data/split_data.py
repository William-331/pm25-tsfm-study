"""Create physically separated partition files from the canonical raw CSV.

This is the only project script allowed to read the canonical raw file for
modelling purposes. It writes:

    data/splits/train.csv            Training rows, with pm2.5
    data/splits/validation.csv       Validation rows, with pm2.5
    data/splits/test_inputs.csv      Test rows, WITHOUT pm2.5
    data/splits/split_manifest.json  SHA-256 of every split file
    data/sealed/test_labels.csv      Test timestamps and pm2.5 only

The script prints row counts only; it never prints Test target statistics.
Existing split files are never overwritten with different content.

Run from the project root:
    python src/data/split_data.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import load_config, sha256, verify_canonical_file

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
SEALED_DIR = PROJECT_ROOT / "data" / "sealed"
TARGET = "pm2.5"
NA_TOKEN = "NA"


def _read_canonical(config: dict) -> pd.DataFrame:
    verify_canonical_file(config)
    frame = pd.read_csv(PROJECT_ROOT / config["canonical_raw_file"], na_values=[NA_TOKEN])
    frame["timestamp"] = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if frame["timestamp"].duplicated().any():
        raise ValueError("Canonical file contains duplicate timestamps")
    steps = frame["timestamp"].diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("Canonical file is not a complete hourly grid")
    return frame


def _partition(frame: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    first, last = years
    return frame[frame["year"].between(first, last)].reset_index(drop=True)


def build_split_tables(frame: pd.DataFrame, partitions: dict) -> dict[str, pd.DataFrame]:
    tables = {
        "train": _partition(frame, partitions["train"]),
        "validation": _partition(frame, partitions["validation"]),
    }
    test = _partition(frame, partitions["test"])
    tables["test_inputs"] = test.drop(columns=[TARGET])
    tables["test_labels"] = test[["timestamp", TARGET]]
    if sum(len(t) for k, t in tables.items() if k != "test_labels") != len(frame):
        raise ValueError("Partitions are not exhaustive")
    return tables


def _destination(name: str) -> Path:
    return (SEALED_DIR if name == "test_labels" else SPLIT_DIR) / f"{name}.csv"


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, na_rep=NA_TOKEN,
                 date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")


def main() -> None:
    config = load_config()
    frame = _read_canonical(config)
    tables = build_split_tables(frame, config["partitions"])
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    SEALED_DIR.mkdir(parents=True, exist_ok=True)

    hashes: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, table in tables.items():
            staged = Path(tmp) / f"{name}.csv"
            _write_csv(table, staged)
            digest = sha256(staged)
            target = _destination(name)
            if target.exists() and sha256(target) != digest:
                raise FileExistsError(
                    f"{target} exists with different content; refusing to overwrite"
                )
            if not target.exists():
                target.write_bytes(staged.read_bytes())
            hashes[name] = digest

    manifest = {
        "source_file": config["canonical_raw_file"],
        "source_sha256": config["canonical_raw_sha256"],
        "partitions": config["partitions"],
        "na_token": NA_TOKEN,
        "files": {
            name: {"path": str(_destination(name).relative_to(PROJECT_ROOT)).replace("\\", "/"),
                   "rows": len(table), "sha256": hashes[name]}
            for name, table in tables.items()
        },
    }
    (SPLIT_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    for name, table in tables.items():
        print(f"{name}: rows={len(table)} -> {_destination(name).relative_to(PROJECT_ROOT)}")
    print("PASS: split files written; Test labels stored only in data/sealed/")


if __name__ == "__main__":
    main()
