"""Compare the two candidate raw CSV files without modifying either file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "canonical": PROJECT_ROOT / "data" / "raw" / "PRSA_data_2010.1.1-2014.12.31(1).csv",
    "alternate": PROJECT_ROOT / "data" / "raw" / "PRSA_data_2010.1.1-2014.12.31.csv",
}
OUTPUT = PROJECT_ROOT / "results" / "data_audit" / "raw_csv_comparison.json"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    timestamps = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    numeric = frame.select_dtypes(include="number")
    return {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "timestamp_min": str(timestamps.min()),
        "timestamp_max": str(timestamps.max()),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "missing_by_column": {key: int(value) for key, value in frame.isna().sum().items()},
        "numeric_summary": {
            key: {
                "min": float(value["min"]),
                "max": float(value["max"]),
                "mean": float(value["mean"]),
            }
            for key, value in numeric.describe().T[["min", "max", "mean"]].to_dict("index").items()
        },
    }


def main() -> None:
    loaded = {
        name: pd.read_csv(path, na_values=["NA"])
        for name, path in FILES.items()
    }
    report: dict[str, object] = {
        "files": {
            name: {"path": str(path), "sha256": digest(path), **summarize(loaded[name])}
            for name, path in FILES.items()
        }
    }
    left, right = loaded["canonical"], loaded["alternate"]
    report["same_columns"] = bool(list(left.columns) == list(right.columns))
    report["same_shape"] = bool(left.shape == right.shape)
    if report["same_shape"] and report["same_columns"]:
        difference_mask = left.fillna("__NA__").ne(right.fillna("__NA__"))
        report["different_cells"] = int(difference_mask.to_numpy().sum())
        report["different_rows"] = int(difference_mask.any(axis=1).sum())
    else:
        report["different_cells"] = None
        report["different_rows"] = None
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved audit: {OUTPUT}")


if __name__ == "__main__":
    main()
