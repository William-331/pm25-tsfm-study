"""Compare median vs high-quantile high-pollution warnings on external stations.

For each forecast horizon, a warning is raised when a forecast value exceeds the
fixed Q90 threshold (218 ug/m3). The median (q50) is the frozen point forecast;
q90/q95/q99 are high quantiles of Chronos-2's predictive distribution. We compare
recall, precision, false-alarm rate and CSI across these choices.

Reads only the external UCI 501 data and the freshly saved quantile predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from scripts.external_evaluation.common import ROOT, OUT, verify_freeze

QUANTILE_COLS = ["q50", "q90", "q95", "q99"]


def warning_stats(df: pd.DataFrame, col: str, threshold: float) -> dict:
    high = df["target"] > threshold
    warn = df[col] > threshold
    tp = int((warn & high).sum())
    fp = int((warn & ~high).sum())
    fn = int((~warn & high).sum())
    tn = int((~warn & ~high).sum())
    return {
        "n": len(df), "n_high": int(high.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "far": fp / (fp + tn) if fp + tn else np.nan,
        "csi": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
    }


def main() -> None:
    freeze = verify_freeze()
    protocol = freeze["protocol"]
    threshold = protocol["thresholds"]["Q90"]
    qdir = OUT / "quantile_predictions"

    station_rows = []
    for station, _ in sorted(freeze["stations"].items()):
        frames = [pd.read_csv(qdir / f"{station}_{year}_chronos2_quantiles.csv.gz",
                              parse_dates=["forecast_origin", "target_time"])
                  for year in protocol["years"]]
        df = pd.concat(frames, ignore_index=True)
        for horizon, group in df.groupby("horizon"):
            for col in QUANTILE_COLS:
                station_rows.append({"station": station, "horizon": int(horizon),
                                     "quantile": col, **warning_stats(group, col, threshold)})

    station = pd.DataFrame(station_rows)

    # Pooled over all stations (scored hour = unit).
    pooled_rows = []
    for station_name, _ in sorted(freeze["stations"].items()):
        frames = [pd.read_csv(qdir / f"{station_name}_{year}_chronos2_quantiles.csv.gz",
                              parse_dates=["forecast_origin", "target_time"])
                  for year in protocol["years"]]
        pooled_rows.append(pd.concat(frames, ignore_index=True))
    pooled_df = pd.concat(pooled_rows, ignore_index=True)
    pooled = []
    for horizon, group in pooled_df.groupby("horizon"):
        for col in QUANTILE_COLS:
            pooled.append({"horizon": int(horizon), "quantile": col,
                           **warning_stats(group, col, threshold)})
    pooled = pd.DataFrame(pooled)

    # 12-station equal-weight mean (matches the existing external protocol).
    macro = (station.groupby(["horizon", "quantile"])
             [["recall", "precision", "far", "csi"]].mean().reset_index())

    dst = OUT / "tables"
    dst.mkdir(parents=True, exist_ok=True)
    station.to_csv(dst / "quantile_warning_station.csv", index=False)
    pooled.to_csv(dst / "quantile_warning_pooled.csv", index=False)
    macro.to_csv(dst / "quantile_warning_macro.csv", index=False)

    # Human-readable comparison: q50 (baseline) vs q90/q95/q99 per horizon.
    piv = macro.pivot(index="horizon", columns="quantile")
    for metric in ["recall", "precision", "far", "csi"]:
        print(f"\n=== {metric.upper()} (12-station macro mean) ===")
        table = piv[metric][QUANTILE_COLS].round(3)
        print(table.to_string())

    print("\nSaved to", dst)
    print("Pooled n_hours:", int(pooled_df.groupby('horizon').size().iloc[0]))


if __name__ == "__main__":
    main()
