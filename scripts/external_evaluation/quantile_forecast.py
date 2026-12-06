"""Chronos-2 quantile forecast on external UCI 501 stations.

Independent of the frozen ``src/`` pipeline: it re-runs Chronos-2 inference and
saves several quantiles (not just the median) so that a high-quantile warning
can be compared against the median point forecast. It reads only the external
UCI 501 data, never the sealed 2014 Test labels, and does not modify any frozen
source or model file.

Output: results/external/uci501_2015_2016/quantile_predictions/
        {station}_{year}_chronos2_quantiles.csv.gz  (+ .json marker)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import time
from datetime import datetime, timezone

import numpy as np
import torch

from scripts.external_evaluation.common import ROOT, OUT, verify_freeze, load_station, digest, write_json, read_json
from src.evaluation.harness import make_requests

# Quantiles to retain: the median (matches the frozen point forecast) plus the
# high tail used for high-pollution warnings. Chronos-2's native 21 levels are
# [0.01, 0.05, 0.1, ..., 0.9, 0.95, 0.99].
QUANTILE_LEVELS = {0.5: "q50", 0.9: "q90", 0.95: "q95", 0.99: "q99"}


def _event(log_path: Path, **values) -> None:
    import json
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **values}) + "\n")


def main(station_filter=None, year_filter=None) -> None:
    freeze = verify_freeze()
    protocol = freeze["protocol"]
    torch.set_num_threads(protocol["inference"]["torch_cpu_threads"])

    from chronos import Chronos2Pipeline
    model_dir = ROOT / "pretrained_downloads_28fa52bdd1fe" / "chronos2"
    pipeline = Chronos2Pipeline.from_pretrained(model_dir, device_map="cuda", local_files_only=True)
    native_levels = list(pipeline.quantiles)
    index = {q: native_levels.index(q) for q in QUANTILE_LEVELS}
    col_names = [QUANTILE_LEVELS[q] for q in sorted(QUANTILE_LEVELS)]
    horizons = protocol["forecast_horizons_hours"]

    out_dir = OUT / "quantile_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "quantile_run_events.jsonl"
    _event(log_path, event="quantile_run_start", levels=native_levels, kept=QUANTILE_LEVELS)

    jobs = [(station, path, year)
            for station, path in sorted(freeze["stations"].items())
            for year in protocol["years"]
            if (station_filter is None or station in station_filter)
            and (year_filter is None or year in year_filter)]

    for station, path, year in jobs:
        target = out_dir / f"{station}_{year}_chronos2_quantiles.csv.gz"
        marker = target.with_suffix(".json")
        if marker.exists():
            if not target.exists() or digest(target) != read_json(marker)["sha256"]:
                raise ValueError("Completed quantile output changed: " + str(target))
            print(f"SKIP {station} {year}", flush=True)
            continue
        if target.exists():
            raise ValueError("Uncommitted quantile output requires inspection: " + str(target))

        start = time.monotonic()
        _, frame = load_station(ROOT / path, year)
        requests, held = make_requests(frame, horizons, protocol["context_length_hours"])
        if not requests:
            raise ValueError("No eligible requests")

        # Deduplicate identical contexts; the four horizons share one context.
        unique, positions = [], {}
        for r in requests:
            key = np.asarray(r.context, dtype=float).tobytes()
            if key not in positions:
                positions[key] = len(unique)
                unique.append(np.asarray(r.context, dtype=float))

        # One inference pass per horizon -> (n_unique, 21) then keep the tail.
        per_horizon = {}
        for horizon in horizons:
            raw = pipeline.predict(
                [c.copy() for c in unique], prediction_length=horizon,
                batch_size=protocol["inference"]["origin_batch_size"], context_length=72,
            )
            arr = np.stack([f.detach().cpu().numpy()[0, :, horizon - 1] for f in raw])
            per_horizon[horizon] = arr[:, [index[q] for q in sorted(QUANTILE_LEVELS)]]

        data = np.empty((len(requests), len(col_names)), dtype=float)
        for i, r in enumerate(requests):
            pos = positions[np.asarray(r.context, dtype=float).tobytes()]
            data[i, :] = per_horizon[r.horizon][pos, :]

        table = held.copy()
        for j, name in enumerate(col_names):
            table[name] = data[:, j]
        table = table.loc[table.target_valid].copy()
        table["station"] = station
        table["year"] = year

        temp = target.with_suffix(".tmp")
        table.to_csv(temp, index=False, compression="gzip")
        temp.replace(target)
        meta = {"station": station, "year": year, "requests": len(requests),
                "unique_contexts": len(unique), "scored_rows": len(table),
                "quantiles": sorted(QUANTILE_LEVELS), "sha256": digest(target),
                "seconds": round(time.monotonic() - start, 3)}
        write_json(marker, meta)
        _event(log_path, event="quantile_job_completed", **meta)
        print(f"DONE {station} {year}: {len(table)} rows, {meta['seconds']} s", flush=True)

    _event(log_path, event="quantile_run_finished")
    print("Quantile forecast jobs completed.", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", nargs="+", help="Restrict to these station names")
    parser.add_argument("--years", nargs="+", type=int, help="Restrict to these years")
    a = parser.parse_args()
    main(a.stations, a.years)
