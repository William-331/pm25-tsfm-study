"""Episode-level evaluation of high-concentration forecasts.

These metrics are computed after prediction from the saved prediction table
(columns: model, horizon, target_time, target, prediction). Definitions:

Observed episodes
    Runs of observed PM2.5 strictly above the threshold on the hourly grid of
    target times (``find_episodes``; NaN or an hour without any scored target
    ends an episode). The same observed episodes are used for every model and
    horizon.

Forecast series for horizon h
    The value at target time tau is the forecast issued at origin tau - h.

Hit / miss
    An observed episode [s, e] is a hit if the forecast series exceeds the
    threshold at any hour in [s - tol, e + tol]; otherwise it is a miss.

False alarm
    A forecast episode with no observed episode within ``tol`` hours.

Peak error and peak timing error (every observed episode)
    Within [s - tol, e + tol]: max forecast minus max observed (ug/m3), and the
    hour of the forecast maximum minus the hour of the observed maximum
    (positive = forecast peak is late). Episodes whose window has no forecast
    value are skipped.

Warning lead time (per observed episode [s, e])
    The number of hours before onset s at which the earliest warning was
    issued. A warning is any forecast, issued at origin o < s, that exceeds
    the threshold at some target hour tau in [s, e] (o = tau - h). Lead time is
    max(s - o) over all warnings, and 0 if there is none. Forecasts issued at
    or after onset do not count: the episode is already observable then.
    ``gap_since_previous_h`` is the number of hours since the previous
    observed episode ended (NaN for the first). When it is short, a "warning"
    may simply carry over the previous episode, so lead times should also be
    reported for isolated episodes only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.event_metrics import find_episodes


def observed_series(predictions: pd.DataFrame) -> pd.Series:
    """Observed target on a complete hourly grid of target times."""
    targets = predictions.groupby("target_time")["target"]
    if (targets.nunique(dropna=False) > 1).any():
        raise ValueError("Conflicting targets for the same target time")
    series = targets.first().sort_index()
    grid = pd.date_range(series.index.min(), series.index.max(), freq="h")
    return series.reindex(grid)


def forecast_series(predictions: pd.DataFrame, model: str, horizon: int,
                    grid: pd.DatetimeIndex) -> pd.Series:
    rows = predictions.loc[(predictions.model == model) & (predictions.horizon == horizon)]
    if rows.target_time.duplicated().any():
        raise ValueError(f"Duplicate target times for {model}, h={horizon}")
    return rows.set_index("target_time")["prediction"].reindex(grid)


def _window(first: int, last: int, tolerance: int, size: int) -> slice:
    return slice(max(first - tolerance, 0), min(last + tolerance, size - 1) + 1)


def episode_scores(observed, forecast, threshold: float, *, max_gap: int = 0,
                   tolerance: int = 3) -> dict:
    observed = np.asarray(observed, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if observed.shape != forecast.shape:
        raise ValueError("observed and forecast must share one hourly grid")
    size = len(observed)
    observed_episodes = find_episodes(observed, threshold, max_gap)
    forecast_episodes = find_episodes(forecast, threshold, max_gap)
    high_forecast = np.isfinite(forecast) & (forecast > threshold)

    hits, peak_errors, timing_errors = 0, [], []
    for first, last in observed_episodes:
        window = _window(first, last, tolerance, size)
        if high_forecast[window].any():
            hits += 1
        values = forecast[window]
        if np.isfinite(values).any():
            observed_peak = first + int(np.argmax(observed[first:last + 1]))
            forecast_peak = window.start + int(np.nanargmax(values))
            peak_errors.append(float(np.nanmax(values) - observed[observed_peak]))
            timing_errors.append(forecast_peak - observed_peak)

    false_alarms = 0
    for first, last in forecast_episodes:
        lo, hi = first - tolerance, last + tolerance
        if not any(a <= hi and b >= lo for a, b in observed_episodes):
            false_alarms += 1

    n_obs, n_fc = len(observed_episodes), len(forecast_episodes)
    misses = n_obs - hits
    peak = np.asarray(peak_errors)
    timing = np.asarray(timing_errors, dtype=float)
    return {
        "observed_episodes": n_obs, "forecast_episodes": n_fc,
        "hits": hits, "misses": misses, "false_alarms": false_alarms,
        "hit_rate": hits / n_obs if n_obs else np.nan,
        "false_alarm_ratio": false_alarms / n_fc if n_fc else np.nan,
        "csi": hits / (hits + misses + false_alarms) if hits + misses + false_alarms else np.nan,
        "peak_n": len(peak),
        "peak_bias": float(peak.mean()) if len(peak) else np.nan,
        "peak_mae": float(np.abs(peak).mean()) if len(peak) else np.nan,
        "peak_timing_mean_h": float(timing.mean()) if len(timing) else np.nan,
        "peak_timing_mae_h": float(np.abs(timing).mean()) if len(timing) else np.nan,
    }


def lead_times(observed, forecasts: dict[int, np.ndarray], threshold: float,
               *, max_gap: int = 0) -> list[dict]:
    """Per observed episode: hours between the earliest warning and onset."""
    observed = np.asarray(observed, dtype=float)
    rows = []
    previous_end = None
    for first, last in find_episodes(observed, threshold, max_gap):
        gap = float(first - previous_end - 1) if previous_end is not None else np.nan
        previous_end = last
        lead = 0
        for horizon, forecast in forecasts.items():
            for tau in range(first, last + 1):
                origin = tau - horizon
                value = forecast[tau]
                if origin < first and np.isfinite(value) and value > threshold:
                    lead = max(lead, first - origin)
        rows.append({"onset_index": first, "duration_h": last - first + 1,
                     "gap_since_previous_h": gap, "lead_time_h": lead})
    return rows


def episode_summary(predictions: pd.DataFrame, thresholds: dict, partition: str,
                    *, max_gap: int = 0, tolerance: int = 3):
    """Return (episode metric table, per-episode lead-time table)."""
    observed = observed_series(predictions)
    grid = observed.index
    metric_rows, lead_rows = [], []
    for model in sorted(predictions.model.unique()):
        horizons = sorted(int(h) for h in predictions.loc[predictions.model == model, "horizon"].unique())
        series = {h: forecast_series(predictions, model, h, grid).to_numpy() for h in horizons}
        for name, threshold in thresholds.items():
            for h in horizons:
                metric_rows.append({"partition": partition, "model": model, "horizon": h,
                                    "scope": name, "threshold": threshold,
                                    "match_tolerance_h": tolerance, "max_gap_h": max_gap,
                                    **episode_scores(observed.to_numpy(), series[h], threshold,
                                                     max_gap=max_gap, tolerance=tolerance)})
            for row in lead_times(observed.to_numpy(), series, threshold, max_gap=max_gap):
                lead_rows.append({"partition": partition, "model": model, "scope": name,
                                  "onset_time": grid[row.pop("onset_index")], **row})
    return pd.DataFrame(metric_rows), pd.DataFrame(lead_rows)
