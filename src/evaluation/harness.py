"""Origin-scoped forecasting harness.

Every model is used through two calls only:

    forecaster.fit(train_frame)      # Training partition (2010-2012) only
    forecaster.predict(requests)     # one ForecastRequest per forecast origin

A ``ForecastRequest`` holds the forecast origin, the horizon, and a read-only
copy of the 72 observed PM2.5 values ending at that origin. Target values stay
inside the harness and are attached to the predictions only after the model
has returned. The model never receives a Validation or Test frame.

All forecasters receive the same requests, including those whose target is
missing, so a model cannot tell which future labels are unavailable. Missing
targets are dropped only when the harness scores the predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from src.data.sample_builder import build_samples

TRAIN_YEARS = (2010, 2012)


@dataclass(frozen=True)
class ForecastRequest:
    origin: pd.Timestamp
    horizon: int
    context: np.ndarray  # read-only, ends at ``origin`` (context[-1] is y[origin])


class Forecaster(Protocol):
    name: str

    def fit(self, train: pd.DataFrame) -> None: ...

    def predict(self, requests: Sequence[ForecastRequest]) -> np.ndarray: ...


def _readonly(values: np.ndarray) -> np.ndarray:
    array = np.array(values, dtype=float, copy=True)
    array.setflags(write=False)
    return array


def fit_forecaster(forecaster: Forecaster, train: pd.DataFrame) -> None:
    """Fit on a copy of the Training partition; reject any other years."""
    years = pd.DatetimeIndex(train["timestamp"]).year
    if len(train) == 0 or years.min() < TRAIN_YEARS[0] or years.max() > TRAIN_YEARS[1]:
        raise ValueError("fit() may receive Training rows (2010-2012) only")
    forecaster.fit(train.copy())


def make_requests(frame: pd.DataFrame, horizons: Sequence[int], context_length: int = 72):
    """Build requests for the model and keep the targets in a separate table."""
    samples = build_samples(frame, context_length=context_length, horizons=tuple(horizons))
    if not (samples["input_end"] == samples["forecast_origin"]).all():
        raise AssertionError("An input window extends beyond its forecast origin")
    if not (samples["target_time"] > samples["input_end"]).all():
        raise AssertionError("A target lies inside its own input window")
    requests = [ForecastRequest(row.forecast_origin, int(row.horizon), _readonly(row.inputs))
                for row in samples.itertuples()]
    held_out = samples[["forecast_origin", "target_time", "horizon", "target",
                        "target_valid", "input_valid"]].reset_index(drop=True)
    return requests, held_out


def run_forecaster(forecaster: Forecaster, requests, held_out: pd.DataFrame,
                   partition: str) -> pd.DataFrame:
    """Predict every request, then attach targets and keep scorable rows."""
    predictions = np.asarray(forecaster.predict(requests), dtype=float)
    if predictions.shape != (len(requests),):
        raise ValueError(f"{forecaster.name} returned {predictions.shape}, expected ({len(requests)},)")
    table = held_out.copy()
    table["prediction"] = predictions
    table["model"] = forecaster.name
    table["partition"] = partition
    return table.loc[table["target_valid"]].reset_index(drop=True)
