"""A scikit-learn tree model used as a local LightGBM-compatible baseline.

LightGBM is not installed in the current environment, so this module provides
an explicitly named HistGradientBoosting fallback. It uses only past-only
features and is not presented as a LightGBM result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass
class HistGradientBoostingPM25:
    """One direct model for one forecast horizon."""

    random_state: int = 3003
    max_iter: int = 250
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    l2_regularization: float = 1.0

    def __post_init__(self) -> None:
        self.model = HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
            loss="squared_error",
            # Do not silently split shuffled Training rows for early stopping.
            # Candidate selection is performed on the chronological Validation set.
            early_stopping=False,
        )

    def fit(self, x, y) -> "HistGradientBoostingPM25":
        x_array = np.asarray(x, dtype=float)
        y_array = np.asarray(y, dtype=float)
        valid = np.isfinite(y_array)
        if not valid.any():
            raise ValueError("No finite training targets")
        self.model.fit(x_array[valid], y_array[valid])
        return self

    def predict(self, x) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(x, dtype=float)), dtype=float)


def context_features(contexts) -> np.ndarray:
    """Target-only features from exactly the 72 values ending at the origin.

    Offset 0 is the latest observed value y[t], not a future target.
    No extra 73rd historical value or meteorological variable is used.
    """
    x = np.stack(contexts).astype(float)
    if x.shape[1] != 72 or not np.isfinite(x).all():
        raise ValueError("Expected complete 72-hour contexts")
    offsets = (0, 1, 2, 5, 11, 23, 47, 71)
    columns = [x[:, -1 - offset] for offset in offsets]
    for width in (3, 6, 12, 24, 72):
        columns.extend([x[:, -width:].mean(axis=1), x[:, -width:].std(axis=1)])
    return np.column_stack(columns)


class TargetOnlyTreeForecaster:
    """One direct HistGradientBoosting model per horizon, 72-hour target context."""

    def __init__(self, horizons, name: str = "hist_gradient_boosting", **settings) -> None:
        self.name = name
        self.horizons = tuple(int(h) for h in horizons)
        self.settings = settings
        self.models: dict[int, HistGradientBoostingPM25] = {}

    def fit(self, train) -> None:
        from src.data.sample_builder import build_samples

        samples = build_samples(train, context_length=72, horizons=self.horizons)
        for horizon in self.horizons:
            rows = samples.loc[(samples.horizon == horizon) & samples.target_valid]
            model = HistGradientBoostingPM25(**self.settings)
            self.models[horizon] = model.fit(context_features(rows.inputs), rows.target)

    def predict(self, requests) -> np.ndarray:
        output = np.full(len(requests), np.nan)
        for horizon, model in self.models.items():
            index = [i for i, r in enumerate(requests) if r.horizon == horizon]
            if index:
                output[index] = model.predict(context_features([requests[i].context for i in index]))
        return output


def combine_selected(candidates: dict[int, "TargetOnlyTreeForecaster"],
                     selected: dict[int, int], name: str = "hist_gradient_boosting"):
    """Build one forecaster from the candidate selected for each horizon."""
    horizons = sorted(selected)
    combined = TargetOnlyTreeForecaster(horizons, name=name)
    combined.settings = {h: candidates[selected[h]].settings for h in horizons}
    combined.models = {h: candidates[selected[h]].models[h] for h in horizons}
    return combined
