"""Tests for the origin-scoped harness, using synthetic data only.

Run from the project root:
    python src/evaluation/test_harness.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.harness import fit_forecaster, make_requests, run_forecaster
from src.models.baselines.naive import persistence_forecaster


def frame(start="2013-01-01", periods=100):
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=periods, freq="h"),
                         "pm2.5": np.arange(periods, dtype=float)})


class Recorder:
    """Forecaster that records exactly what it is given."""
    name = "recorder"

    def fit(self, train):
        self.train_years = set(pd.DatetimeIndex(train.timestamp).year)

    def predict(self, requests):
        self.requests = list(requests)
        return np.zeros(len(requests))


class HarnessTests(unittest.TestCase):
    def test_requests_end_at_origin(self):
        requests, held = make_requests(frame(), (1, 24))
        for request, row in zip(requests, held.itertuples()):
            self.assertEqual(request.origin, row.forecast_origin)
            hours = (request.origin - pd.Timestamp("2013-01-01")) / pd.Timedelta(hours=1)
            self.assertEqual(request.context[-1], hours)       # y[origin]
            self.assertEqual(len(request.context), 72)
            self.assertLess(request.context.max(), row.target)  # target never inside the context

    def test_context_is_read_only(self):
        requests, _ = make_requests(frame(), (1,))
        with self.assertRaises(ValueError):
            requests[0].context[-1] = 1e6

    def test_model_receives_no_targets(self):
        recorder = Recorder()
        fit_forecaster(recorder, frame("2012-01-01"))
        requests, held = make_requests(frame(), (1, 6))
        run_forecaster(recorder, requests, held, "validation")
        fields = set(vars(recorder.requests[0]))
        self.assertEqual(fields, {"origin", "horizon", "context"})

    def test_missing_targets_still_requested_but_not_scored(self):
        data = frame()
        data.loc[80, "pm2.5"] = np.nan    # a target, outside the first context
        requests, held = make_requests(data.iloc[:85], (1,))
        recorder = Recorder()
        table = run_forecaster(recorder, requests, held, "validation")
        self.assertEqual(len(recorder.requests), len(held))  # model cannot see which labels are missing
        self.assertTrue(table.target.notna().all())
        self.assertLess(len(table), len(held))

    def test_fit_rejects_non_training_years(self):
        for start in ("2013-01-01", "2014-01-01"):
            with self.assertRaisesRegex(ValueError, "Training"):
                fit_forecaster(Recorder(), frame(start))

    def test_persistence_matches_last_context_value(self):
        requests, held = make_requests(frame(), (6,))
        table = run_forecaster(persistence_forecaster(), requests, held, "validation")
        np.testing.assert_array_equal(table.prediction, table.target - 6)

    def test_wrong_prediction_length_rejected(self):
        class Broken(Recorder):
            def predict(self, requests):
                return np.zeros(len(requests) - 1)
        requests, held = make_requests(frame(), (1,))
        with self.assertRaisesRegex(ValueError, "expected"):
            run_forecaster(Broken(), requests, held, "validation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
