"""Deterministic tests runnable without pytest; no real Test data is used."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.trained_models.run_tree_development import evaluate
from src.models.trained.hist_gradient_boosting import context_features
from src.data.sample_builder import build_samples
from src.models.baselines.naive import seasonal_naive
from src.models.trained.hist_gradient_boosting import HistGradientBoostingPM25


class PipelineTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"timestamp": pd.date_range("2013-01-01", periods=100, freq="h"),
                             "pm2.5": np.arange(100, dtype=float)})

    def test_context_alignment(self):
        samples = build_samples(self.frame())
        first = samples.iloc[0]
        features = context_features([first.inputs])
        self.assertEqual(features[0, 0], 71)
        self.assertEqual(features[0, 7], 0)
        for row in samples.itertuples():
            self.assertEqual(row.target_time - row.forecast_origin, pd.Timedelta(hours=row.horizon))
            self.assertEqual(row.inputs[-1], (row.forecast_origin - pd.Timestamp("2013-01-01")).total_seconds() / 3600)

    def test_seasonal_alignment(self):
        context = np.arange(72, dtype=float)
        for horizon in (1, 6, 12, 24):
            self.assertEqual(seasonal_naive(context, horizon), 71 + horizon - 24)

    def test_reject_time_gap(self):
        with self.assertRaisesRegex(ValueError, "hourly"):
            build_samples(self.frame().drop(index=50))

    def test_reject_cross_partition(self):
        frame = self.frame()
        frame.timestamp = pd.date_range("2012-12-31", periods=100, freq="h")
        with self.assertRaisesRegex(ValueError, "partition"):
            build_samples(frame)

    def test_future_change_does_not_alter_features(self):
        frame = self.frame()
        original = build_samples(frame).iloc[0]
        frame.loc[72:, "pm2.5"] += 1000
        changed = build_samples(frame).iloc[0]
        np.testing.assert_array_equal(context_features([original.inputs]), context_features([changed.inputs]))

    def test_extreme_scores_hand_calculated(self):
        frame = pd.DataFrame({"model": ["synthetic"] * 3, "horizon": [1] * 3,
                              "target": [100., 300., 400.], "prediction": [250., 200., 500.]})
        scores = evaluate(frame, {"Q90": 218.})
        row = scores.loc[scores.scope == "Q90"].iloc[0]
        self.assertEqual(row.mae, 100.)
        self.assertEqual(row.pointwise_tp, 1)
        self.assertEqual(row.pointwise_fp, 1)
        self.assertEqual(row.pointwise_fn, 1)

    def test_no_random_early_stopping(self):
        self.assertFalse(HistGradientBoostingPM25().model.early_stopping)

    def test_checkpoint_round_trip_and_tamper_rejection(self):
        import tempfile
        from src.evaluation.harness import fit_forecaster, make_requests
        from src.models.checkpoint import load_checkpoint, save_checkpoint
        from src.models.trained.hist_gradient_boosting import TargetOnlyTreeForecaster

        rng = np.random.default_rng(0)
        train = pd.DataFrame({"timestamp": pd.date_range("2011-01-01", periods=400, freq="h"),
                              "pm2.5": rng.gamma(2.0, 50.0, 400)})
        model = TargetOnlyTreeForecaster((1, 24), max_iter=20)
        fit_forecaster(model, train)
        requests, _ = make_requests(self.frame(), (1, 24))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            digest = save_checkpoint(model, path)
            with self.assertRaises(FileExistsError):
                save_checkpoint(model, path)
            reloaded = load_checkpoint(path, digest)
            np.testing.assert_array_equal(model.predict(requests), reloaded.predict(requests))
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_checkpoint(path, digest)


if __name__ == "__main__":
    unittest.main()
