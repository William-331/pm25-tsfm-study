"""Offline wrapper contracts; pass --local-inference for opt-in CPU weight smoke."""
from __future__ import annotations
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from src.models.tsfm import TimesFMForecaster, Chronos2Forecaster
from experiments.trained_models import run_tsfm_development as runner


class ForecastRequest:
    def __init__(self, origin, horizon, context):
        self.origin, self.horizon, self.context = origin, horizon, context


ROOT = PROJECT_ROOT / "pretrained_downloads_28fa52bdd1fe"


def requests():
    values = np.linspace(1, 72, 72)
    values.setflags(write=False)
    return [ForecastRequest(pd.Timestamp("2020-01-01"), h, values) for h in (1, 6, 12, 24)]


class FakeBackend:
    def __init__(self):
        self.calls = []

    def points(self, inputs, horizon):
        self.calls.append((horizon, len(inputs)))
        values = []
        for context in inputs:
            assert context.shape == (72,) and context.flags.writeable
            values.append(context[-1] + np.arange(1, horizon + 1))
            # A hostile in-place backend must not affect requests or later calls.
            context[:] = -999
        return np.asarray(values)

    def forecast(self, horizon, inputs):
        return self.points(inputs, horizon), None

    def predict(self, inputs, prediction_length, batch_size, context_length):
        assert batch_size == 256 and context_length == 72
        points = self.points(inputs, prediction_length)
        # Asymmetric quantiles distinguish the chosen median from the mean.
        return [np.stack([p - 1, p, p + 4])[None, :, :] for p in points]


class WrapperTests(unittest.TestCase):
    def test_fake_validation(self):
        for cls in (TimesFMForecaster, Chronos2Forecaster):
            model = cls("unused")
            self.assertEqual(model.predict([]).shape, (0,))
            for context, horizon in ((np.ones(72), 2), (np.ones(71), 1),
                                     (np.ones((72, 1)), 1), (np.array(1), 1),
                                     (np.full(72, np.nan), 1)):
                with self.subTest(cls=cls.__name__, shape=context.shape, horizon=horizon):
                    with self.assertRaises(ValueError):
                        model.predict([ForecastRequest(pd.Timestamp("2020-01-01"), horizon, context)])

    def test_writable_copies_preserve_origin_scoped_contexts(self):
        for cls in (TimesFMForecaster, Chronos2Forecaster):
            model, backend = cls("unused"), FakeBackend()
            if cls is TimesFMForecaster:
                model._model = backend
            else:
                model._pipeline = backend
            req = requests()
            other = np.arange(101, 173, dtype=float)
            other.setflags(write=False)
            req += [ForecastRequest(pd.Timestamp("2020-01-02"), 6, other)]
            before = [r.context.copy() for r in req]
            np.testing.assert_array_equal(model.predict(req), [73, 78, 84, 96, 178])
            self.assertEqual(backend.calls, [(1, 2), (6, 2), (12, 2), (24, 2)])
            for r, original in zip(req, before):
                np.testing.assert_array_equal(r.context, original)
                self.assertFalse(r.context.flags.writeable)
            # Reuse of the same request objects must remain deterministic.
            np.testing.assert_array_equal(model.predict(req), [73, 78, 84, 96, 178])

    def test_chronos_mean_and_custom_horizons(self):
        model = Chronos2Forecaster("unused", horizons=(6,), point_statistic="mean")
        backend = model._pipeline = FakeBackend()
        np.testing.assert_array_equal(model.predict([requests()[1]]), [79])
        self.assertEqual(backend.calls, [(6, 1)])

    def test_reload_metadata_roundtrip(self):
        # Synthetic artifacts only: never amend a recorded development result.
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as tmp:
            path = Path(tmp)
            (path / "model.safetensors").write_bytes(b"synthetic weights")
            (path / "config.json").write_text("{}", encoding="utf-8")
            for cls in (TimesFMForecaster, Chronos2Forecaster):
                model = cls(path, horizons=(1, 6))
                if cls is Chronos2Forecaster:
                    model.point_statistic = "mean"
                metadata = json.loads(json.dumps(runner.model_metadata(model, "synthetic-revision")))
                self.assertFalse(metadata["reload_verified"])
                self.assertFalse(metadata["checkpoint"]["reload_verified"])
                self.assertEqual(metadata["device"], "cpu")
                self.assertFalse(Path(metadata["model_dir"]).is_absolute())
                self.assertEqual(len(metadata["weights_sha256"]), 64)
                replay = runner.reload_model(metadata)
                self.assertIs(type(replay), cls)
                self.assertEqual(replay.horizons, (1, 6))
                self.assertEqual(Path(replay.model_dir), path)
                self.assertEqual(getattr(replay, "point_statistic", "model_point"), metadata["point_statistic"])

    def test_runtime_metadata(self):
        metadata = runner.runtime_metadata()
        self.assertEqual(metadata["device"], "cpu")
        self.assertEqual(metadata["executable"], sys.executable)
        self.assertIn("chronos-forecasting", metadata["packages"])
        self.assertIn("timesfm", metadata["packages"])


def test_local_synthetic_inference():
    for cls, path in ((TimesFMForecaster, ROOT / "timesfm"), (Chronos2Forecaster, ROOT / "chronos2")):
        predictions = cls(path).predict(requests())
        assert predictions.shape == (4,)
        assert np.isfinite(predictions).all()
        print(f"PASS: {cls.__name__} local CPU inference", flush=True)


if __name__ == "__main__":
    local = "--local-inference" in sys.argv
    if local:
        sys.argv.remove("--local-inference")
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(WrapperTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if local:
        test_local_synthetic_inference()
