"""Hand-calculated checks for episode metrics (synthetic data only).

Run from the project root:
    python src/evaluation/test_episode_metrics.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.episode_metrics import (
    episode_scores, episode_summary, lead_times, observed_series,
)
from src.evaluation.event_metrics import count_episodes, find_episodes


class EpisodeTests(unittest.TestCase):
    def test_find_episodes(self):
        self.assertEqual(find_episodes([0, 5, 6, 0, 7], 4), [(1, 2), (4, 4)])
        self.assertEqual(find_episodes([5, np.nan, 5], 4), [(0, 0), (2, 2)])   # NaN breaks
        self.assertEqual(find_episodes([5, 0, 5], 4, max_gap=1), [(0, 2)])     # gap bridged
        self.assertEqual(find_episodes([5, np.nan, 5], 4, max_gap=1), [(0, 0), (2, 2)])
        self.assertEqual(find_episodes([4, 4], 4), [])                          # strictly greater
        self.assertEqual(count_episodes([5, 0, 5], 4, max_gap=1),
                         {"events": 1, "longest_span": 3, "mean_size": 2.0})

    def test_hand_calculated_scores(self):
        #            0  1  2  3  4  5  6  7  8  9
        observed = [0, 0, 5, 6, 0, 0, 0, 0, 7, 0]
        forecast = [0, 5, 0, 0, 0, 9, 0, 0, 0, 0]
        s = episode_scores(observed, forecast, 4, tolerance=1)
        # Observed episodes (2,3) and (8,8); forecast episodes (1,1) and (5,5).
        # (2,3): window [1,4] has forecast 5 at hour 1 -> hit; peak 5 vs 6 at 3 -> error -1, timing -2.
        # (8,8): window [7,9] has no exceedance -> miss; peak 0 at 7 vs 7 at 8 -> error -7, timing -1.
        # (5,5): no observed episode within [4,6] -> false alarm.
        self.assertEqual((s["hits"], s["misses"], s["false_alarms"]), (1, 1, 1))
        self.assertAlmostEqual(s["csi"], 1 / 3)
        self.assertEqual((s["hit_rate"], s["false_alarm_ratio"]), (0.5, 0.5))
        self.assertEqual((s["peak_bias"], s["peak_mae"]), (-4.0, 4.0))
        self.assertEqual((s["peak_timing_mean_h"], s["peak_timing_mae_h"]), (-1.5, 1.5))

    def test_zero_tolerance_requires_overlap(self):
        s = episode_scores([0, 0, 5, 0], [0, 5, 0, 0], 4, tolerance=0)
        self.assertEqual((s["hits"], s["misses"], s["false_alarms"]), (0, 1, 1))

    def test_late_peak_is_positive(self):
        s = episode_scores([0, 9, 5, 0], [0, 5, 9, 0], 4, tolerance=0)
        self.assertEqual(s["peak_timing_mean_h"], 1.0)
        self.assertEqual(s["peak_bias"], 0.0)

    def test_no_episodes_gives_nan_rates(self):
        s = episode_scores([0, 0], [0, 0], 4)
        self.assertEqual(s["observed_episodes"], 0)
        self.assertTrue(np.isnan(s["hit_rate"]) and np.isnan(s["csi"]))

    def test_lead_time_counts_only_forecasts_issued_before_onset(self):
        #                     0  1  2  3  4  5  6  7  8  9
        observed = np.array([0, 0, 0, 0, 0, 5, 5, 5, 0, 0])   # episode [5, 7]
        forecasts = {
            1: np.array([0, 0, 0, 0, 0, 0, 0, 5, 0, 0]),       # tau=7, origin 6 >= onset: no warning
            6: np.array([0, 0, 0, 0, 0, 0, 0, 9, 0, 0]),       # tau=7, origin 1: lead 4
            12: np.array([0, 0, 0, 0, 0, np.nan, 0, 0, 0, 0]),
        }
        self.assertEqual([r["lead_time_h"] for r in lead_times(observed, forecasts, 4)], [4])
        forecasts[1][5] = 9                                     # tau=5, origin 4: lead 1
        forecasts[6][7] = 0
        self.assertEqual([r["lead_time_h"] for r in lead_times(observed, forecasts, 4)], [1])

    def test_persistence_cannot_warn_after_a_low_hour(self):
        observed = np.array([0, 0, 0, 5, 5, 0])
        # Persistence forecast at tau = observed[tau - h]; below threshold before onset.
        forecasts = {h: np.array([np.nan] * h + list(observed[:-h])) for h in (1, 2)}
        self.assertEqual(lead_times(observed, forecasts, 4)[0]["lead_time_h"], 0)

    def test_gap_since_previous_episode(self):
        rows = lead_times(np.array([5, 0, 0, 5, 5, 0, 5]), {1: np.zeros(7)}, 4)
        self.assertTrue(np.isnan(rows[0]["gap_since_previous_h"]))
        self.assertEqual([r["gap_since_previous_h"] for r in rows[1:]], [2.0, 1.0])

    def test_summary_from_prediction_table(self):
        times = pd.date_range("2013-03-01", periods=6, freq="h")
        target = [0.0, 5.0, 5.0, 0.0, 5.0, 0.0]
        rows = []
        for h, pred in ((1, [0, 5, 0, 0, 0, 0]), (6, [0, 0, 0, 0, 0, 0])):
            rows += [{"model": "m", "horizon": h, "target_time": t, "target": y, "prediction": float(p)}
                     for t, y, p in zip(times, target, pred)]
        table = pd.DataFrame(rows).drop(index=3)  # hour 3 missing for h=1 only: still observed via h=6
        metrics, leads = episode_summary(table, {"Q": 4.0}, "validation", tolerance=0)
        self.assertEqual(metrics.set_index("horizon").hits.to_dict(), {1: 1, 6: 0})
        self.assertEqual(metrics.observed_episodes.tolist(), [2, 2])
        # h=1 predicts hour 1 from origin 0, before onset 1 -> lead 1; second episode unwarned.
        self.assertEqual(leads.lead_time_h.tolist(), [1, 0])

    def test_unscored_hour_breaks_observed_episode(self):
        times = pd.to_datetime(["2013-03-01 00:00", "2013-03-01 02:00"])
        table = pd.DataFrame({"model": "m", "horizon": 1, "target_time": times,
                              "target": [5.0, 5.0], "prediction": [5.0, 5.0]})
        observed = observed_series(table)
        self.assertEqual(len(observed), 3)
        self.assertEqual(find_episodes(observed.to_numpy(), 4), [(0, 0), (2, 2)])

    def test_conflicting_targets_rejected(self):
        t = pd.Timestamp("2013-03-01")
        table = pd.DataFrame({"model": "m", "horizon": [1, 6], "target_time": [t, t],
                              "target": [1.0, 2.0], "prediction": [0.0, 0.0]})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            observed_series(table)


if __name__ == "__main__":
    unittest.main(verbosity=2)
