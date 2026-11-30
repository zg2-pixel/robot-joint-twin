"""Regression tests for the Deliverable 4 fixes: the relative wear limit under slow drift, re-baselining
after a service, and the monitoring guards."""
import unittest
import numpy as np
import pandas as pd

from twin.detect import FEATURES, make_classifier
from twin.loop import OODATwin
from twin.monitor import Monitor


def healthy_table(n=60, seed=2):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(0, 0.1, n) for c in FEATURES})
    df["load_coulomb"] = 0.58 + rng.normal(0, 0.15, n)
    df["load_c0"] = -6.9 + rng.normal(0, 0.08, n)
    df["sensor_ab_mean"] = 0.48 + rng.normal(0, 0.05, n)
    df["sensor_ab_std"] = 0.65 + rng.normal(0, 0.02, n)
    df["duration"] = 11.0 + rng.normal(0, 0.1, n)
    df["variant"] = "PRE_A"
    return df


def slow_drift_actions(anchor, rate=0.01, n=160):
    df = healthy_table()
    y = np.array(["healthy"] * 45 + ["friction"] * 15, dtype=object)
    df.loc[45:, "load_coulomb"] = 2.0
    clf = make_classifier("nb", cv=3).fit(df[FEATURES], y)
    tw = OODATwin(df.iloc[:45], clf, tau_max=1.8, delta_tau_max=1.0, severe_z=6.0, adaptive_health=True,
                  gate_forecast=True, anchor_limit=anchor)
    out = []
    for k in range(n):
        row = df.iloc[k % 45].copy()
        row["load_coulomb"] += rate * k
        out.append((rate * k, tw.step_from_features(row)["action"]))
    return out


def first_stop(anchor):
    stops = [shift for shift, a in slow_drift_actions(anchor) if a == "stop"]
    return stops[0] if stops else np.inf


class ValidationTest(unittest.TestCase):
    def test_tracked_limit_stops_late_or_never(self):
        # the Deliverable 3 behaviour: the limit rides on a reference that follows the drift
        self.assertGreater(first_stop(anchor=False), 1.3)

    def test_anchored_limit_stops_at_the_limit(self):
        self.assertLess(first_stop(anchor=True), 1.1)

    def test_recalibrate_moves_the_limit_and_restarts_the_trend(self):
        df = healthy_table()
        clf = make_classifier("nb", cv=3).fit(df[FEATURES], np.array(["healthy"] * 30 + ["friction"] * 30, dtype=object))
        tw = OODATwin(df, clf, tau_max=1.8, delta_tau_max=1.0)
        self.assertAlmostEqual(tw._effective_limit(5.0), tw.ref_tc0 + 1.0)
        tw.kf.onset = 7
        self.assertEqual(tw.recalibrate(0.7), 0.7)
        self.assertAlmostEqual(tw._effective_limit(5.0), 1.7)
        self.assertIsNone(tw.kf.onset)

    def test_monitor_guards(self):
        mon = Monitor(ab_ref=0.45, ab_guard=0.3, tc_ref=0.58, tc_guard=0.3, window=20)
        rec = {"action": "continue", "sensor_ok": True, "z_tc": 0.1, "ref_tc": 0.6}
        self.assertEqual(mon.step(rec, 0.5)[1], [])
        self.assertIn("sensor", mon.step(rec, 0.8)[1])
        self.assertIn("reference", mon.step(dict(rec, ref_tc=0.95), 0.5)[1])


if __name__ == "__main__":
    unittest.main()
