"""Outer loop of the twin: is the twin itself still trustworthy?

The per-cycle OODA loop (twin/loop.py) decides about the joint. This one watches the twin over many cycles and
says when to look at the sensors, recalibrate or fall back. It only reads what the twin already logs, plus the
A-B mean that the health check tracks. Bands come from the healthy validation runs (Deliverables 1-3).
"""
import numpy as np
import pandas as pd
from .physics import fit_friction

# KPI bands on presumed-healthy cycles (continue, sensor ok, no 4-sigma flag)
BANDS = {                          # about 3 sigma of a 100-cycle window around the nominal value
    "z_std": (0.75, 1.25),         # spread of the standardised tau_c residual, 1 when the band is honest
    "cover90": (0.80, 0.99),       # share inside the 90 % predictive band (|z| < 1.645)
}
# alarm and abstain rates are logged too, but judged by a person: only an inspection tells a false alarm


def ab_band(ref_table, k=4.0):
    """Commissioning band of the A-B mean: mean of the batch means +- k spreads of the batch means."""
    means = ref_table.groupby("variant")["sensor_ab_mean"].mean()
    return float(means.mean()), float(k * means.std(ddof=1))


class Monitor:
    def __init__(self, ab_ref, ab_guard, tc_ref, tc_guard=0.3, window=100):
        """ab_ref, ab_guard: commissioning A-B mean and the half width of its band.
        tc_ref, tc_guard: commissioning reference of tau_c and how far the tracked reference may wander."""
        self.ab_ref, self.ab_guard = ab_ref, ab_guard
        self.tc_ref, self.tc_guard = tc_ref, tc_guard
        self.window = window
        self.rows = []

    def step(self, rec, ab_tracked):
        """rec: one OODATwin log record. Returns (kpis, alerts) for this cycle."""
        healthy = (rec["action"] == "continue") and rec["sensor_ok"] and abs(rec["z_tc"]) < 4.0
        self.rows.append({"z": rec["z_tc"], "healthy": healthy, "action": rec["action"]})
        W = pd.DataFrame(self.rows[-self.window:])
        h = W[W.healthy]
        kpi = {"ab_tracked": float(ab_tracked), "ref_shift": float(rec["ref_tc"] - self.tc_ref),
               "z_std": float(h.z.std()) if len(h) > 20 else np.nan,
               "cover90": float((h.z.abs() < 1.645).mean()) if len(h) > 20 else np.nan,
               "alarm_per_100": 100.0 * float(W.action.isin(["slow", "stop"]).mean()),
               "abstain_per_100": 100.0 * float((W.action == "abstain").mean())}
        alerts = []
        if abs(ab_tracked - self.ab_ref) > self.ab_guard:
            alerts.append("sensor")         # slow offset the per-cycle check has followed
        if abs(kpi["ref_shift"]) > self.tc_guard:
            alerts.append("reference")      # tracked tau_c far from commissioning: drift or batch change, review
        if len(W) >= self.window:
            for key, (lo, hi) in BANDS.items():
                if kpi[key] == kpi[key] and not lo <= kpi[key] <= hi:
                    alerts.append("calibration")
                    break
        return kpi, alerts


def alignment_check(a, model, v, acc, lags=(0, 1, 2, 3, 4)):
    """Are torque channel A and the controller signals still in step? Refit the friction model with A shifted by
    a few samples and return the lag with the smallest residual. On joint 2 that is 2 samples (A trails the
    model torque by about 20 ms) on 99.5 % of healthy cycles, so another value means the streams slipped.
    One sample of slip moves tau_c by about 0.55 N m (scripts/07_validation.py, V3)."""
    best, best_noise = 0, np.inf
    for k in lags:
        if k > 0:
            r, vv, aa = a[k:] - model[:-k], v[:-k], acc[:-k]
        elif k < 0:
            r, vv, aa = a[:k] - model[-k:], v[-k:], acc[-k:]
        else:
            r, vv, aa = a - model, v, acc
        noise = fit_friction(r, vv, aa)["noise"]
        if noise < best_noise:
            best, best_noise = k, noise
    return best
