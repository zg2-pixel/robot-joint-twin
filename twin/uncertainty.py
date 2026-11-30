"""Noise, resolution and bias of each signal, estimated from the data itself (no datasheet needed).

Three ideas:
  - quantization: the smallest step between distinct values tells the resolution the drive actually logged
  - noise floor: while the joint is at rest the signal should be flat, so whatever moves is noise
  - bias: two sensors measuring the same thing (torque A vs B, encoder vs command, sensor vs model) disagree by
    a steady offset = systematic error, plus a spread = random error
"""
import numpy as np
from scipy.signal import welch

REST_V = 0.005        # rad/s, below this (and no commanded motion) the joint counts as at rest
MIN_SEG = 30          # samples, shorter rest segments are ignored

UNITS = {"joint_position": "rad", "motor_position": "rad", "target_position": "rad",
         "joint_velocity": "rad/s", "motor_velocity": "rad/s", "target_velocity": "rad/s",
         "target_acceleration": "rad/s^2", "torque_sensor_a": "N m", "torque_sensor_b": "N m",
         "motor_torque": "N m", "computed_torque": "N m", "target_torque": "N m", "computed_inertia": "kg m^2",
         "motor_iq": "A", "motor_id": "A", "robot_current": "A"}
SOURCE = {"joint_position": "absolute encoder at the joint output", "motor_position": "motor encoder / gear ratio",
          "joint_velocity": "derived from the joint encoder", "motor_velocity": "derived from the motor encoder",
          "target_position": "controller (commanded)", "target_velocity": "controller (commanded)",
          "target_acceleration": "controller (commanded)", "target_torque": "controller (feed-forward)",
          "torque_sensor_a": "joint torque sensor A", "torque_sensor_b": "joint torque sensor B",
          "motor_torque": "drive, from the measured motor current", "computed_torque": "controller rigid-body model",
          "computed_inertia": "controller rigid-body model", "motor_iq": "drive current measurement (torque-forming)",
          "motor_id": "drive current measurement (magnetising)", "robot_current": "supply current of the whole arm"}


def quant_step(x, max_n=400000):
    """Smallest positive difference between distinct values. Floats that were never quantised give ~1e-9 or less."""
    u = np.unique(np.asarray(x, float)[:max_n])
    d = np.diff(u)
    d = d[d > 0]
    return float(d.min()) if len(d) else np.nan


def rest_mask(g, v_thr=REST_V):
    """Samples where this joint is not moving and not commanded to move."""
    return (np.abs(g["joint_velocity"].values) < v_thr) & (g["target_velocity"].values == 0)


def segments(mask, min_len=MIN_SEG):
    """Index arrays of contiguous True runs of at least min_len samples."""
    out, start = [], None
    m = np.asarray(mask, bool)
    for i, v in enumerate(np.r_[m, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append(np.arange(start, i))
            start = None
    return out


def psd_summary(cycles, signal, fs=100.0, nperseg=256):
    """Average Welch spectrum over cycles; returns f, P and the frequencies holding 95 / 99 % of the power."""
    Ps = []
    for g in cycles:
        x = g[signal].values
        x = x - x.mean()
        if len(x) < nperseg:
            continue
        f, P = welch(x, fs=fs, nperseg=nperseg)
        Ps.append(P)
    P = np.mean(Ps, axis=0)
    cum = np.cumsum(P) / P.sum()
    f95 = float(f[np.searchsorted(cum, 0.95)])
    f99 = float(f[np.searchsorted(cum, 0.99)])
    above40 = float(P[f >= 40].sum() / P.sum())
    return f, P, {"f95_hz": f95, "f99_hz": f99, "power_above_40hz": above40}


def ab_noise(cycles):
    """Are the two torque channels independent? On rest segments, correlate their first differences (white part)
    and their deviations from the segment mean (white + slow wander). If the cycles carry an 'arm_still' column,
    the white part is checked again with the whole arm commanded still (rules out vibration from other joints).
    Also the A-B level over the whole cycle vs at rest, because the gain mismatch makes it depend on the torque.
    Variances and covariances are averaged over segments, the same way as sigma_white / sigma_rest in the budget."""
    white, wander, still = [], [], []          # per segment: var A, var B, cov AB
    ab_cyc, a_cyc, a_rest = [], [], []

    def vc(x, y):
        return np.var(x), np.var(y), np.mean((x - x.mean()) * (y - y.mean()))

    for g in cycles:
        A = g["torque_sensor_a"].values; B = g["torque_sensor_b"].values
        rm = rest_mask(g)
        for idx in segments(rm):
            white.append(vc(np.diff(A[idx]), np.diff(B[idx])))
            wander.append(vc(A[idx] - A[idx].mean(), B[idx] - B[idx].mean()))
        if "arm_still" in g:
            for idx in segments(rm & g["arm_still"].values):
                still.append(vc(np.diff(A[idx]), np.diff(B[idx])))
        ab_cyc.append(np.mean(A - B)); a_cyc.append(np.mean(A))
        if rm.any():
            a_rest.append(np.mean(A[rm]))
    rho = lambda v: float(v[2] / np.sqrt(v[0] * v[1]))
    w, r = np.mean(white, axis=0) / 2, np.mean(wander, axis=0)     # first differences double the white variance
    out = {"rho_white": rho(w), "rho_wander": rho(r),
           "rho_white_arm_still": rho(np.mean(still, axis=0)) if still else np.nan,
           "sigma_white_a": float(np.sqrt(w[0])), "sigma_white_b": float(np.sqrt(w[1])),
           "sigma_white_a_minus_b": float(np.sqrt(w[0] + w[1] - 2 * w[2])),
           "sigma_white_a_minus_b_if_independent": float(np.sqrt(w[0] + w[1]))}
    out.update(ab_mean_cycle=float(np.mean(ab_cyc)), ab_std_cycle=float(np.std(ab_cyc)),
               torque_a_mean_cycle=float(np.mean(a_cyc)), torque_a_mean_rest=float(np.mean(a_rest)))
    return out


POSTURE_JOINTS = (2, 3, 4)   # the joints whose angles set the gravity shape of the arm


def posture_check(g, axis, moving=0.02):
    """Where does the healthy level of tau_c come from? Refit the load-side model with posture terms added
    (cos/sin of the summed angles of joints 2, 2+3, 2+3+4, i.e. the gravity shape of a vertical chain, plus the
    commanded accelerations of the neighbouring joints). Also fit the model torque and the sensor torque on their
    own with the same terms: a Coulomb-type term in the model torque would mean the controller compensates friction.
    g needs joint_position_k and target_acceleration_k of the other posture joints."""
    v = g["joint_velocity"].values; a = g["target_acceleration"].values
    m = np.abs(v) > moving
    if m.sum() < 50:
        return None
    th = [g["joint_position"].values if k == axis else g[f"joint_position_{k}"].values for k in POSTURE_JOINTS]
    phi = np.cumsum(th, axis=0)
    base = [np.ones(len(v)), np.sign(v), v, a]
    post = [f(p) for p in phi for f in (np.cos, np.sin)]
    acc = [g[f"target_acceleration_{k}"].values for k in POSTURE_JOINTS if k != axis]
    Xb = np.column_stack(base)[m]
    Xp = np.column_stack(base + post + acc)[m]
    s = g["torque_sensor_a"].values[m]; c = g["computed_torque"].values[m]
    coulomb = lambda y, X: float(np.linalg.lstsq(X, y, rcond=None)[0][1])
    return {"tc_base": coulomb(s - c, Xb), "tc_posture": coulomb(s - c, Xp),
            "model_coulomb": coulomb(c, Xp), "sensor_coulomb": coulomb(s, Xp)}


def sampling_stats(df):
    """Time step statistics and dropped samples, per the whole file."""
    dt = df.groupby("sample")["time"].diff().dropna().values
    med = float(np.median(dt))
    return {"dt_median_ms": med * 1e3, "dt_min_ms": float(dt.min()) * 1e3, "dt_max_ms": float(dt.max()) * 1e3,
            "dt_std_ms": float(dt.std()) * 1e3, "jitter_p99_ms": float(np.percentile(np.abs(dt - med), 99)) * 1e3,
            "gaps_over_1p5x": int((dt > 1.5 * med).sum()), "samples_per_cycle_mean": float(df.groupby("sample").size().mean()),
            "cycle_duration_mean_s": float(df.groupby("sample")["time"].max().mean())}
