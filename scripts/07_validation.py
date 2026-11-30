"""Step 7 (Deliverable 4): checks on the twin itself - regression test, monitors, raw-waveform skew test.

    python scripts/07_validation.py            # about a minute, V1 runs on all cores
    python scripts/07_validation.py --no-raw   # skip V3, which reads the 100 Hz parquet

V1  closed-loop slow wear: fixed 1.80 N m limit vs relative limit on the tracked reference (Deliverable 3)
    vs relative limit anchored at commissioning (the fix). Regression test for the defect found after D3.
V2  slow channel-A offset: the per-cycle adaptive A-B check against the monitoring guard (twin/monitor.py).
V3  sample skew between torque channel A and the controller signals, refitted on the raw waveforms (E6).
V4  monitoring drill: normal -> batch change -> slow sensor offset -> service -> slow wear, with the KPIs.
Writes results/07_validation/: summary.json, v1_runs.csv, v2_guard.csv, v3_skew.csv, v4_drill.csv, figures/.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")      # one thread per worker, the pool does the parallel part
import sys, json, time, argparse
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from twin import detect as DT
from twin.loop import OODATwin
from twin.monitor import Monitor, ab_band, BANDS

CYCLES = os.path.join(ROOT, "results", "03_detect", "cycles_axis2.csv")
OUT = os.path.join(ROOT, "results", "07_validation")
FIG = os.path.join(OUT, "figures")
K, TAU_MAX, DELTA = 4.0, 1.8, 1.0
TRUSTED = ("payload", "electrical")
POLICIES = {"fixed": dict(delta_tau_max=None),
            "tracked": dict(delta_tau_max=DELTA, anchor_limit=False),
            "anchored": dict(delta_tau_max=DELTA, anchor_limit=True)}
NAMES = {"fixed": "fixed 1.80 N m", "tracked": "relative, tracked ref (D3)", "anchored": "relative, anchored (fix)"}
RATES = [0.0, 0.002, 0.004, 0.008, 0.016]
REPS = 3
BATCHES = ["PRE_A", "PRE_B", "BETWEEN_A", "BETWEEN_B", "BETWEEN_C"]
COL = {"fixed": "#8C8C8C", "tracked": "#C46B3A", "anchored": "#3F7D58", "blue": "#234B69"}


def setup(seed=0):
    """Same seed-0 split and classifier as the ten-seed evaluation (scripts/06_multiseed_eval.py)."""
    T = pd.read_csv(CYCLES, index_col=0)
    T["label"] = DT.label_for_joint(T, 2)
    normal = T[T.category_name == "normal"]
    lab = T[T.label.isin(DT.CLASSES)]
    tr, _ = train_test_split(lab.index, test_size=0.3, stratify=lab.label, random_state=seed)
    clf = DT.make_classifier("nb", cv=3).fit(lab.loc[tr, DT.FEATURES], lab.loc[tr, "label"].to_numpy(dtype=object))
    ref = normal.loc[normal.index.intersection(tr)]
    held = normal.loc[normal.index.difference(tr)]
    return T, normal, ref, held, clf


def make_twin(ref, clf, seed=0, **kw):
    return OODATwin(ref, clf, tau_max=TAU_MAX, k=K, seed=seed, trusted=TRUSTED, severe_z=6.0,
                    adaptive_health=True, gate_forecast=True, **kw)


# ---------------------------------------------------------------- V1: slow wear in closed loop
_W = {}


def _init():
    _, _, ref, held, clf = setup()
    _W.update(ref=ref, held=held[held.variant == "PRE_A"], clf=clf, warm=ref.sort_index().iloc[:40])


def run_drift(job):
    policy, rate, rep = job
    tw = make_twin(_W["ref"], _W["clf"], seed=rep, **POLICIES[policy])
    for _, r in _W["warm"].iterrows():
        tw.step_from_features(r, use_forecast=False)
    n = 300 if rate == 0 else int(np.ceil(1.6 / rate)) + 1
    seq = _W["held"].sample(n=n, replace=True, random_state=100 + rep)
    out = []
    for k, (_, r) in enumerate(seq.iterrows()):
        r = r.copy()
        r["load_coulomb"] = r["load_coulomb"] + rate * k
        t0 = time.perf_counter()
        rec = tw.step_from_features(r, use_forecast=True)
        out.append({"policy": policy, "rate": rate, "rep": rep, "k": k, "shift": rate * k, "action": rec["action"],
                    "eff_limit": rec["eff_limit"], "ref_tc": rec["ref_tc"], "kf_level": rec["kf_level"],
                    "ms": 1000 * (time.perf_counter() - t0)})
    return out


def first_shift(g, action):
    hit = g[g.action == action]
    return float(hit["shift"].iloc[0]) if len(hit) else np.nan


def v1(pool):
    jobs = [(p, r, rep) for p in POLICIES for r in RATES for rep in range(REPS)]
    R = pd.DataFrame([row for out in pool.map(run_drift, jobs) for row in out])
    R.to_csv(os.path.join(OUT, "v1_runs.csv"), index=False)
    rows = []
    for (p, rate, rep), g in R.groupby(["policy", "rate", "rep"]):
        if rate == 0:
            rows.append({"policy": p, "rate": rate, "rep": rep,
                         "false_stop_per_100": 100 * float((g.action == "stop").mean()),
                         "false_slow_per_100": 100 * float((g.action == "slow").mean()),
                         "false_ticket": int((g.action == "schedule").sum())})
            continue
        t, s = first_shift(g, "schedule"), first_shift(g, "stop")
        act = np.nanmin([t, s]) if np.isfinite([t, s]).any() else np.nan
        rows.append({"policy": p, "rate": rate, "rep": rep, "ticket_at": t, "stop_at": s, "first_action_at": act,
                     "acted_before_limit": bool(act < DELTA) if act == act else False,
                     "lead_cycles": float((DELTA - act) / rate) if act == act else np.nan})
    S = pd.DataFrame(rows)
    table = {}
    for p in POLICIES:
        h = S[(S.policy == p) & (S.rate == 0)]
        entry = {"healthy": {"false_stop_per_100": float(h.false_stop_per_100.mean()),
                             "false_slow_per_100": float(h.false_slow_per_100.mean()),
                             "false_tickets": int(h.false_ticket.sum()), "cycles": int(300 * len(h))}}
        for rate in RATES[1:]:
            d = S[(S.policy == p) & (S.rate == rate)]
            entry[f"{rate:.3f}"] = {"ticket_at_Nm": float(d.ticket_at.median()), "stop_at_Nm": float(d.stop_at.median()),
                                    "acted_before_limit": int(d.acted_before_limit.sum()), "runs": int(len(d)),
                                    "never_stopped": int(d.stop_at.isna().sum()),
                                    "median_lead_cycles": float(d.lead_cycles.median())}
        table[p] = entry
    ms = R.ms.to_numpy()
    latency = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "n": int(len(ms))}
    return R, table, latency


def fig_v1(R, table):
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    g = R[(R.rate == 0.004) & (R.rep == 0)]
    base = g[g.policy == "anchored"]
    ax[0].plot(base.k, base.kf_level, color=COL["blue"], lw=1.3, label=r"Kalman level of $\tau_c$")
    for p in POLICIES:
        gp = g[g.policy == p]
        ax[0].plot(gp.k, gp.eff_limit, color=COL[p], lw=1.2, ls="--" if p != "anchored" else "-", label=f"limit: {NAMES[p]}")
        st = gp[gp.action == "stop"]
        if len(st):
            ax[0].plot(st.k.iloc[0], st.kf_level.iloc[0], "v", color=COL[p], ms=8)
        tk = gp[gp.action == "schedule"]
        if len(tk):
            ax[0].plot(tk.k.iloc[0], tk.kf_level.iloc[0], "o", mfc="white", color=COL[p], ms=7)
    ax[0].set_xlabel("cycle (drift 0.004 N m per cycle)")
    ax[0].set_ylabel(r"$\tau_c$ [N m]")
    ax[0].set_title("one run: o ticket, v stop", fontsize=10)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    rates = RATES[1:]
    for p in POLICIES:
        y = [table[p][f"{r:.3f}"]["stop_at_Nm"] for r in rates]
        y = [np.nan if v != v else v for v in y]
        ax[1].plot(range(len(rates)), y, "o-", color=COL[p], label=NAMES[p])
        for i, r in enumerate(rates):
            if table[p][f"{r:.3f}"]["never_stopped"] == table[p][f"{r:.3f}"]["runs"]:
                ax[1].text(i, 1.62, "never", color=COL[p], ha="center", fontsize=8)
    ax[1].axhline(DELTA, color="k", lw=0.8, ls=":")
    ax[1].text(len(rates) - 1, DELTA + 0.03, "relative limit", ha="right", fontsize=8)
    ax[1].set_xticks(range(len(rates)))
    ax[1].set_xticklabels([f"{r:g}" for r in rates])
    ax[1].set_ylim(0, 1.75)
    ax[1].set_xlabel("drift rate [N m per cycle]")
    ax[1].set_ylabel("drift at first stop [N m]")
    ax[1].set_title("median of three runs", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_limit_regression.png"), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- V2: slow A-B offset, per-cycle check vs guard
def v2(normal, ref, held):
    rows, quiet = [], []
    for b in BATCHES:                                  # is the guard quiet on a healthy batch it has never seen?
        other = normal[normal.variant != b]
        hc = DT.HealthCheck(other, k=K, adaptive=True, lam=0.98)
        mu, half = ab_band(other)
        alarms = 0
        for _, r in normal[normal.variant == b].sort_index().iterrows():
            bad = any(hc(r).values())
            hc.update(r, healthy=not bad)
            alarms += abs(hc.band["sensor_ab_mean"][0] - mu) > half
        quiet.append({"held_out": b, "cycles": int((normal.variant == b).sum()), "guard_alarms": int(alarms),
                      "band": [round(mu - half, 3), round(mu + half, 3)]})
    mu, half = ab_band(ref)
    for b in ["PRE_A", "PRE_B"]:
        pool = held[held.variant == b]
        for offset in (0.3, 0.5):
            for ramp in (1, 100, 200, 400):
                seq = pool.sample(n=150 + ramp + 150, replace=True, random_state=7)
                hc = DT.HealthCheck(ref, k=K, adaptive=True, lam=0.98)
                flags, guard_at = [], None
                for i, (_, r) in enumerate(seq.iterrows()):
                    r = r.copy()
                    r["sensor_ab_mean"] += offset * min(1.0, max(0, i - 149) / ramp)
                    bad = any(hc(r).values())
                    hc.update(r, healthy=not bad)
                    flags.append(bad)
                    if guard_at is None and i >= 150 and abs(hc.band["sensor_ab_mean"][0] - mu) > half:
                        guard_at = i - 150
                f = np.array(flags)
                rows.append({"batch": b, "offset": offset, "ramp": ramp,
                             "check_flags_during_ramp": float(f[150:150 + ramp].mean()),
                             "check_flags_after_ramp": float(f[150 + ramp:].mean()),
                             "guard_cycles_after_ramp_start": guard_at})
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(OUT, "v2_guard.csv"), index=False)
    return {"band": [mu - half, mu + half], "leave_one_batch_out": quiet, "ramps": rows}


# ---------------------------------------------------------------- V3: sample skew on the raw waveforms (E6)
def v3(T):
    from twin import dataset as D
    from twin.physics import fit_friction
    keep = T.index[(T.category_name == "normal") | T.variant.isin(["A2_A", "A2_B"])]
    df = D.load_axis(2)
    df = df[df["sample"].isin(keep)]
    rows, fit_ms = [], []
    for s, g in df.groupby("sample", sort=False):
        a, m = g["torque_sensor_a"].to_numpy(), g["computed_torque"].to_numpy()
        v, acc = g["joint_velocity"].to_numpy(), g["target_acceleration"].to_numpy()
        for k in range(-3, 7):
            if k > 0:
                r, vv, aa = a[k:] - m[:-k], v[:-k], acc[:-k]
            elif k < 0:
                r, vv, aa = a[:k] - m[-k:], v[-k:], acc[-k:]
            else:
                r, vv, aa = a - m, v, acc
            t0 = time.perf_counter()
            fit = fit_friction(r, vv, aa)
            if k == 0:
                fit_ms.append(1000 * (time.perf_counter() - t0))
            rows.append({"sample": int(s), "lag": k, "tc": float(fit["coulomb"]), "noise": float(fit["noise"]),
                         "variant": T.loc[s, "variant"]})
    X = pd.DataFrame(rows)
    X.to_csv(os.path.join(OUT, "v3_skew.csv"), index=False)
    base = X[X.lag == 0].set_index("sample").tc
    X["dtc"] = X.tc - X["sample"].map(base)
    h0 = X[(X.lag == 0) & X.variant.isin(BATCHES)]
    mu, sd = float(h0.tc.mean()), float(h0.tc.std(ddof=1))
    out = {"healthy_mean": mu, "healthy_sd": sd, "fit_ms_median": float(np.median(fit_ms)), "by_skew": {}}
    # timing check (twin/monitor.alignment_check): best-fitting lag among 0..4 against the commissioning one;
    # a stream slipped by s samples is the recording read at lag s + candidate
    N = X.pivot(index="sample", columns="lag", values="noise")
    healthy_ids = X[(X.lag == 0) & X.variant.isin(BATCHES)]["sample"]
    cands = np.arange(0, 5)
    best0 = cands[N.loc[healthy_ids, list(cands)].to_numpy().argmin(axis=1)]
    k0 = int(pd.Series(best0).mode().iloc[0])
    out["nominal_lag"] = k0
    out["nominal_lag_share"] = float((best0 == k0).mean())
    out["noise_by_lag"] = {int(k): float(v) for k, v in X[X.variant.isin(BATCHES)].groupby("lag").noise.median().items()}
    for s_ in (-2, -1, 0, 1, 2):
        best = cands[N.loc[healthy_ids, list(s_ + cands)].to_numpy().argmin(axis=1)]
        out.setdefault("timing_flag_rate", {})[s_] = float((best != k0).mean())
    for k, g in X[X.lag.abs() <= 2].groupby("lag"):
        h = g[g.variant.isin(BATCHES)]
        fb = g[g.variant == "A2_B"]
        out["by_skew"][int(k)] = {"mean_dtc": float(h.dtc.mean()), "sd_dtc": float(h.dtc.std(ddof=1)),
                                  "p95_abs_dtc": float(h.dtc.abs().quantile(0.95)),
                                  "healthy_false_alarm": float(((h.tc - mu).abs() > K * sd).mean()),
                                  "levelB_recall": float(((fb.tc - mu).abs() > K * sd).mean())}
    return out


# ---------------------------------------------------------------- V4: monitoring drill
def v4(ref, held, clf):
    mu, half = ab_band(ref)
    pa, pb = held[held.variant == "PRE_A"], held[held.variant == "PRE_B"]
    phases = [("normal", pa.sample(250, replace=True, random_state=1)),
              ("batch change", pb.sample(250, replace=True, random_state=2)),
              ("slow sensor offset", pb.sample(250, replace=True, random_state=3)),
              ("service, then slow wear", pb.sample(300, replace=True, random_state=4))]
    tw = make_twin(ref, clf, seed=0, **POLICIES["anchored"])
    for _, r in ref.sort_index().iloc[:40].iterrows():
        tw.step_from_features(r, use_forecast=False)
    mon = Monitor(mu, half, tc_ref=tw.limit_ref)
    rows, i = [], 0
    for name, part in phases:
        if name.startswith("service"):
            tw.recalibrate()          # sensor fixed: limit, trend filter and A-B baseline re-commissioned, signed off
        for j, (_, r) in enumerate(part.iterrows()):
            r = r.copy()
            offset = 0.5 * min(1.0, (j + 1) / 200) if name == "slow sensor offset" else 0.0
            wear = 0.004 * j if name.startswith("service") else 0.0
            r["sensor_ab_mean"] += offset
            r["load_c0"] += offset                                             # a channel-A offset moves c0 too
            r["load_coulomb"] += wear
            rec = tw.step_from_features(r, use_forecast=True)
            kpi, alerts = mon.step(rec, tw.health.band["sensor_ab_mean"][0])
            rows.append({"cycle": i, "phase": name, "tc": r["load_coulomb"], "ab": r["sensor_ab_mean"],
                         "offset": offset, "wear": wear, "action": rec["action"], "ref_tc": rec["ref_tc"],
                         "eff_limit": rec["eff_limit"], "kf_level": rec["kf_level"], **kpi,
                         "alert_sensor": "sensor" in alerts, "alert_reference": "reference" in alerts,
                         "alert_calibration": "calibration" in alerts})
            i += 1
    Dr = pd.DataFrame(rows)
    Dr.to_csv(os.path.join(OUT, "v4_drill.csv"), index=False)

    def first(cond):
        hit = Dr[cond]
        return int(hit.cycle.iloc[0]) if len(hit) else None
    start = {n: int(Dr[Dr.phase == n].cycle.iloc[0]) for n, _ in phases}
    off, wear = Dr.phase == "slow sensor offset", Dr.phase.str.startswith("service")
    ev = {"phase_start": start, "band": [mu - half, mu + half], "limit": float(tw.limit_ref + DELTA),
          "calibration_alert_cycle": first(wear & Dr.alert_calibration),
          "slow_share_during_offset": float((Dr[off].action == "slow").mean()),
          "alerts_before_offset": int(Dr[Dr.cycle < start["slow sensor offset"]][["alert_sensor", "alert_reference", "alert_calibration"]].any(axis=1).sum()),
          "abstain_share_during_offset": float((Dr[off].action == "abstain").mean()),
          "sensor_alert_cycle": first(off & Dr.alert_sensor),
          "reference_alert_cycle": first(wear & Dr.alert_reference),
          "ticket_cycle": first(wear & (Dr.action == "schedule")),
          "stop_cycle": first(wear & (Dr.action == "stop"))}
    for key in ("sensor_alert_cycle",):
        c = ev[key]
        ev["offset_at_sensor_alert"] = None if c is None else float(Dr.loc[c, "offset"])
    for key in ("reference_alert_cycle", "calibration_alert_cycle", "ticket_cycle", "stop_cycle"):
        c = ev[key]
        ev[key.replace("_cycle", "_wear_Nm")] = None if c is None else float(Dr.loc[c, "wear"])
    healthy = Dr[Dr.cycle < start["slow sensor offset"]]
    ev["kpi_healthy_phases"] = {"z_std_median": float(healthy.z_std.median()), "cover90_median": float(healthy.cover90.median()),
                                "alarm_per_100_max": float(healthy.alarm_per_100.max()),
                                "abstain_per_100_max": float(healthy.abstain_per_100.max())}
    return Dr, ev


def fig_v4(Dr, ev):
    fig, ax = plt.subplots(4, 1, figsize=(9.6, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.6, 1.2, 0.6]})
    x = Dr.cycle
    for a in ax:
        for n, c0 in ev["phase_start"].items():
            a.axvline(c0, color="0.8", lw=0.8)
    for n, c0 in ev["phase_start"].items():
        ax[0].text(c0 + 4, 2.25, n, fontsize=8, color="0.3", va="top")
    ax[0].plot(x, Dr.tc, ".", ms=2, color="0.6", label=r"per-cycle $\tau_c$")
    ax[0].plot(x, Dr.ref_tc, color=COL["blue"], lw=1.2, label="tracked reference")
    ax[0].plot(x, Dr.eff_limit, color=COL["anchored"], lw=1.4, label="anchored limit (fix)")
    ax[0].plot(x, Dr.ref_tc + DELTA, color=COL["tracked"], lw=1.1, ls=":", label="tracked limit (D3)")
    ax[0].set_ylabel(r"$\tau_c$ [N m]")
    ax[0].set_ylim(0, 2.3)
    ax[0].legend(frameon=False, fontsize=7.5, loc="center left", ncol=2)
    lo, hi = ev["band"]
    ax[1].axhspan(lo, hi, color=COL["anchored"], alpha=0.08)
    ax[1].plot(x, Dr.ab, ".", ms=2, color="0.6", label="per-cycle A-B mean")
    ax[1].plot(x, Dr.ab_tracked, color=COL["blue"], lw=1.2, label="mean tracked by the per-cycle check")
    ax[1].axhline(hi, color=COL["anchored"], lw=1, ls="--", label="monitor guard band")
    ax[1].axhline(lo, color=COL["anchored"], lw=1, ls="--")
    ax[1].set_ylabel("A-B [N m]")
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    (zl, zh), (cl, ch) = BANDS["z_std"], BANDS["cover90"]
    ax[2].plot(x, Dr.z_std, color=COL["blue"], lw=1.1, label=f"std of z (band {zl:g}-{zh:g})")
    ax[2].plot(x, Dr.cover90, color=COL["tracked"], lw=1.1, label=f"90 % band coverage (band {cl:g}-{ch:g})")
    ax[2].axhspan(cl, ch, color=COL["tracked"], alpha=0.08)
    ax[2].set_ylabel("KPI, last 100")
    ax[2].set_ylim(0.4, 1.6)
    ax[2].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    colors = {"continue": "#D9E8DC", "slow": "#E9C46A", "schedule": "#4C78A8", "stop": "#B23A3A", "abstain": "#7F7F7F"}
    ax[3].bar(x, np.ones(len(x)), width=1.0, color=[colors[a] for a in Dr.action])
    for key, y, mk in (("alert_sensor", 1.15, "s"), ("alert_reference", 1.15, "^"), ("alert_calibration", 1.15, "D")):
        hit = Dr[Dr[key]]
        if len(hit):
            ax[3].plot(hit.cycle.iloc[0], y, mk, color="k", ms=5, clip_on=False)
    ax[3].set_yticks([])
    ax[3].set_ylim(0, 1.3)
    ax[3].set_xlabel("cycle   (strip: action; first monitor alerts: square sensor, diamond calibration, triangle reference)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in colors]
    ax[3].legend(handles, list(colors), frameon=False, ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.9))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_monitoring_drill.png"), dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-raw", action="store_true", help="skip V3 (raw 100 Hz parquet)")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    T, normal, ref, held, clf = setup()
    summary = {"seed": 0, "delta_tau_max": DELTA, "tau_max": TAU_MAX, "rates": RATES, "reps": REPS}
    with Pool(min(len(POLICIES) * len(RATES) * REPS, os.cpu_count() or 4), initializer=_init) as pool:
        R, table, latency = v1(pool)
    summary["V1"] = table
    summary["latency_step_with_forecast"] = latency
    fig_v1(R, table)
    print("V1 done", round(time.time() - t0), "s")
    summary["V2"] = v2(normal, ref, held)
    print("V2 done", round(time.time() - t0), "s")
    if not args.no_raw:
        summary["V3"] = v3(T)
        print("V3 done", round(time.time() - t0), "s")
    Dr, ev = v4(ref, held, clf)
    summary["V4"] = ev
    fig_v4(Dr, ev)
    print("V4 done", round(time.time() - t0), "s")
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("V1", "latency_step_with_forecast")}, indent=1, default=float))


if __name__ == "__main__":
    main()
