"""Presentation view of the twin: one self-contained page that plays the replay in the browser, so numbers,
curves and the arm move smoothly without the whole page being redrawn. Same replay log as the dashboard.

    python dashboard/present.py      # writes results/05_replay_final/present.html, open it in any browser

The dashboard shows the same page under Workspace > Presentation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dashboard import twin_view as tv

TEMPLATE = Path(__file__).with_name("present.html")
ACTIONS = ["continue", "slow", "schedule", "stop", "abstain"]
TAU_MAX = 1.8                    # limit of logs that do not record their own (D2 baseline)
DELTA = 1.0                      # final twin: limit = commissioning reference + DELTA
LEAD = 30
SIG, TAU = "\u03c3", "\u03c4"

# key, button title, subtitle, scenario in the log (None = the demo wear run), intro line when the fault starts
SCENES = [
    ("wear", "Slow wear", "simulated", None, None),
    ("friction", "Friction fault", "recorded", "S1_friction", "Friction is added to joint 2 (recorded fault cycles from here on)."),
    ("payload", "Heavier payload", "recorded", "S1_payload", "A heavier part: the task changes, the joint itself is fine."),
    ("sensor", "Sensor drift", "simulated", "S4_sensor_offset", "Torque channel A drifts by 0.5 N m; the joint itself is fine."),
    ("unseen", "Unseen fault", "recorded", "S5_unseen_wobble", "The platform starts to wobble, a fault type the classifier never saw."),
]
TRUTH = {"healthy": "healthy cycle", "friction": "friction fault on joint 2", "payload": "heavier payload",
         "collision": "collision", "electrical": "motor fault", "unseen": "unstable platform (never seen in training)"}


def _num(v, nd=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def _first(mask, after=0):
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    idx = idx[idx >= after]
    return int(idx[0]) if len(idx) else None


def _top_class(r):
    probs = {c: float(r.get(f"p_{c}", 0.0) or 0.0) for c in tv.CLASSES}
    return max(probs, key=probs.get)


def status(r, planned, stopped_at, cycle):
    """Plain-language title and one line for one cycle."""
    if stopped_at is not None and cycle > stopped_at:
        return f"Robot stopped at cycle {stopped_at}", "The replay goes on only to show what would have happened next."
    a, note, cls = r["action"], str(r["note"]), _top_class(r)
    z = _num(r["z_tc"], 1) or 0.0
    if a == "abstain":
        return "Sensor check failed", "The two torque channels disagree, so no diagnosis is made. Inspect the sensor first."
    if a == "stop":
        if bool(r.get("unknown_flag", False)):
            return "Unknown fault: stop", f"The classifier guesses {cls}, but the residual test cannot explain this cycle."
        if bool(r.get("severe_override", False)):
            return "Sudden fault: stop", f"Friction jumped {z:+.1f} {SIG} in one cycle, so the robot stops at once."
        pw = _num(r.get("p_cross_window"), 2) or 0.0
        if pw >= 0.2:
            return "Stop before the limit", f"The wear limit is now likely within the {LEAD}-cycle lead time (P = {pw:.0%})."
        return "Stop", f"Fault probability {float(r['p_fault']):.0%}, confirmed on two cycles in a row."
    if a == "schedule":
        return "Maintenance scheduled", f"Wear is confirmed. Service planned at cycle {planned}, the start of the 90 % forecast window."
    if a == "slow":
        if "consecutive votes" in note:
            return "Slowing down", "First vote to stop; one more cycle to confirm."
        if cls == "payload":
            return "Slow down: payload change", "This looks like a heavier part, not wear, so the robot slows down instead of stopping."
        return "Slowing down", "Risk is rising, so the robot runs at 70 % speed."
    if planned is not None:
        return "Running, service planned", f"Service is planned at cycle {planned}."
    if z > 2 and not bool(r.get("forecast_ready", True)):
        return "Running, watching the trend", "Friction is above its usual level, but the trend is not confirmed yet: no service date."
    return "Running normally", "Friction is inside its healthy band."


def scene_data(sf, key, title, sub, intro):
    sf = sf.reset_index(drop=True)
    if key == "wear":                # the wear story is over once the threshold alarm has fired
        b1_all = _first(sf["b1_stop"])
        sf = sf.iloc[: min(len(sf), (b1_all if b1_all is not None else len(sf)) + 25)]
    n = len(sf)
    limit = [_num(v) for v in (sf["eff_limit"] if "eff_limit" in sf else [TAU_MAX] * n)]
    lim0 = limit[0] if limit[0] is not None else TAU_MAX
    ready = sf["forecast_ready"].astype(bool).tolist() if "forecast_ready" in sf else [True] * n
    sim = "true_tc" in sf and sf["true_tc"].notna().any()
    inject = None if key == "wear" else tv.injected_from(sf)
    ticket_at = _first(sf["ticket_open"])
    planned = int(ticket_at + sf["t_plan"].iloc[ticket_at]) if ticket_at is not None else None
    stop_at = _first(sf["action"] == "stop", after=inject or 0)
    cross = tv.true_crossing(sf, lim0) if sim else None
    b1 = _first(sf["b1_stop"], after=inject or 0)
    b2 = _first(sf["b2_stop"], after=inject or 0)

    half = 4.0 * np.sqrt(tv.SPREAD ** 2 + sf["ref_tc_std"].fillna(0.0) ** 2)
    titles, texts, truths = [], [], []
    for i, r in sf.iterrows():
        t, x = status(r, planned if (ticket_at is not None and i >= ticket_at) else None, stop_at, i)
        titles.append(t)
        texts.append(x)
        if sim:
            truths.append(f"In reality (simulation): true {TAU}c = {float(r['true_tc']):.2f} N m")
        elif inject is not None and i < inject:
            truths.append("In reality: healthy warm-up cycle")
        elif isinstance(r.get("label"), str):
            truths.append(f"In reality: {TRUTH.get(r['label'], r['label'])} (recorded)")
        else:
            truths.append("In reality: torque channel A reads 0.5 N m off, the joint is healthy (simulated)")

    events = []
    if key == "wear":
        if b2 is not None and (stop_at is None or b2 < stop_at):
            events.append([b2, "base", "Classifier-only baseline would stop here, long before any real wear (false alarm).", False])
        if ticket_at is not None:
            events.append([ticket_at, "schedule", f"Wear confirmed: maintenance ticket, service planned at cycle {planned}.", True])
        slow = _first((sf["action"] == "slow") & (sf.index < (stop_at if stop_at is not None else n)), after=ticket_at or 0)
        if slow is not None:
            events.append([slow, "slow", "Risk rising: the robot slows down to 70 %.", False])
        if stop_at is not None:
            early = f", {cross - stop_at} cycles before the limit" if cross is not None and cross > stop_at else ""
            events.append([stop_at, "stop", f"Stopped{early}: the limit was likely within the {LEAD}-cycle lead time.", True])
        if cross is not None:
            events.append([cross, "truth", "Simulation truth: friction reaches the wear limit here.", True])
        if b1 is not None:
            late = " (too late)" if cross is not None and b1 > cross else ""
            events.append([b1, "base", f"The usual torque threshold alarm fires only now{late}.", True])
    else:
        events.append([inject, "fault", intro, False])
        react = _first(sf["action"] != "continue", after=inject)
        if react is not None:
            events.append([react, sf["action"].iloc[react], titles[react] + ". " + texts[react], True])
        if b2 is not None:
            events.append([b2, "base", f"Classifier-only baseline would stop, calling it {_top_class(sf.iloc[b2])}.", False])
        if b1 is not None:
            events.append([b1, "base", "The usual torque threshold alarm would stop here.", False])
    order = {"fault": 0, "base": 2}
    events.sort(key=lambda e: (e[0], order.get(e[1], 1)))

    cols = {
        "tau": [_num(v) for v in sf["tau_c"]], "ref": [_num(v) for v in sf["ref_tc"]], "half": [_num(v) for v in half],
        "kf": [_num(v) for v in sf["kf_level"]], "truth": [_num(v) for v in sf["true_tc"]] if sim else None,
        "limit": limit, "act": [ACTIONS.index(a) for a in sf["action"]], "p": [_num(v) for v in sf["p_fault"]],
        "z": [_num(v, 1) for v in sf["z_tc"]], "nmed": [_num(v, 0) for v in sf["n_median"]],
        "nlo": [_num(v, 0) for v in sf["n_lo5"]], "nhi": [_num(v, 0) for v in sf["n_hi95"]],
        "ready": [int(v) for v in ready], "title": titles, "text": texts, "truthText": truths,
    }
    top = max(v for v in cols["tau"] + (cols["truth"] or []) + [lim0] if v is not None) * 1.12
    if key == "wear":
        top = min(top, lim0 * 1.7)  # keep the healthy range readable; late what-if points may leave the plot
    # healthy level the wear is counted from: the commissioning reference under a relative limit, else the early reference
    base = lim0 - DELTA if "eff_limit" in sf and not np.isclose(lim0, TAU_MAX) else float(sf["ref_tc"].iloc[:20].mean())
    return {"key": key, "title": title, "sub": sub, "n": n, "start": 0 if inject is None else max(0, inject - 8),
            "inject": inject, "limit": lim0, "base": round(base, 3), "ymax": round(max(1.0, top), 2), "cols": cols, "events": events,
            "marks": {"ticket": ticket_at, "planned": planned, "stop": stop_at, "cross": cross, "b1": b1, "b2": b2}}


def arm_data(frames=72):
    """Positions of the schematic arm over one pick-and-place (recorded joint angles when the cache exists)."""
    try:
        _, template, _ = tv.load_poses()
    except Exception:
        template = tv.synthetic_cycle()
    q = np.asarray(template, dtype=float)
    q = q[np.linspace(0, len(q) - 1, frames).astype(int)]
    pts = [np.round(tv.fk(row), 3).tolist() for row in q]
    return {"frames": pts}


def build_payload(log, runs_path):
    names = tv.scenario_names(log)
    scenes = []
    for key, title, sub, name, intro in SCENES:
        if name is None:
            name = tv.demo_scenario(names, Path(runs_path))
            sub = f"simulated, run {name.replace('S2_run', '')}" if name.startswith("S2_run") else sub
        if name in names:
            scenes.append(scene_data(tv.scenario_frame(log, name), key, title, sub, intro))
    return {"scenes": scenes, "arm": arm_data(), "lead": LEAD}


def page_html(log, runs_path):
    data = json.dumps(build_payload(log, runs_path), separators=(",", ":"), ensure_ascii=True)
    return TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data)


def main():
    path = tv.FINAL_LOG_PATH if tv.FINAL_LOG_PATH.exists() else tv.LOG_PATH
    out = path.parent / "present.html"
    out.write_text(page_html(tv.load_log(path), path.parent / "S2_runs.csv"), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
