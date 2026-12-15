"""Does each camera frame show THIS event's people pose, or the pose of the event before it?

run_real.py renders events in time order: every camera stamp (people posed at stamp + CAM_LEAD) and 3 LiDAR sub-steps
per scan (people posed at the sub-step time, no lead). Frames are split by the previous event before them:
  A: previous event is a LiDAR sub-step  -> if stale, frame shows t_prev (no lead): lag = t_prev - t_k  (~ -0..-33 ms)
  B: previous event is a camera frame    -> if stale, frame shows t_prev + LEAD:    lag = t_prev - t_k + LEAD
If frames are current, both groups show t_k + LEAD and their measured offsets agree. If stale, the measured offsets
follow the predicted lags. Same foreground-mask IoU as probe_timing.py; offsets measured per group (parabolic vertex).

python probe_stale.py <lead_ms> <Sxx> [...] -> results/<bag>.stale.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, OUT, find_bag, ro  # noqa: E402
from probe_timing import small, D, THR, MIN_FG, vertex  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

SCHED = os.path.join(_ISAAC_DIR, "real", "sched")


def events(bag):
    s = json.load(open(os.path.join(SCHED, bag + ".json"), encoding="utf-8"))
    ev = []
    for m in s["messages"]:
        if m["topic"] == "/camera/camera/color/image_raw":
            ev.append((m["stamp"], 0))
        elif m["topic"] == "/livox/lidar":
            t_s, t_e = m["stamp"], m.get("t_last", m["stamp"] + 100_000_000)
            for k in range(3):
                ev.append((int(t_s + (k + 0.5) * (t_e - t_s) / 3), 1))
    ev.sort()
    return ev


def main(lead_ms, scen):
    _, bag, od = find_bag(scen, SRC)
    _, _, idir = find_bag(scen, ISA)
    ev = events(bag)
    cam = [(j, t) for j, (t, kd) in enumerate(ev) if kd == 0]
    pred, grp = [], []
    for j, t in cam:
        tp, kp = ev[j - 1] if j else (t, 0)
        grp.append(kp)
        pred.append((tp - t) / 1e6 + (lead_ms if kp == 0 else 0.0))
    pred, grp = np.array(pred), np.array(grp)
    m = {}
    for side, d in (("o", od), ("i", idir)):
        c = ro(os.path.join(d, "bag_0.db3"))
        tid = c.execute("select id from topics where name like '%image_raw'").fetchone()[0]
        x = np.stack([small(b) for (b,) in c.execute("select data from messages where topic_id=? order by id",
                                                      (tid,))])
        c.close()
        m[side] = np.abs(x - np.median(x, 0)) > THR
    o, i = m["o"], m["i"]
    n = len(o)
    assert n == len(cam), (n, len(cam))
    fg = o.mean((1, 2))
    ok = np.array([D <= k < n - D and fg[k] > MIN_FG for k in range(n)])
    M = np.zeros((n, 2 * D + 1))
    for k in np.where(ok)[0]:
        for j, d in enumerate(range(-D, D + 1)):
            a, b = i[k], o[k + d]
            M[k, j] = (a & b).sum() / max((a | b).sum(), 1)
    out = dict(bag=bag, lead_ms=lead_ms, groups={})
    for name, sel in (("prev_lidar", (grp == 1) & ok), ("prev_camera", (grp == 0) & ok), ("all", ok)):
        if sel.sum() < 10:
            out["groups"][name] = dict(n=int(sel.sum()))
            continue
        jj, vv = vertex(M[sel].mean(0), np.argmax)
        out["groups"][name] = dict(n=int(sel.sum()), predicted_lag_if_stale_ms=round(float(pred[sel].mean()), 1),
                                   predicted_lag_if_current_ms=lead_ms, measured_vertex_frames=round(vv, 3),
                                   measured_ms=round(vv * 33.37, 1))
    # finer: prev-lidar frames in quartiles of the predicted (if stale) lag; slope measured vs predicted:
    # ~1 if frames show the previous event's pose, ~0 if they show their own
    sel = (grp == 1) & ok
    if sel.sum() >= 80:
        q = np.quantile(pred[sel], [0, 0.25, 0.5, 0.75, 1])
        bins = []
        for b0 in range(4):
            s2 = sel & (pred >= q[b0]) & ((pred < q[b0 + 1]) if b0 < 3 else (pred <= q[4]))
            jj, vv = vertex(M[s2].mean(0), np.argmax)
            bins.append(dict(n=int(s2.sum()), predicted_lag_if_stale_ms=round(float(pred[s2].mean()), 1),
                             measured_ms=round(vv * 33.37, 1)))
        out["quartiles_prev_lidar"] = bins
        x = np.array([b_["predicted_lag_if_stale_ms"] for b_ in bins])
        y = np.array([b_["measured_ms"] for b_ in bins])
        out["slope_measured_vs_stale_prediction"] = round(float(np.polyfit(x, y, 1)[0]), 2)
    with open(os.path.join(OUT, bag + ".stale.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    for s in sys.argv[2:]:
        main(float(sys.argv[1]), s)
