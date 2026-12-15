"""Isaac dense-LiDAR person hits (out/real/<bag>/person_hits.npz) vs the render event that preceded each LiDAR sub-step.
run_real.py renders camera frames (people posed at t+40 ms, L.. people hidden) and LiDAR sub-steps (all people) interleaved;
this checks (a) whether L.. people get hits after a camera event, (b) whether P.. hits sit at the previous event's pose.
python lag_check.py S01 S08 ... -> lag_check.json"""
import json, os, sys
import numpy as np
from vcommon import bio, SCEN, HERE, ROOT

res = {}
for sc in sys.argv[1:] or [f"S0{i}" for i in range(1, 10)]:
    bag = SCEN[sc]["bag_name"]
    z = np.load(os.path.join(ROOT, "out", "real", bag, "person_hits.npz"))
    t, n, p = z["t"], z["n"], z["p"]; off = np.concatenate([[0], np.cumsum(n)])
    ev = []
    for m_ in bio.load_schedule(bag)["messages"]:
        if m_["topic"] == "/camera/camera/color/image_raw": ev.append((m_["stamp"], 0))
        elif m_["topic"] == "/livox/lidar":
            ts, te = m_["stamp"], m_.get("t_last", m_["stamp"] + 100_000_000)
            for k in range(3): ev.append((int(ts + (k + 0.5) * (te - ts) / 3), 1))
    ev.sort(); prev = {}
    for a, b in zip(ev[:-1], ev[1:]):
        if b[1] == 1: prev[b[0]] = (a[1], a[0] + (40_000_000 if a[1] == 0 else 0))
    tr = json.load(open(os.path.join(ROOT, "real", "tracks_refined", sc + ".json"), encoding="utf-8"))
    vis = {"L": {0: [0, 0], 1: [0, 0]}, "P": {0: [0, 0], 1: [0, 0]}}; shift = {0: [], 1: []}
    for q in tr["people"]:
        S = np.array([s[:3] for s in q["samples"]], float); segs = q.get("segments") or [[S[0, 0], S[-1, 0]]]
        kind = "L" if q["id"].startswith("L") else "P"
        for i in range(len(t)):
            T = int(t[i])
            if T not in prev or not any(a <= T <= b for a, b in segs): continue
            pk, Tp = prev[T]
            P0 = np.array([np.interp(T, S[:, 0], S[:, 1]), np.interp(T, S[:, 0], S[:, 2])])
            if np.hypot(*P0) > 12: continue
            qq = p[off[i]:off[i + 1]]; d = np.hypot(qq[:, 0] - P0[0], qq[:, 1] - P0[1])
            vis[kind][pk][0] += 1; vis[kind][pk][1] += int((d < 0.5).sum() >= 3)
            if kind == "P" and any(a + 3e8 <= T <= b - 3e8 for a, b in segs):
                P1 = np.array([np.interp(Tp, S[:, 0], S[:, 1]), np.interp(Tp, S[:, 0], S[:, 2])]); step = np.linalg.norm(P1 - P0)
                m = d < 0.6
                if step >= 0.03 and m.sum() >= 10:
                    shift[pk].append((float((qq[m, :2].mean(0) - P0) @ ((P1 - P0) / step)), float(step)))
    res[sc] = dict(hit_rate={k: {("after_camera" if pk == 0 else "after_lidar"): [v[0], round(v[1] / max(1, v[0]), 3)] for pk, v in d.items()} for k, d in vis.items()},
                   P_hit_shift_toward_prev_event_pose={("after_camera" if pk == 0 else "after_lidar"): (None if not v else dict(
                       n=len(v), step_med=round(float(np.median(np.array(v)[:, 1])), 3), shift_med=round(float(np.median(np.array(v)[:, 0])), 3),
                       ratio_med=round(float(np.median(np.array(v)[:, 0] / np.array(v)[:, 1])), 2))) for pk, v in shift.items()})
    print(sc, json.dumps(res[sc]), flush=True)
json.dump(res, open(os.path.join(HERE, "lag_check.json"), "w"), indent=1)
