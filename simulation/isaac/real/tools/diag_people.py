"""diag_people.py Sxx [t0 t1] -> per-person diagnosis from the camera verifier's detections (verify/camera/dets).

Every original / Isaac YOLO box is assigned to the tracked person whose projected box (tracks_refined, presence
segments) overlaps it best. Prints unmatched boxes in the window and returns per-person stats:
  colour ratio orig/isaac (upper, lower; linear), lateral lag estimate (isaac - orig box centre vs image velocity).
"""
import json
import os
import sys

import numpy as np

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(D, "tracks"))
import common as cm  # noqa: E402


def load_tracks(scen):
    tr = json.load(open(os.path.join(D, "tracks_refined", scen + ".json"), encoding="utf-8"))
    out = {}
    for p in tr["people"]:
        S = np.array([s[:5] for s in p["samples"]], float)
        pose = [s[5] for s in p["samples"]]
        out[p["id"]] = dict(t=S[:, 0], x=S[:, 1], y=S[:, 2], H=float(p.get("height_m", 1.7)), segs=p["segments"], pose=pose)
    return out


def proj_box(x, y, H, t):
    yaw, dx, dy = cm.rig_pose(t)
    pts = []
    for ox, oy in ((0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25)):
        for z in (0.0, H):
            pts.append([x + ox, y + oy, z])
    P = np.array(pts)
    a = np.radians(yaw)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    P = (P - [dx, dy, 0]) @ R  # world -> static rig frame
    uv, z = cm.project_world(P)
    if (z < 0.3).any():
        return None
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(u, 1e-6)


def people_boxes(T, t):
    out = {}
    for pid, P in T.items():
        if not any(g0 - 25e6 <= t <= g1 + 25e6 for g0, g1 in P["segs"]):
            continue
        x, y = np.interp(t, P["t"], P["x"]), np.interp(t, P["t"], P["y"])
        b = proj_box(x, y, P["H"], t)
        if b is not None and b[2] > 0 and b[0] < 1280 and b[3] > 0 and b[1] < 720:
            out[pid] = np.clip(b, [0, 0, 0, 0], [1280, 720, 1280, 720])
    return out


def assign(boxes, pb):
    res = []
    for b in boxes:
        best, bi = None, 0.15
        for pid, q in pb.items():
            v = iou(b[:4], q)
            if v > bi:
                best, bi = pid, v
        res.append(best)
    return res


def main(scen, t0=None, t1=None, verbose=True):
    T = load_tracks(scen)
    dets = json.load(open(os.path.join(D, "verify", "camera", "dets", scen + ".json")))["frames"]
    col = {}
    lag = {}
    prev = {}
    unm = []
    for f in dets:
        t = f["stamp"]
        pb = people_boxes(T, t)
        ao, ai = assign(f["o"], pb), assign(f["i"], pb)
        bo = {pid: b for pid, b in zip(ao, f["o"]) if pid}
        bi = {pid: b for pid, b in zip(ai, f["i"]) if pid}
        for pid in set(bo) & set(bi):
            o, i = np.array(bo[pid]), np.array(bi[pid])
            if o[8] > 300 and i[8] > 300 and o[12] > 300 and i[12] > 300 and 0 < o[0] and o[2] < 1280:
                col.setdefault(pid, []).append(np.r_[o[5:8] / np.maximum(i[5:8], 1e-4), o[9:12] / np.maximum(i[9:12], 1e-4)])
            co, ci = (o[0] + o[2]) / 2, (i[0] + i[2]) / 2
            if pid in prev and 0 < t - prev[pid][0] < 0.25e9:
                v = (co - prev[pid][1]) / ((t - prev[pid][0]) / 1e9)  # px/s
                if abs(v) > 40:
                    lag.setdefault(pid, []).append(((ci - co) / v, abs(v)))
            prev[pid] = (t, co)
        if t0 is not None and not (t0 <= f["t"] <= t1):
            continue
        for b, pid in zip(f["i"], ai):
            if not any(iou(b[:4], o[:4]) > 0.3 for o in f["o"]):
                unm.append(("isaac", round(f["t"], 2), pid, [round(v) for v in b[:4]]))
        for b, pid in zip(f["o"], ao):
            if not any(iou(b[:4], i[:4]) > 0.3 for i in f["i"]):
                unm.append(("orig", round(f["t"], 2), pid, [round(v) for v in b[:4]]))
    if verbose and t0 is not None:
        for u in unm:
            print(*u)
    stats = {}
    for pid in sorted(set(col) | set(lag)):
        c = np.median(col[pid], 0) if pid in col else None
        lg = np.array(lag.get(pid, []))
        stats[pid] = dict(n_col=len(col.get(pid, [])), ratio_upper=None if c is None else c[:3].round(3).tolist(),
                          ratio_lower=None if c is None else c[3:].round(3).tolist(),
                          lag_s=None if len(lg) < 5 else float(np.median(lg[:, 0])), n_lag=len(lg))
    return stats, unm


if __name__ == "__main__":
    a = sys.argv[1:]
    st, _ = main(a[0], *(float(x) for x in a[1:3])) if len(a) >= 3 else main(a[0])
    for k, v in st.items():
        print(k, v)
