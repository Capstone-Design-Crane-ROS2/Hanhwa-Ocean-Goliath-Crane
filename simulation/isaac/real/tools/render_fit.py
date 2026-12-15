"""render_fit.py S08 P09 -> real/render_fit.json: per-sample world corrections from the last render (v8.1, 2026-11-29).

BOX_FIT fits a body COLUMN to the original YOLO box. The rendered person is narrower than the column and his head
narrower still, so the fit put the S08 edge person too far left in v8 (area x1.6) and, once heads beyond the border
were allowed, too far right in v8.1 (area x0.65). Here the RENDERED box (labels_isaac.json of the current bag, made from
the current tracks_refined) is compared with the original box at each camera frame, and one Newton step moves the sample:
  wide original box (>= 120 px): inner (left) edge u0 and top v0 matched (2 equations, dX dY);
  narrow original box (a sleeve at the border): u0 only (least-norm step).
Jacobian of (u0, v0) from the projected body column (same geometry, the shift is what matters). Steps are clamped to
0.8 m, median-smoothed over 1 s; samples without a measurement hold the nearest one within 20 s, else 0.
refine_tracks applies render_fit.json after BOX_FIT (sample stamps are deterministic), so rerun refine + extra_tracks.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.dirname(HERE)
sys.path.insert(0, REAL)
import refine_tracks as rt  # noqa: E402

SC, PID = (sys.argv[1:3] + ["S08", "P09"][len(sys.argv[1:3]):])
H, HALF = 1.78, 0.28
OUT = os.path.join(REAL, "render_fit.json")


def uv0(x, y, t):
    B, ok, _ = rt._grid_boxes(np.array([x]), np.array([y]), H, t, HALF)
    return np.array([B[0, 0], B[0, 1]])


def main():
    tr = json.load(open(os.path.join(REAL, "tracks_refined", SC + ".json"), encoding="utf-8"))
    lab = json.load(open(glob.glob(os.path.join(REAL, "..", "out", "real_bags", SC + "_*", tr["bag"], "labels_isaac.json"))[0]))["frames"]
    fr = rt.cam_frames(tr["bag"])
    t_rec = min(x[0] for p in tr["people"] for x in p["samples"])  # as refine_tracks
    ta, tb = rt.BOX_FIT[SC][PID][:2]
    q = next(p for p in tr["people"] if p["id"] == PID)
    meas, n_w, n_n = [], 0, 0
    for x in q["samples"]:
        t = (x[0] - t_rec) / 1e9
        if not (ta <= t <= tb and x[6] in ("cam", "interp")):
            continue
        tf = int(fr[np.argmin(np.abs(fr - x[0]))])
        if abs(tf - x[0]) > 30e6:
            continue
        R = next((r[1:5] for r in lab.get(str(tf), []) if r[0] == PID), None)
        if R is None:
            continue
        O = [b for b in rt.boxes_at(tf) if b[2] > 1000 and b[3] >= 700 and rt._inter(b, R) > 0]
        if not O:
            continue
        o = max(O, key=lambda b: rt._inter(b, R))
        J = np.stack([(uv0(x[1] + 0.05, x[2], x[0]) - uv0(x[1] - 0.05, x[2], x[0])) / 0.1,
                      (uv0(x[1], x[2] + 0.05, x[0]) - uv0(x[1], x[2] - 0.05, x[0])) / 0.1], 1)  # d(u0,v0)/d(X,Y)
        if o[2] - o[0] >= 120 and R[1] > 2 and o[1] > 2:
            r = np.array([o[0] - R[0], o[1] - R[1]], float)
            try:
                d = np.linalg.solve(J, r)
            except np.linalg.LinAlgError:
                continue
            n_w += 1
        else:
            j0 = J[0]
            d = j0 * (o[0] - R[0]) / max(j0 @ j0, 1e-6)
            n_n += 1
        nd = np.linalg.norm(d)
        if nd > 0.8:
            d *= 0.8 / nd
        meas.append((x[0], d[0], d[1]))
    M = np.array(meas)
    sm = np.array([np.median(M[np.abs(M[:, 0] - t_) <= 0.5e9, 1:], 0) for t_ in M[:, 0]])
    out = []
    for x in q["samples"]:
        t = (x[0] - t_rec) / 1e9
        if not (ta <= t <= tb and x[6] in ("cam", "interp")):
            continue
        k = int(np.argmin(np.abs(M[:, 0] - x[0])))
        d = sm[k] if abs(M[k, 0] - x[0]) <= 20e9 else (0.0, 0.0)
        out.append([int(x[0]), round(float(d[0]), 4), round(float(d[1]), 4)])
    J_ = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J_.setdefault(SC, {})[PID] = out
    json.dump(J_, open(OUT, "w"), indent=0)
    D = np.array([o[1:] for o in out])
    print(f"{SC} {PID}: {len(meas)} frames measured ({n_w} wide, {n_n} narrow), {len(out)} samples; step median "
          f"{np.median(np.linalg.norm(D, axis=1)):.3f} m, dX med {np.median(D[:, 0]):.3f}, dY med {np.median(D[:, 1]):.3f}")


if __name__ == "__main__":
    main()
