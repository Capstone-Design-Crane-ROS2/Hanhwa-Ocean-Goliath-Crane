"""Rig yaw / shift over time: register each scan's above-ground structure (BEV occupancy) to the S08
(empty field, final pose) accumulation. Ground normal is constant in the lidar frame, so only yaw about the
ground normal and a horizontal shift can change."""
import glob, json, os, sys, numpy as np
exec(open(os.path.join(os.path.dirname(__file__), "pose_check.py"), encoding="utf-8").read().split("rng = ")[0])
rig = json.load(open(os.path.join(os.path.dirname(__file__), "..", "rig_real.json")))
Rwl = np.array(rig["R_wl"]); twl = np.array(rig["t_wl"])
def world(k):
    P = read_pcd(fs[k]); X = np.stack([P["x"], P["y"], P["z"]], 1).astype(float); X = X[np.linalg.norm(X, axis=1) > 0.5]
    return X @ Rwl.T + twl
def struct(W):
    m = (W[:, 2] > 0.4) & (W[:, 2] < 6) & (np.hypot(W[:, 0], W[:, 1]) > 6) & (np.hypot(W[:, 0], W[:, 1]) < 60)
    return W[m, :2]
CELL = 0.25; N = 480
def grid(P):
    G = np.zeros((N, N), np.float32); ij = np.floor(P / CELL).astype(int) + N // 2
    ok = (ij >= 0).all(1) & (ij < N).all(1); np.add.at(G, (ij[ok, 0], ij[ok, 1]), 1); return G
s08 = [k for k in range(len(fs)) if 250 < (ts[k] - t0) / 1e9 < 330][::4]
ref = np.concatenate([struct(world(k)) for k in s08])
from scipy.ndimage import gaussian_filter
R = gaussian_filter(np.minimum(grid(ref), 5.0), 1.0)
def score(P):
    ij = np.floor(P / CELL).astype(int) + N // 2; ok = (ij >= 0).all(1) & (ij < N).all(1)
    return R[ij[ok, 0], ij[ok, 1]].sum() / max(len(P), 1)
out = []
times = [float(x) for x in sys.argv[1:]] or list(np.round(np.arange(0, 50.01, 0.3), 2))
for t in times:
    ks = [k for k in range(len(fs)) if abs((ts[k] - t0) / 1e9 - t) < 0.16]
    P = np.concatenate([struct(world(k)) for k in ks])
    best = (-1, 0, 0, 0)
    for yaw in np.arange(-90, 90.1, 1.0):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); Q = P @ np.array([[c, s], [-s, c]])
        sc = score(Q)
        if sc > best[0]: best = (sc, yaw, 0, 0)
    y0 = best[1]
    for yaw in np.arange(y0 - 1, y0 + 1.01, 0.1):
        for dx in np.arange(-3.0, 3.01, 0.25):
            for dy in np.arange(-3.0, 3.01, 0.25):
                c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); Q = P @ np.array([[c, s], [-s, c]]) + [dx, dy]
                sc = score(Q)
                if sc > best[0]: best = (sc, yaw, dx, dy)
    y1, x1, z1 = best[1], best[2], best[3]
    for yaw in np.arange(y1 - 0.3, y1 + 0.31, 0.05):
        for dx in np.arange(x1 - 0.2, x1 + 0.21, 0.05):
            for dy in np.arange(z1 - 0.2, z1 + 0.21, 0.05):
                c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); Q = P @ np.array([[c, s], [-s, c]]) + [dx, dy]
                sc = score(Q)
                if sc > best[0]: best = (sc, yaw, dx, dy)
    print(f"t={t:6.1f}  yaw {best[1]:6.1f} deg  shift ({best[2]:+.2f},{best[3]:+.2f}) m  score {best[0]:.2f}  pts {len(P)}", flush=True)
    out.append(dict(t=float(t), t_ns=int(t0+t*1e9), yaw=float(best[1]), dx=float(best[2]), dy=float(best[3]), score=float(best[0])))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "yaw_track.json"), "w"), indent=1)
