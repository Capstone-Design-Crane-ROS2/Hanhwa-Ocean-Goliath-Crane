"""Rig pose (yaw about the ground normal + horizontal shift) per time by trimmed ICP of above-ground LiDAR points
against the S08 (final pose) accumulation. Output tools/icp_pose.json."""
import glob, json, os, sys, numpy as np
from scipy.spatial import cKDTree
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_check.py"), encoding="utf-8").read().split("rng = ")[0])
rig = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rig_real.json")))
Rwl = np.array(rig["R_wl"]); twl = np.array(rig["t_wl"])
def world(k):
    P = read_pcd(fs[k]); X = np.stack([P["x"], P["y"], P["z"]], 1).astype(float); X = X[np.linalg.norm(X, axis=1) > 0.5]
    return X @ Rwl.T + twl
def sel(W, rmin=3.0):
    r = np.hypot(W[:, 0], W[:, 1]); return W[(W[:, 2] > 0.25) & (W[:, 2] < 8) & (r > rmin) & (r < 70)]
ref_k = [k for k in range(len(fs)) if 250 < (ts[k] - t0) / 1e9 < 330][::3]
REF = np.concatenate([sel(world(k)) for k in ref_k])
REF = np.unique(np.round(REF / 0.05) * 0.05, axis=0)
tree = cKDTree(REF)
print("ref points", len(REF), flush=True)
def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def icp(P, yaw, d, it=40, trim=0.6):
    for i in range(it):
        Q = P @ Rz(yaw).T + [d[0], d[1], 0]
        dist, j = tree.query(Q, distance_upper_bound=2.0 if i < 10 else 0.6)
        ok = np.isfinite(dist)
        if ok.sum() < 50: return 9, yaw, d, 0
        th = np.quantile(dist[ok], trim); m = ok & (dist <= th)
        A, B = Q[m, :2], REF[j[m], :2]
        ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb)
        da = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R2 = np.array([[np.cos(da), -np.sin(da)], [np.sin(da), np.cos(da)]])
        t2 = cb - R2 @ ca
        yaw += da; d = R2 @ np.asarray(d) + t2
    Q = P @ Rz(yaw).T + [d[0], d[1], 0]; dist, _ = tree.query(Q, distance_upper_bound=0.3)
    inl = np.isfinite(dist).mean()
    return float(np.median(dist[np.isfinite(dist)])) if inl > 0 else 9, yaw, d, inl
out = []
times = [float(x) for x in sys.argv[1:]] or list(np.round(np.arange(25, 52.01, 0.25), 2))
prev = None
for t in times:
    ks = [k for k in range(len(fs)) if abs((ts[k] - t0) / 1e9 - t) < 0.16]
    P = np.concatenate([sel(world(k)) for k in ks])
    base = [prev] if prev is not None else []
    base += [(np.radians(-1.7), (1.0, -2.86)), (0.0, (0.0, 0.0))]
    cands = []
    for y0, (x0, z0) in base:
        for dyaw in (-6, -3, 0, 3, 6):
            for ddx in (-0.5, 0, 0.5):
                for ddy in (-0.5, 0, 0.5):
                    cands.append((y0 + np.radians(dyaw), (x0 + ddx, z0 + ddy)))
    quick = [c for c in cands[:45]] if prev is not None else cands
    res = [icp(P, y, np.array(d, float), it=12) for y, d in quick[::3]]
    res.sort(key=lambda r: -r[3])
    if res[0][3] < 0.6:
        res = res + [icp(P, y, np.array(d, float), it=12) for y, d in cands]
        res.sort(key=lambda r: -r[3])
    best = icp(P, res[0][1], res[0][2], it=40)
    prev = (best[1], tuple(best[2]))
    print(f"t={t:6.2f} yaw {np.degrees(best[1]):7.2f} shift ({best[2][0]:+.2f},{best[2][1]:+.2f}) inlier {best[3]:.2f} med {best[0]:.3f} 2nd-best inl {res[1][3]:.2f}@{np.degrees(res[1][1]):.1f}", flush=True)
    out.append(dict(t=float(t), t_ns=int(t0 + t * 1e9), yaw=float(np.degrees(best[1])), dx=float(best[2][0]), dy=float(best[2][1]), inlier=float(best[3])))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "icp_pose_move2.json"), "w"), indent=1)
