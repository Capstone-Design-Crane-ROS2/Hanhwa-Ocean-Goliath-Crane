import glob, os, sys, json, numpy as np
# paths: folders of this repository unless set in the environment (see README)
_BAGS_REAL = os.environ.get("CAPSTONE_BAGS_REAL", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261119", "캡스톤디자인2_ROSbag_실측_20261119"))
SRC = _BAGS_REAL
def read_pcd(p):
    b = open(p, "rb").read(); i = b.index(b"DATA binary\n") + len(b"DATA binary\n")
    hdr = b[:i].decode(); fields = hdr.split("FIELDS")[1].split("\n")[0].split(); size = list(map(int, hdr.split("SIZE")[1].split("\n")[0].split()))
    typ = hdr.split("TYPE")[1].split("\n")[0].split(); n = int(hdr.split("POINTS")[1].split("\n")[0])
    dt = np.dtype([(f, {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 4): "<u4", ("U", 2): "<u2"}[(t, s)]) for f, s, t in zip(fields, size, typ)])
    return np.frombuffer(b[i:i + n * dt.itemsize], dt)
fs = sorted(glob.glob(os.path.join(SRC, "S0*", "*", "lidar", "*.pcd")))
ts = np.array([int(os.path.basename(f)[:-4]) for f in fs]); t0 = ts[0]
cal = json.load(open(glob.glob(os.path.join(SRC, "S01*", "*", "calibration", "calibration.json"))[0], encoding="utf-8"))
n0 = np.array(cal["ground_plane_in_lidar_frame"]["normal"]); d0 = cal["ground_plane_in_lidar_frame"]["d"]
rng = np.random.default_rng(0)
for t in [float(x) for x in sys.argv[1:]]:
    k = np.argmin(abs((ts - t0) / 1e9 - t)); P = read_pcd(fs[k]); X = np.stack([P["x"], P["y"], P["z"]], 1).astype(float)
    X = X[np.linalg.norm(X, axis=1) > 0.5]
    # ground candidates: within 0.5 m of the reference plane OR anything, ransac
    best = None
    for _ in range(300):
        s = X[rng.choice(len(X), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); 
        if np.linalg.norm(n) < 1e-6: continue
        n /= np.linalg.norm(n); n = n if n[2] > 0 else -n; d = -n @ s[0]
        inl = abs(X @ n + d) < 0.05
        if best is None or inl.sum() > best[0]: best = (inl.sum(), n, d)
    inl = abs(X @ best[1] + best[2]) < 0.05; G = X[inl]
    c = G.mean(0); u, s_, vt = np.linalg.svd(G - c); n = vt[2]; n = n if n[2] > 0 else -n; d = -n @ c
    ang = np.degrees(np.arccos(np.clip(n @ n0, -1, 1)))
    # heading of the camera forward (-Y lidar) projected: azimuth of the tilt direction
    tilt_az = np.degrees(np.arctan2(n[1], n[0]))
    print(f"t={t:6.1f}s  normal {n.round(4)} d {d:.3f}  angle to S08-calib normal {ang:.2f} deg  tilt azimuth {tilt_az:.1f}  inliers {inl.mean():.2f}")
