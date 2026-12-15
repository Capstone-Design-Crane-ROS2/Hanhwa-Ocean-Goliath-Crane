"""bev_pair.py Sxx sec out.png [xmin xmax ymin ymax] -> BEV of body returns (0.2<z<2.2) orig vs Isaac bag, with tracks"""
import sys, os, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import refine_tracks as rt, bagio_real as bio
scen, sec, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
ext = list(map(float, sys.argv[4:8])) if len(sys.argv) >= 8 else [0, 20, -8, 8]
tr = json.load(open(os.path.join(rt.OUT, f"{scen}.json"), encoding="utf8")); bag = tr["bag"]
t_want = tr["t_start_ns"] + sec * 1e9
def scan(d):
    best = None
    for mid, topic, typ, ts, b in bio.iter_messages(d, ["/livox/lidar"]):
        if best is None or abs(ts - t_want) < best[0]:
            best = (abs(ts - t_want), b)
    c = bio.decode_custom(best[1]); dirs, rng, off = bio.scan_rays(c["points"], fill_missing=True)
    t = c["timebase"] + int(np.median(off)); yaw, dx, dy = rt.rig_pose(t)
    R = rt.Rz(yaw) @ rt.R_wl0; o = rt.Rz(yaw) @ rt.t_wl0 + [dx, dy, 0]
    ok = np.isfinite(dirs).all(1) & (rng > 0); pw = o + (dirs[ok] @ R.T) * rng[ok, None]
    return pw[(pw[:, 2] > 0.2) & (pw[:, 2] < 2.2)], t
isb = glob.glob(os.path.join(rt.D, "..", "out", "real_bags", f"{scen}_*", bag, "bag"))[0]
(A, t), (B, _) = scan(bio.bag_dirs()[bag]), scan(isb)
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
for a, P, nm in ((ax[0], A, "orig"), (ax[1], B, "isaac")):
    a.scatter(P[:, 0], P[:, 1], s=2, c=P[:, 2], cmap="viridis")
    for tk in tr["people"]:
        S = np.array([s[:3] for s in tk["samples"]])
        k = np.argmin(abs(S[:, 0] - t))
        if abs(S[k, 0] - t) < 1e8:
            a.plot(S[k, 1], S[k, 2], "r+"); a.text(S[k, 1], S[k, 2] + 0.15, tk["id"], fontsize=7, color="r")
    a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_aspect("equal"); a.set_title(nm); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out, dpi=80)
