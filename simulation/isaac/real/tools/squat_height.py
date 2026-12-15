"""Per-person top height in squat samples (and standing, as a control), original vs Isaac bag LiDAR.
Same measure (refine_tracks.lidar_height: max z of body returns within 0.35 m) on both."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import refine_tracks as rt
import bagio_real as bio

scen = sys.argv[1] if len(sys.argv) > 1 else "S03"
tr = json.load(open(os.path.join(rt.OUT, f"{scen}.json"), encoding="utf8"))
bag = tr["bag"]
orig = rt.load_scans(bio.bag_dirs()[bag])
isb = glob.glob(os.path.join(rt.D, "..", "out", "real_bags", f"{scen}_*", bag, "bag"))[0]
isa = rt.load_scans(isb)
ot = np.array([s["t"] for s in orig]); it = np.array([s["t"] for s in isa])
res = {}
for tk in tr["people"]:
    S = tk["samples"]
    out = {"squat": [], "stand": []}
    for s in S:
        t, x, y, pose = s[0], s[1], s[2], s[5]
        if np.hypot(x, y) > 14:
            continue
        k = int(np.argmin(abs(ot - t)))
        j = int(np.argmin(abs(it - t)))
        if abs(ot[k] - t) > 60e6 or abs(it[j] - t) > 60e6:
            continue
        ho, hi = rt.lidar_height(orig[k], x, y), rt.lidar_height(isa[j], x, y)
        if ho is None or hi is None:
            continue
        out["squat" if pose == "squat" else "stand"].append((ho, hi))
    r = {}
    for kk, v in out.items():
        if len(v) >= 10:
            a = np.array(v)
            r[kk] = dict(n=len(v), orig=round(float(np.median(a[:, 0])), 3), isaac=round(float(np.median(a[:, 1])), 3),
                         ratio=round(float(np.median(a[:, 0]) / np.median(a[:, 1])), 3))
    if r:
        res[tk["id"]] = dict(height_m=tk.get("height_m"), **r)
        print(tk["id"], res[tk["id"]])
json.dump(res, open(os.path.join(rt.D, "tools", f"squat_height_{scen}.json"), "w"), indent=1)
