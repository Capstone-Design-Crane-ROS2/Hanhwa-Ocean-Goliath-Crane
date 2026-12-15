import sys, numpy as np
from vcommon import *
sc, kk = sys.argv[1], int(sys.argv[2]); cx, cy, rad = map(float, sys.argv[3:6])
st = Static(); s_, O, I = scen_paths(sc)
for k, ((_, bo), (_, bi)) in enumerate(zip(iter_custom(O), iter_custom(I))):
    if k != kk: continue
    for nm, b in (("orig", bo), ("isaac", bi)):
        d = bio.decode_custom(b); p = d["points"]; t = scan_time(d)
        x = np.stack([p["x"], p["y"], p["z"]], 1).astype(float); r = np.linalg.norm(x, axis=1) > 0
        w = to_world(x[r], t)
        near = np.hypot(w[:, 0] - cx, w[:, 1] - cy) < rad
        print(nm, "pts near", near.sum(), "z quantiles", np.percentile(w[near, 2], [0, 10, 50, 90, 100]).round(2) if near.any() else None,
              "refl med", np.median(p["reflectivity"][r][near]) if near.any() else None)
        for c in pipeline(w, sensor_xy_world(t), st):
            if np.hypot(c["cx"] - cx, c["cy"] - cy) < rad:
                print("  ", {a: (round(v, 2) if isinstance(v, float) else v) for a, v in c.items() if a != "idx"})
    break
