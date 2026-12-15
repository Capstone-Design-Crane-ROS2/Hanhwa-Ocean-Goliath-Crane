"""Are LiDAR-empty objects explained by the beam's field of view, or is the scan stale?"""
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = sys.argv[1]
ELO, EHI = -21.52, 20.96
rows = []
for f in sorted(glob.glob(D + "/meta/*.json")):
    n = os.path.basename(f)[:-5]
    m = json.load(open(f, encoding="utf-8"))
    r = m["rig"]
    P = np.load(f"{D}/lidar/{n}.npz")["p"].astype(float) / 100
    Rq = Rot.from_quat(r["lidar_q"])
    t = np.array(r["lidar_t"])
    W = Rq.apply(P) + t
    for o in m["objects"]:
        c = np.array(o["corners"])
        k = int(((W >= c.min(0) - 0.3) & (W <= c.max(0) + 0.3)).all(1).sum())
        loc = Rq.inv().apply(c - t)
        el = np.degrees(np.arctan2(loc[:, 2], np.hypot(loc[:, 0], loc[:, 1])))
        in_fov = el.max() >= ELO and el.min() <= EHI
        d = float(np.hypot(*(c.mean(0)[:2] - t[:2])))
        rows.append((n, o["cls"], round(d, 1), k, bool(in_fov), round(float(el.min()), 1), round(float(el.max()), 1), r["l_pitch"] == 0))
a = [x for x in rows if x[2] < 40]
print("near objects", len(a))
print("in FOV with points", sum(x[4] and x[3] >= 3 for x in a), "in FOV without points", sum(x[4] and x[3] < 3 for x in a), "out of FOV with points", sum((not x[4]) and x[3] >= 3 for x in a), "out of FOV without", sum((not x[4]) and x[3] < 3 for x in a))
print("original mount: objects", sum(x[7] for x in a), "with points", sum(x[7] and x[3] >= 3 for x in a))
for x in [x for x in a if x[4] and x[3] < 3][:15]:
    print(x)
