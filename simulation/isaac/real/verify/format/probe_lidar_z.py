"""LiDAR person timing restricted to above-ground changed points (world z 0.3..2.3 m), so ground-fill changes do not
dilute the voxel IoU of align_check.py. Same method otherwise (0.5 m world-xy voxels, offsets -D..D scans).

python probe_lidar_z.py <Sxx> [...] -> results/<bag>.lidarz.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, OUT, find_bag, ro, p_custom, custom_pts  # noqa: E402
from align_check import R_WL, T_WL  # noqa: E402

D, Z0, Z1 = 5, 0.3, 2.3


def main(scen):
    _, bag, od = find_bag(scen, SRC)
    _, _, idir = find_bag(scen, ISA)
    co, ci = ro(os.path.join(od, "bag_0.db3")), ro(os.path.join(idir, "bag_0.db3"))
    tid = co.execute("select id from topics where name='/livox/lidar'").fetchone()[0]
    q = "select data from messages where topic_id=? order by id"
    vo, vi = [], []
    for (bo,), (bi,) in zip(co.execute(q, (tid,)), ci.execute(q, (tid,))):
        po, _ = custom_pts(bo, p_custom(bo))
        pi, _ = custom_pts(bi, p_custom(bi))
        ch = ~((po["x"] == pi["x"]) & (po["y"] == pi["y"]) & (po["z"] == pi["z"]))
        for p, acc in ((po, vo), (pi, vi)):
            x = np.stack([p["x"], p["y"], p["z"]], 1)[ch]
            x = x[np.abs(x).sum(1) > 0].astype(float) @ R_WL.T + T_WL
            x = x[(x[:, 2] > Z0) & (x[:, 2] < Z1)]
            acc.append(set(map(tuple, np.floor(x[:, :2] / 0.5).astype(int))))
    n = len(vo)
    ks = [k for k in range(D, n - D) if vo[k] and vi[k]]
    out = dict(bag=bag, scans=n, scans_tested=len(ks))
    if len(ks) >= 10:
        M = np.array([[len(vi[k] & vo[k + d]) / max(len(vi[k] | vo[k + d]), 1) for d in range(-D, D + 1)] for k in ks])
        c = M.mean(0)
        j = int(c.argmax())
        v = float(j)
        if 0 < j < len(c) - 1 and (c[j - 1] - 2 * c[j] + c[j + 1]) != 0:
            v = j + 0.5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1])
        am = M.argmax(1) - D
        out.update(iou_curve=[round(float(x), 4) for x in c], argmax=j - D, vertex=round(v - D, 3),
                   frac_argmax_0=float((am == 0).mean()))
    else:
        out["note"] = "too few scans with above-ground changed points"
    with open(os.path.join(OUT, bag + ".lidarz.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
