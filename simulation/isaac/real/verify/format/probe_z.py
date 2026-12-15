import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, find_bag, ro, p_custom, custom_pts
scen = sys.argv[1]
_, bag, od = find_bag(scen, SRC); _, _, idir = find_bag(scen, ISA)
co, ci = ro(os.path.join(od, "bag_0.db3")), ro(os.path.join(idir, "bag_0.db3"))
q = "select data from messages where topic_id=3 order by id"
k = 0
for (bo,), (bi,) in zip(co.execute(q), ci.execute(q)):
    k += 1
    if k not in (50, 200, 400): continue
    po, _ = custom_pts(bo, p_custom(bo)); pi, _ = custom_pts(bi, p_custom(bi))
    ch = ~((po["x"] == pi["x"]) & (po["y"] == pi["y"]) & (po["z"] == pi["z"]))
    for name, p in (("orig", po), ("isaac", pi)):
        x = np.stack([p["x"], p["y"], p["z"]], 1)[ch].astype(float)
        nz = np.abs(x).sum(1) > 0
        x = x[nz]
        r = np.linalg.norm(x[:, :2], axis=1)
        print(k, name, "n", len(x), "z pct", np.percentile(x[:, 2], [0, 5, 50, 95, 99, 100]).round(2), "r pct", np.percentile(r, [0, 5, 50, 95, 100]).round(1))
        hi = x[x[:, 2] > 2.5]
        if len(hi): print("   z>2.5:", len(hi), hi[:5].round(2), "refl", p["refl"][ch][nz][x[:, 2] > 2.5][:10], "tag", p["tag"][ch][nz][x[:, 2] > 2.5][:10])
    # orig full-scan z dist for reference
    xa = np.stack([po["x"], po["y"], po["z"]], 1).astype(float); xa = xa[np.abs(xa).sum(1) > 0]
    print(k, "orig all z pct", np.percentile(xa[:, 2], [1, 50, 99]).round(2))
