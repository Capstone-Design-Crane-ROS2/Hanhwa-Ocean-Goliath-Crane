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
    if k not in (50, 200): continue
    po, _ = custom_pts(bo, p_custom(bo)); pi, _ = custom_pts(bi, p_custom(bi))
    ch = np.nonzero(~((po["x"] == pi["x"]) & (po["y"] == pi["y"]) & (po["z"] == pi["z"])))[0]
    xo = np.stack([po["x"], po["y"], po["z"]], 1)[ch].astype(float); xi = np.stack([pi["x"], pi["y"], pi["z"]], 1)[ch].astype(float)
    ro_, ri_ = np.linalg.norm(xo, axis=1), np.linalg.norm(xi, axis=1)
    cos = (xo*xi).sum(1)/np.maximum(ro_*ri_,1e-9)
    print("scan", k, "changed", len(ch), "dir cos min (both nonzero)", cos[(ro_>0)&(ri_>0)].min().round(6))
    print(" range orig->isaac: shorter", int((ri_<ro_).sum()), "longer", int((ri_>ro_).sum()), "orig0", int((ro_==0).sum()), "isaac0", int((ri_==0).sum()))
    for j in np.argsort(-xo[:,2])[:6]:
        print("  idx", ch[j], "line", po["line"][ch[j]], "orig", xo[j].round(2), "r", ro_[j].round(2), "-> isaac", xi[j].round(2), "r", ri_[j].round(2), "refl", po["refl"][ch[j]], pi["refl"][ch[j]])
