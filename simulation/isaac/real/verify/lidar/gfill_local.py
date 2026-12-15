"""Ground fill vs LOCAL real ground: for every ground-fill point (changed, z<=0.15, farther than the orig return) compare its
reflectivity and z with the unchanged orig ground returns in the same 1 m xy cell (same scan +-5 scans pooled).
python gfill_local.py S08 S09 ... [--every 5] -> gfill_local.json"""
import json, sys
import numpy as np
from vcommon import *

args = [a for a in sys.argv[1:] if not a.startswith("--")]
every = 5
FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]
res = {}
for sc in args or [f"S0{i}" for i in range(1, 10)]:
    s_, ORIG, ISA = scen_paths(sc)
    dr, dz, fr, lr, n_cells = [], [], [], [], 0
    for k, ((_, bo), (_, bi)) in enumerate(zip(iter_custom(ORIG), iter_custom(ISA))):
        if k % every: continue
        do, di = bio.decode_custom(bo), bio.decode_custom(bi)
        po, pi = do["points"], di["points"]; t = scan_time(do)
        xo = np.stack([po["x"], po["y"], po["z"]], 1).astype(float); xi = np.stack([pi["x"], pi["y"], pi["z"]], 1).astype(float)
        ro, ri = np.linalg.norm(xo, axis=1), np.linalg.norm(xi, axis=1)
        wo, wi = to_world(xo, t), to_world(xi, t)
        chg = np.zeros(len(po), bool)
        for f in FIELDS: chg |= po[f] != pi[f]
        gf = chg & (ri > 0) & (ro > 0) & (wi[:, 2] <= 0.15) & (ri > ro + 0.05)
        og = (ro > 0) & ~chg & (np.abs(wo[:, 2]) < 0.15)
        if not gf.any(): continue
        cell = lambda w: (np.floor(w[:, 0]).astype(np.int64) << 20) + np.floor(w[:, 1]).astype(np.int64)
        co, cf = cell(wo[og]), cell(wi[gf])
        refl_o, z_o = po["reflectivity"][og].astype(float), wo[og, 2]
        order = np.argsort(co); cs = co[order]
        for c in np.unique(cf):
            a, b = np.searchsorted(cs, c), np.searchsorted(cs, c, side="right")
            if b - a < 5: continue
            m = cf == c; loc = order[a:b]
            n_cells += 1
            fr += pi["reflectivity"][gf][m].astype(float).tolist(); lr += [float(np.median(refl_o[loc]))] * int(m.sum())
            dz.append(float(np.median(wi[gf][m, 2]) - np.median(z_o[loc])))
    fr, lr = np.array(fr), np.array(lr)
    res[sc] = dict(fill_pts_with_local_ground=len(fr), cells=n_cells,
                   refl_fill_med=float(np.median(fr)) if len(fr) else None, refl_local_ground_med=float(np.median(lr)) if len(lr) else None,
                   refl_fill_minus_local_med=float(np.median(fr - lr)) if len(fr) else None,
                   z_fill_minus_local_med_p10_p90=[round(float(np.percentile(dz, p)), 3) for p in (50, 10, 90)] if dz else None)
    print(sc, json.dumps(res[sc]), flush=True)
json.dump(res, open(os.path.join(HERE, "gfill_local.json"), "w"), indent=1)
