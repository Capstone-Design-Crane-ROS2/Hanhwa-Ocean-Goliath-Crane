"""Probe vanished replaced-orig clusters in v3: what did Isaac put on those rays? python probe_v3.py S08 [max_scans]"""
import json, sys
import numpy as np
from vcommon import *
import analyze as A

sc = sys.argv[1]; nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 60
R = json.load(open(os.path.join(HERE, "res", f"{sc}.json")))
S = {s["k"]: s for s in R["scans"]}
van = {}
for k, s in S.items():
    mo = {a for a, b, d in s["ma"]}
    v = [c for a, c in enumerate(s["oa"]) if a not in mo]
    if v: van[k] = v
ks = sorted(van)
want = set(ks[:: max(1, len(ks) // nmax)])
s_, ORIG, ISA = scen_paths(sc)
FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]
st = Static()
agg = dict(n=0, orig_pts=0, isa_zero=0, isa_ground=0, isa_above_same=0, isa_above_moved=0, isa_farther=0, isa_nearer=0, by_track={})
ex = []
for k, ((_, bo), (_, bi)) in enumerate(zip(iter_custom(ORIG), iter_custom(ISA))):
    if k not in want: continue
    do, di = bio.decode_custom(bo), bio.decode_custom(bi)
    po, pi = do["points"], di["points"]; t = scan_time(do)
    xo = np.stack([po["x"], po["y"], po["z"]], 1).astype(float); xi = np.stack([pi["x"], pi["y"], pi["z"]], 1).astype(float)
    ro, ri = np.linalg.norm(xo, axis=1), np.linalg.norm(xi, axis=1)
    wo, wi = to_world(xo, t), to_world(xi, t)
    sxy = sensor_xy_world(t)
    chg = np.zeros(len(po), bool)
    for f in FIELDS: chg |= po[f] != pi[f]
    for c in van[k]:
        # orig points of this cluster: above-ground orig returns within 0.5 m of the centroid
        m = (ro > 0) & (wo[:, 2] > 0.2) & (wo[:, 2] < 2.2) & (np.hypot(wo[:, 0] - c["cx"], wo[:, 1] - c["cy"]) < 0.6)
        idx = np.nonzero(m & chg)[0]
        if len(idx) == 0: continue
        agg["n"] += 1; agg["orig_pts"] += len(idx)
        iz = ri[idx] == 0
        g = ~iz & (wi[idx, 2] <= 0.2)
        ab = ~iz & (wi[idx, 2] > 0.2)
        agg["isa_zero"] += int(iz.sum()); agg["isa_ground"] += int(g.sum()); agg["isa_above_same"] += int((ab & (np.abs(ri[idx] - ro[idx]) < 0.3)).sum())
        agg["isa_above_moved"] += int((ab & (np.abs(ri[idx] - ro[idx]) >= 0.3)).sum())
        agg["isa_farther"] += int((~iz & (ri[idx] > ro[idx] + 0.3)).sum()); agg["isa_nearer"] += int((~iz & (ri[idx] < ro[idx] - 0.3)).sum())
        # Isaac changed above-ground returns near the spot (any ray)
        near_i = (ri > 0) & chg & (wi[:, 2] > 0.2) & (np.hypot(wi[:, 0] - c["cx"], wi[:, 1] - c["cy"]) < 1.0)
        d, pid, sr = A.near_track(sc, S[k]["t"], c["cx"], c["cy"])
        key = (str(pid)[0] if d < 1.0 else "none")
        bt = agg["by_track"].setdefault(key, [0, 0, 0]); bt[0] += 1; bt[1] += len(idx); bt[2] += int(near_i.sum())
        if len(ex) < 25:
            ex.append(dict(t=S[k]["t"], cx=c["cx"], cy=c["cy"], r=c["r"], n=c["n"], zmax=c["zmax"], pl=c["pl"], track=[pid, sr, round(d, 2)],
                           orig_chg_pts=len(idx), isa_zero=int(iz.sum()), isa_ground=int(g.sum()), isa_above=int(ab.sum()),
                           isa_changed_above_within_1m=int(near_i.sum()),
                           isa_zmax_within_1m=round(float(wi[near_i, 2].max()), 2) if near_i.any() else None))
print(json.dumps(agg))
for e in ex: print(json.dumps(e))
