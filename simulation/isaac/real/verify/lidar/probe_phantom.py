"""Isolated phantoms: what did the ORIGINAL sensor see on the same rays? python probe_phantom.py S09
For every isolated phantom (Isaac-generated, no orig dynamic cluster within 1.5 m): orig returns on its changed rays ->
fraction at similar range (|dr|<0.4 m) and above ground (a real object there, e.g. a person classed static), farther (see-through), nearer."""
import json, sys
import numpy as np
from vcommon import *
import analyze as A
sc = sys.argv[1]
R = json.load(open(os.path.join(HERE, "res", f"{sc}.json"))); S = {s["k"]: s for s in R["scans"]}
want = {}
for k, s in S.items():
    mi = {b for a, b, d in s["ma"]}
    v = [c for b, c in enumerate(s["ia"]) if b not in mi and c.get("near_o", 99) >= 1.5]
    if v: want[k] = v
s_, ORIG, ISA = scen_paths(sc); st = Static()
FIELDS = ["offset_time", "x", "y", "z", "reflectivity", "tag", "line"]
out = {}
for k, ((_, bo), (_, bi)) in enumerate(zip(iter_custom(ORIG), iter_custom(ISA))):
    if k not in want: continue
    do, di = bio.decode_custom(bo), bio.decode_custom(bi); po, pi = do["points"], di["points"]; t = scan_time(do)
    xo = np.stack([po["x"], po["y"], po["z"]], 1).astype(float); xi = np.stack([pi["x"], pi["y"], pi["z"]], 1).astype(float)
    ro, ri = np.linalg.norm(xo, axis=1), np.linalg.norm(xi, axis=1); wo, wi = to_world(xo, t), to_world(xi, t)
    chg = np.zeros(len(po), bool)
    for f in FIELDS: chg |= po[f] != pi[f]
    for c in want[k]:
        m = chg & (ri > 0) & (wi[:, 2] > 0.2) & (np.hypot(wi[:, 0] - c["cx"], wi[:, 1] - c["cy"]) < 0.6)
        if not m.any(): continue
        same = m & (ro > 0) & (np.abs(ro - ri) < 0.4) & (wo[:, 2] > 0.2)
        far = m & ((ro == 0) | (ro > ri + 0.4)); near = m & (ro > 0) & (ro < ri - 0.4)
        stat = float(st.frac(wo[same]).mean()) if same.any() else None
        d, pid, sr = A.near_track(sc, S[k]["t"], c["cx"], c["cy"])
        key = (str(pid)[0] if d < 1 else "none")
        e = out.setdefault(key, dict(n=0, same=0, far=0, near=0, real_object_like=0, static_frac=[]))
        e["n"] += 1; tot = m.sum()
        e["same"] += same.sum() / tot; e["far"] += far.sum() / tot; e["near"] += near.sum() / tot
        if same.sum() / tot >= 0.5: e["real_object_like"] += 1
        if stat is not None: e["static_frac"].append(stat)
for k, e in out.items():
    n = e["n"]; print(sc, k, dict(n=n, same_range_frac=round(e["same"] / n, 2), see_through_frac=round(e["far"] / n, 2), nearer_frac=round(e["near"] / n, 2),
                                  phantoms_with_real_object_on_same_rays=e["real_object_like"],
                                  static_map_frac_of_those_real_points=round(float(np.mean(e["static_frac"])), 2) if e["static_frac"] else None))
