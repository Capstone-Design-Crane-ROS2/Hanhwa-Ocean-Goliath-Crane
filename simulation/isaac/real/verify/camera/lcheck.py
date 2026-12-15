"""LiDAR-only tracks (ids L..) vs camera: are they in view, and is there an Isaac / original person box at their projection?

  python lcheck.py [dets_dir]   -> prints per scenario / L id: sampled frames in view, frames with an Isaac box at the
                                    projection (unmatched to any original box = extra person), frames with an original box there.
"""
import sys, os, json, math
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa
import analyze as an  # noqa
tc = vc.tc
DD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "dets")
out = {}
for S in an.SCN:
    T = json.load(open(os.path.join(vc.REAL, "tracks_refined", S + ".json"), encoding="utf-8"))
    L = [(p["id"], np.array([[r[0], r[1], r[2]] for r in p["samples"]], float), p.get("height_m", 1.6)) for p in T["people"] if p["id"].startswith("L")]
    if not L: continue
    F = json.load(open(os.path.join(DD, S + ".json")))["frames"]
    res = {}
    for pid, s, hgt in L:
        e = {"in_view": 0, "isaac_box": 0, "isaac_box_unmatched": 0, "orig_box": 0, "times_isaac_unmatched": []}
        for f in F:
            st = f["stamp"]; j = np.searchsorted(s[:, 0], st)
            best = None
            for jj in (j - 1, j):
                if 0 <= jj < len(s) and abs(s[jj, 0] - st) < 6e7: best = jj
            if best is None: continue
            xy = tc.world_to_rig_xy(s[best, 1:3], st)
            uf, zf = tc.project_world(np.array([xy[0], xy[1], 0.0])); uh, zh = tc.project_world(np.array([xy[0], xy[1], hgt]))
            if zf[0] < 0.3: continue
            fu, fv = uf[0]; hu, hv = uh[0]
            if max(fu, hu) < 0 or min(fu, hu) > 1280 or max(fv, hv) < 0 or min(fv, hv) > 720: continue
            e["in_view"] += 1
            O = [d for d in f["o"] if d[4] >= 0.4]; I = [d for d in f["i"] if d[4] >= 0.4]
            mi = {tuple(q[:4]) for _, q, _ in vc.match(O, I, 0.3)}
            hpx = max(abs(fv - hv), 30)
            near = lambda d: math.hypot((d[0] + d[2]) / 2 - fu, min(d[3], 720) - min(fv, 720)) < 0.6 * hpx
            ni = [d for d in I if near(d)]
            if ni:
                e["isaac_box"] += 1
                if any(tuple(d[:4]) not in mi for d in ni):
                    e["isaac_box_unmatched"] += 1; e["times_isaac_unmatched"].append(round(f["t"], 1))
            if any(near(d) for d in O): e["orig_box"] += 1
        e["times_isaac_unmatched"] = e["times_isaac_unmatched"][:30]
        res[pid] = e
    out[S] = res
    print(S, json.dumps(res))
json.dump(out, open(os.path.join(HERE, "out", "lcheck.json"), "w"), indent=1)
