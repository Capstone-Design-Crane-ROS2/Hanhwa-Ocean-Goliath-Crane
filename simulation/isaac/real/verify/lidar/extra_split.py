"""Per-version extra splits (cheap, from res/*.json only). python extra_split.py v2=v2 v4=v4 v5=. --out extra_v5.json
- matched-pair points ratio / width / zmax diff split by nearest builder track kind (P vs L) and range bin
- S05 merged tall non-person clusters (any-shape replaced orig vs Isaac-generated)
- unmatched Isaac-generated person clusters (spurious) by nearest track, top 6, per scenario
"""
import json, os, sys
from collections import Counter, defaultdict
import numpy as np
import analyze as A

H = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]; outname = "extra_split.json"
if "--out" in argv:
    i = argv.index("--out"); outname = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
VERS = [a.split("=", 1) for a in argv]


def rb(r):
    return "0-10" if r < 10 else "10-15" if r < 15 else "15-20" if r < 20 else "20+"


res = {}
for lab, d in VERS:
    E = res[lab] = {"size": {}, "merged": {}, "spurious_top": {}}
    pooled = defaultdict(list)
    for sc in [f"S0{i}" for i in range(1, 10)]:
        A.TRK_CACHE.clear()
        R = json.load(open(os.path.join(H, d, "res", f"{sc}.json"))); S = R["scans"]
        acc = defaultdict(list); spur = Counter()
        for s in S:
            mi = {b for a, b, dd in s["m"]}
            for a, b, dd in s["m"]:
                o, i = s["o"][a], s["i"][b]
                if i["trivial"]: continue
                dist, pid, sr = A.near_track(sc, s["t"], o["cx"], o["cy"])
                kind = pid[0] if dist < 1 else "none"
                v = (i["n"] / o["n"], i["w"] - o["w"], i["zmax"] - o["zmax"])
                acc[(kind, rb(o["r"]))].append(v); pooled[(kind, rb(o["r"]))].append(v)
            for b, c in enumerate(s["i"]):
                if c["trivial"] or c["chg"] < 0.5 or b in mi: continue
                dist, pid, sr = A.near_track(sc, s["t"], c["cx"], c["cy"])
                spur[pid if dist < 1 else "none"] += 1
        E["size"][sc] = {f"{k[0]}|{k[1]}": dict(n=len(v), ratio=round(float(np.median([x[0] for x in v])), 3),
                                                width=round(float(np.median([x[1] for x in v])), 3), zmax=round(float(np.median([x[2] for x in v])), 3))
                         for k, v in sorted(acc.items())}
        E["merged"][sc] = dict(real=sum(1 for s in S for c in s["oa"] if not c["pl"] and 0.6 <= c["zmax"] <= 2.3),
                               isaac=sum(1 for s in S for c in s["ia"] if not c["pl"] and 0.6 <= c["zmax"] <= 2.3))
        E["spurious_top"][sc] = spur.most_common(6)
    E["size_pooled"] = {f"{k[0]}|{k[1]}": dict(n=len(v), ratio=round(float(np.median([x[0] for x in v])), 3),
                                               width=round(float(np.median([x[1] for x in v])), 3), zmax=round(float(np.median([x[2] for x in v])), 3))
                        for k, v in sorted(pooled.items())}
    print(lab, json.dumps(E["size_pooled"]), json.dumps(E["merged"]["S05"]), flush=True)
json.dump(res, open(os.path.join(H, outname), "w"), indent=1)
