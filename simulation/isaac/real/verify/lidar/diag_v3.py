"""v2 vs v3 diagnostics aimed at the v3 changes. python diag_v3.py -> diag_v3.json
- isolated phantoms by attributed source (P.. camera tracks vs L.. LiDAR-only tracks) and by range (<6 m / >=6 m)
- vanished replaced-orig clusters by range; recall of replaced orig by range bin
- untouched (real-kept) orig person tracks >= 20 scans: v2 list vs v3 list, with the nearest builder track
"""
import json, os, sys
import numpy as np
import analyze as A

H = os.path.dirname(os.path.abspath(__file__))
RB = [0, 6, 10, 15, 20, 35]


def load(d, sc):
    return json.load(open(os.path.join(H, d, "res", f"{sc}.json")))


def one(d, sc, tracks_dir):
    A.TRACKS_DIR = tracks_dir; A.TRK_CACHE.clear()
    R = load(d, sc); S = R["scans"]
    out = dict(iso_by_src_kind={}, iso_by_range={}, vanished_by_range={}, recall_by_range={}, iso_L_tracks={})
    for s in S:
        mi = {b for a, b, dd in s["ma"]}; mo = {a for a, b, dd in s["ma"]}
        for b, c in enumerate(s["ia"]):
            if b in mi or c.get("near_o", 99) < 1.5: continue
            dist, pid, sr = A.near_track(sc, s["t"], c["cx"], c["cy"])
            kind = "none" if dist >= 1.0 else ("L" if str(pid).startswith("L") else "P")
            out["iso_by_src_kind"][kind] = out["iso_by_src_kind"].get(kind, 0) + 1
            if kind == "L": out["iso_L_tracks"][pid] = out["iso_L_tracks"].get(pid, 0) + 1
            rb = f"{RB[np.searchsorted(RB, c['r'], side='right') - 1]}m+"
            out["iso_by_range"][rb] = out["iso_by_range"].get(rb, 0) + 1
        for a, c in enumerate(s["oa"]):
            if a in mo: continue
            rb = f"{RB[np.searchsorted(RB, c['r'], side='right') - 1]}m+"
            out["vanished_by_range"][rb] = out["vanished_by_range"].get(rb, 0) + 1
            dist, pid, sr = A.near_track(sc, s["t"], c["cx"], c["cy"])
            kind = "none" if dist >= 1.0 else ("L" if str(pid).startswith("L") else "P")
            out.setdefault("vanished_by_src_kind", {})[kind] = out.setdefault("vanished_by_src_kind", {}).get(kind, 0) + 1
        mm = {a for a, b, dd in s["m"]}
        for a, c in enumerate(s["o"]):
            if c["resid"] >= 0.5: continue
            rb = f"{RB[np.searchsorted(RB, c['r'], side='right') - 1]}m+"
            v = out["recall_by_range"].setdefault(rb, [0, 0]); v[0] += 1; v[1] += a in mm
            dist, pid, sr = A.near_track(sc, s["t"], c["cx"], c["cy"])
            kind = "none" if dist >= 1.0 else ("L" if str(pid).startswith("L") else "P")
            v = out.setdefault("recall_by_src_kind", {}).setdefault(kind, [0, 0]); v[0] += 1; v[1] += a in mm
    out["recall_by_range"] = {k: [v[0], round(v[1] / v[0], 4)] for k, v in sorted(out["recall_by_range"].items(), key=lambda kv: int(kv[0][:-2]))}
    out["recall_by_src_kind"] = {k: [v[0], round(v[1] / v[0], 4)] for k, v in out.get("recall_by_src_kind", {}).items()}
    trk = A.track(S, "o")
    out["untouched_tracks"] = A.untouched_tracks(S, sc, trk)[:8]
    return out


# python diag_v3.py [label=dir ...] [--out diag_v4.json]; default v2=v2 v3=. (the v3 run). All versions are attributed against
# the CURRENT tracks_refined (older track files were overwritten), so the P/L split is current-track based.
argv = sys.argv[1:]
outname = "diag_v3.json"
if "--out" in argv:
    i = argv.index("--out"); outname = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
VERS = [a.split("=", 1) for a in argv] or [["v2", "v2"], ["v3", "."]]
res = {}
for sc in [f"S0{i}" for i in range(1, 10)]:
    res[sc] = {lab: one(d, sc, "tracks_refined") for lab, d in VERS}
    print(sc, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "untouched_tracks"} for k, v in res[sc].items()}))
json.dump(res, open(os.path.join(H, outname), "w"), indent=1)
