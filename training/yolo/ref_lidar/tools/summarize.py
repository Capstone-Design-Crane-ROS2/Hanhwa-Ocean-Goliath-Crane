import csv
import sys
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))


def num(r, k):
    try:
        return float(r[k])
    except (ValueError, TypeError):
        return np.nan


for r in rows:
    r["scen"] = next(s for s in ("cap02", "s10", "cap01a", "cap01b", "cap07") if r["bag"].startswith(s))
    for k in ("x", "y"):
        r[f"err_{k}"] = num(r, f"est_{k}") - num(r, f"gc_{k}")
    r["err_all"] = num(r, "est_x_all") - num(r, "gc_x")
    r["err_near"] = num(r, "near_x") - num(r, "gc_x")
    r["vis"] = 1.0 if r["visible"] == "True" else 0.0


def med(g, k):
    v = np.array([r[k] if k in ("err_x", "err_y", "err_all", "err_near", "vis") else num(r, k) for r in g])
    return np.nan if np.isnan(v).all() else float(np.nanmedian(v))


COLS = ["vis", "box_px_h", "n3d_raw", "n3d_roi", "n3d_final", "n3d_noroi", "n2d", "n_cluster", "err_x", "err_y", "err_all", "err_near", "cluster_on_obj"]


def table(sel, keyf, title):
    print("===", title)
    print("key".ljust(34), " ".join(c[:9].rjust(9) for c in COLS))
    g = defaultdict(list)
    for r in sel:
        g[keyf(r)].append(r)
    for k in sorted(g):
        print(str(k).ljust(34), " ".join(f"{med(g[k], c):9.2f}" for c in COLS), f"n={len(g[k])}")


s2 = [r for r in rows if r["scen"] == "cap02"]
s2key = lambda r: (float(r["gt_x"]), float(r["gt_y"]))
table([r for r in s2 if r["cloud"] == "final"], s2key, "S2 ROI+voxel+ground (final)")
table([r for r in s2 if r["cloud"] == "noroi" and float(r["gt_x"]) >= 25], s2key, "S2 no-ROI, x>=25")
for s in ("s10", "cap01a", "cap01b", "cap07"):
    for cl in ("final", "noroi"):
        table([r for r in rows if r["scen"] == s and r["cloud"] == cl],
              lambda r: (r["label"], float(r["gt_x"]) if s != "cap07" else 0), f"{s} {cl}")

print("=== overall absolute x-error, people and vehicles, where visible with points")
for cl in ("final", "noroi"):
    for s in ("cap02", "s10", "cap01a", "cap01b", "cap07"):
        v = np.array([abs(r["err_x"]) for r in rows if r["scen"] == s and r["cloud"] == cl and r["vis"] and not np.isnan(r["err_x"])])
        tot = sum(1 for r in rows if r["scen"] == s and r["cloud"] == cl)
        vis = sum(1 for r in rows if r["scen"] == s and r["cloud"] == cl and r["vis"])
        print(cl, s, f"objects={tot} visible={vis} with_est={len(v)} |err_x| p50={np.median(v) if len(v) else np.nan:.2f} p90={np.percentile(v, 90) if len(v) else np.nan:.2f} max={v.max() if len(v) else np.nan:.2f}")
print("=== invisible objects")
print(sorted({(r["scen"], r["object"], r["label"], r["gt_x"], r["gt_y"]) for r in rows if not r["vis"]})[:30])
print("=== S7 truck per frame (final)")
for r in rows:
    if r["scen"] == "cap07" and r["cloud"] == "final" and r["object"].startswith("T"):
        print(r["frame"], "gc", r["gc_x"], r["gc_y"], "vis", r["visible"], "n3d", r["n3d_final"], "n2d", r["n2d"], "est", r["est_x"], r["est_y"], "near", r["near_x"], "on", r["cluster_on_obj"])
