"""S08 bottom-right edge person and S09 duplicate check across builds.

S08: boxes touching the bottom/right border in the bottom-right quadrant (x2 > 1000, y2 >= 700); per frame compare the
     largest such original vs Isaac box: height ratio, area ratio, IoU; frames where only one side has one.
S09 (330-345 s): overlapping Isaac box pairs (IoU > 0.3) at the right edge (x2 > 1150) that have no corresponding
     overlapping pair in the original = duplicate person; plus Isaac boxes there unmatched at IoU 0.3.
  python edgecheck.py  -> out/edgecheck.json + printout
"""
import sys, os, json
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa

BUILDS = [("v2", "v2"), ("v3", "v3"), ("v4", "v4"), ("v5", "v5"), ("v6", "v6"), ("v7", "v7"), ("v7b", "v7b"), ("v8", ".")]


def load(root, S):
    p = os.path.join(HERE, root, "dets", S + ".json")
    return json.load(open(p))["frames"] if os.path.exists(p) else None


res = {}
for tag, root in BUILDS:
    e = {}
    F = load(root, "S08")
    if F:
        hr, ar, ious, only_o, only_i, both = [], [], [], 0, 0, 0
        for f in F:
            sel = lambda L: [d for d in L if d[4] >= 0.4 and d[2] > 1000 and d[3] >= 700 and d[1] > 360]
            O, I = sel(f["o"]), sel(f["i"])
            if O and I:
                o = max(O, key=lambda d: (d[2] - d[0]) * (d[3] - d[1])); i = max(I, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
                both += 1; hr.append((i[3] - i[1]) / (o[3] - o[1])); ar.append((i[2] - i[0]) * (i[3] - i[1]) / ((o[2] - o[0]) * (o[3] - o[1]))); ious.append(vc.iou(o, i))
            elif O: only_o += 1
            elif I: only_i += 1
        e["S08_edge"] = {"frames_both": both, "frames_only_orig": only_o, "frames_only_isaac": only_i,
                         "height_ratio_median": round(float(np.median(hr)), 3) if hr else None,
                         "area_ratio_median": round(float(np.median(ar)), 3) if ar else None,
                         "iou_median": round(float(np.median(ious)), 3) if ious else None}
    F = load(root, "S09")
    if F:
        n, dup, unm, fr_dup = 0, 0, 0, 0
        for f in F:
            if not (330 <= f["t"] < 345): continue
            n += 1
            O = [d for d in f["o"] if d[4] >= 0.4]; I = [d for d in f["i"] if d[4] >= 0.4]
            ov = lambda L: [(a, b) for k, a in enumerate(L) for b in L[k + 1:] if vc.iou(a, b) > 0.3 and max(a[2], b[2]) > 1150]
            po, pi = ov(O), ov(I)
            d = max(0, len(pi) - len(po)); dup += d; fr_dup += d > 0
            mi = {tuple(q[:4]) for _, q, _ in vc.match(O, I, 0.3)}
            unm += sum(1 for x in I if x[2] > 1150 and tuple(x[:4]) not in mi)
        e["S09_330_345"] = {"frames": n, "frames_with_extra_overlapping_isaac_pair": fr_dup, "extra_pairs": dup,
                            "unmatched_isaac_right_edge_per_frame": round(unm / max(n, 1), 3)}
    res[tag] = e
    print(tag, json.dumps(e))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "out", "edgecheck.json"), "w"), indent=1)
