"""Label fixes for synth2 / synth2_v after the independent data check (2026-11-25). Labels are rebuilt from each image's
meta (the generator's own record), after first checking the rebuild reproduces the current label file exactly.

  1. v_semi renders as a flatbed truck (cab + empty deck) -> truck_empty, not large_vehicle.
  2. v_stacker (walk-behind pallet stacker) -> unlabelled again: three identical stackers stand unlabelled in the yard
     of every Isaac and original image, so labelling only the placed one contradicts them. Not one of the 23 classes.
  3. fixed-camera set (synth2/train) had no depth check: an object hidden behind the hull still got a label. The same
     rule as the varied set (gen_synth.visible: > 70 % of the box nearer than the object by 1 m) is applied with the
     empty-scene depth of the fixed camera (gen_synth2.py --depth-plate).
  4. parked yard objects (common.BACKGROUND) were labelled even when a nearer placed object covers them: dropped when
     a nearer placed object's box covers > 55 % of theirs (the generator's own occlusion rule for placed objects).
The meta is updated to match (objects / all_objects class and 'labelled'), so the LiDAR prep uses the same classes:
v_semi -> truck_empty, v_stacker -> 'stacker_unlabelled' (not a class: background for the LiDAR models too).

  venv\\Scripts\\python.exe fix_v2_labels.py --plate dataset\\depth_plate_fixed.npy synth2/train synth2_v/train synth2_v/vtest
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

import numpy as np

from common import BACKGROUND, CID, Cam, ROOT, background_boxes, yolo_line

D = ROOT / "dataset"
REMAP = {"v_semi": "truck_empty", "v_stacker": None}
PLATE = None
CHECK_ONLY = False


def key_of(path):
    return next((k for k in REMAP if f"_{k}_" in path + "_"), None)


def visible(b, corners, depth, cam):
    _, _, z = cam.project(np.asarray(corners))
    x0, y0, x1, y1 = (int(v) for v in b)
    roi = depth[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    return roi.size == 0 or float(np.mean(roi < z.min() - 1.0)) <= 0.7


def cover(a, b):
    """share of box a covered by box b"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def one(args):
    sub, name, vary = args
    mp, lp = D / sub / "meta" / f"{name}.json", D / sub / "labels" / f"{name}.txt"
    meta = json.load(open(mp, encoding="utf-8"))
    if meta.get("fixed_v2"):
        return dict(skipped=1)
    r = meta["rig"]
    cam = Cam(r["cam_q"], r["cam_t"], r["K"])
    objs = meta["objects"]
    bg = bg_list(cam)
    assert [(c, tuple(b)) for c, b, _ in bg] == [(c, tuple(b)) for c, b in background_boxes(cam, margin=1.0) if c in CID]
    # 0. the rebuild must reproduce the current file (same order as the generator)
    old_lines = [yolo_line(CID[o["cls"]], o["box"]) for o in objs]
    rebuilt = ([yolo_line(CID[c], b) for c, b, _ in bg] + old_lines) if not vary else (old_lines + [yolo_line(CID[c], b) for c, b, _ in bg])
    cur = open(lp).read().split("\n") if lp.stat().st_size else []
    if rebuilt != cur:
        return dict(mismatch=1, name=f"{sub}/{name}")
    if CHECK_ONLY:
        return dict(files=1)
    st = dict(files=1, semi=0, stacker=0, hidden=0, bg_dropped=0)
    new_objs = []
    for o in objs:
        k = key_of(o["path"])
        if k == "v_semi":
            o["cls"] = "truck_empty"
            st["semi"] += 1
        elif k == "v_stacker":
            st["stacker"] += 1
            continue
        if not vary and not visible(o["box"], o["corners"], PLATE, cam):
            st["hidden"] += 1
            continue
        new_objs.append(o)
    kept_bg = []
    for c, b, d_bg in bg:
        if any(cover(b, o["box"]) > 0.55 and math.hypot(o["x"], o["y"]) < d_bg for o in objs):  # any rendered placed object
            st["bg_dropped"] += 1
            continue
        kept_bg.append((c, b))
    lines = [yolo_line(CID[c], b) for c, b in kept_bg] + [yolo_line(CID[o["cls"]], o["box"]) for o in new_objs]
    shown = {o["path"] for o in new_objs}
    for o in meta.get("all_objects", []):
        k = key_of(o["path"])
        if k == "v_semi":
            o["cls"] = "truck_empty"
        elif k == "v_stacker":
            o["cls"] = "stacker_unlabelled"
        o["labelled"] = o["path"] in shown
    meta["objects"] = new_objs
    meta["fixed_v2"] = dict(semi_to_truck_empty=True, stacker_unlabelled=True, hull_depth_check=not vary, bg_occlusion=True)
    tmp = str(lp) + ".tmp"
    open(tmp, "w").write("\n".join(lines))
    os.replace(tmp, lp)
    tmp = str(mp) + ".tmp"
    json.dump(meta, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, mp)
    return st


def bg_list(cam, ox=398.88435030873717, oy=0.052):
    """common.background_boxes(cam, margin=1.0) with each object's distance from the mast kept."""
    out = []
    for x, y, c, hl, hw, h in BACKGROUND:
        P = np.array([[x + a + ox, y + b + oy, z] for a in (-hl, hl) for b in (-hw, hw) for z in (0.0, h)])
        u, v, z = cam.project(P)
        if (z > 0.3).all() and u.max() > 0 and u.min() < 1920 and v.max() > 0 and v.min() < 1080 and c in CID:
            out.append((c, (max(u.min(), 0), max(v.min(), 0), min(u.max(), 1920), min(v.max(), 1080)), math.hypot(x, y)))
    return out


def init(plate, check):
    global PLATE, CHECK_ONLY
    PLATE = np.load(plate) if plate and os.path.exists(plate) else None
    CHECK_ONLY = check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("subs", nargs="+")
    a = ap.parse_args()
    jobs = []
    for sub in a.subs:
        vary = sub.startswith("synth2_v")
        jobs += [(sub, f.stem, vary) for f in sorted((D / sub / "meta").glob("*.json"))]
    tot = {}
    bad = []
    with Pool(8, initializer=init, initargs=(a.plate, a.check_only)) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=16):
            if r.get("mismatch"):
                bad.append(r["name"])
                continue
            for k, v in r.items():
                tot[k] = tot.get(k, 0) + v
    print("FIX_V2", json.dumps(tot), "mismatch", len(bad), bad[:5], flush=True)
    if not a.check_only:
        json.dump(dict(totals=tot, mismatch=bad), open(D / "fix_v2_report.json", "w"), indent=1)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
