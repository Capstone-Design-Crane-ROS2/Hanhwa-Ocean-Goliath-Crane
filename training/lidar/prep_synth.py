"""Isaac LiDAR frames -> preprocessed frames, same team pipeline as the originals. Each frame has its own sensor pose
(the varied set moves and tilts the LiDAR), so the ground tracker starts fresh per frame. Labels: every placed object
of the classes in common.CLASSES (also those the camera does not see; v2 data labels the former distractors, see
capstone_yolo/gen_synth2.py and fix_v2_labels.py; anything else is background); the parked shipyard
objects are ignored as in the originals. Already processed frames are skipped, so it can run while chunks arrive.

  python prep_synth.py synth/train synth_v/train synth_v/vtest
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import lcommon as L

import os
SRC = L.ROOT / "data"
if os.environ.get("SRC_DIR"):  # v2: images, LiDAR and meta live together in capstone_yolo/dataset
    SRC = __import__("pathlib").Path(os.environ["SRC_DIR"])
DST = L.ROOT / "data" / "prep"
IGNORE = None  # v2: exact world boxes of the parked yard props (capstone_yolo/dataset/yard_props.json, + 0.5 m)
if os.environ.get("SRC_DIR"):
    _p = json.load(open(SRC / "yard_props.json"))["props"]
    IGNORE = []
    for q in _p:
        mn, mx = np.array(q["min"]) - [0.5, 0.5, 0.0], np.array(q["max"]) + [0.5, 0.5, 0.5]
        mn[2] = 0.0
        IGNORE.append(np.array([[mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]], [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
                                [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]], [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]]]))


def one(args):
    sub, name = args
    out = DST / sub / f"{name}.npz"
    if out.exists():
        return 0
    meta = json.load(open(SRC / sub / "meta" / f"{name}.json", encoding="utf-8"))
    if "all_objects" not in meta:
        return -1
    P = np.load(SRC / sub / "lidar" / f"{name}.npz")["p"].astype(np.float64) / 100.0
    r = meta["rig"]
    gt = [(L.CID[o["cls"]], np.asarray(o["corners"], np.float64)) for o in meta["all_objects"] if o["cls"] in L.CID]
    rec = L.frame_record(P, r["lidar_q"], r["lidar_t"], L.GroundRemover(), gt, IGNORE if IGNORE is not None else L.background_ignore_boxes())
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **rec, scenario=sub, weather=meta["weather"], l_tilt=max(abs(r.get("l_pitch", 0.0)), abs(r.get("l_roll", 0.0))))
    return 1


if __name__ == "__main__":
    jobs = [(sub, f.stem) for sub in sys.argv[1:] for f in sorted((SRC / sub / "meta").glob("*.json"))]
    done = skipped = bad = 0
    with Pool(6) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            done += r == 1
            skipped += r == 0
            bad += r == -1
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} new {done} skipped {skipped} old-meta {bad}", flush=True)
    print("SYNTH_PREP_DONE", dict(jobs=len(jobs), new=done, skipped=skipped, old_meta=bad), flush=True)
