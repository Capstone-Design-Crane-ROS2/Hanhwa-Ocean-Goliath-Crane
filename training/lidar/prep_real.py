"""Original bags -> preprocessed LiDAR frames. Same frames and same split as the YOLO real set (build_real.py):
4 frames per static bag, every 6th frame of S7, holdout/tune/train by bag (S7 by position). The ground tracker sees
every MEASURING frame in order, as on the robot; only the chosen frames are stored. Bags are only read."""
import json
from multiprocessing import Pool

import numpy as np

import lcommon as L
from common import split_v2, HOLDOUT, S7, S7_HOLDOUT_FROM, S7_TUNE_FROM, TUNE, Bag, bag_dirs, rb, sl

import os
V2 = os.environ.get("V2") == "1"  # 2026-11-25: S7 whole-bag holdout, same as capstone_yolo/build_real.py
OUT = L.ROOT / "data" / "prep" / ("real_v2" if V2 else "real")
STATIC_FRAMES, S7_EVERY = 4, 6


def one(item):
    bag, d = item
    b = Bag(d)
    info = b.scene_info()
    boxes = {g["object_id"]: g["box_corners_world"] for g in info["ground_truth"]}
    tf = {t["child"]: t for t in rb.read_tf(bytes(b.c.execute("select data from messages where topic_id=? limit 1", (b.topics["/tf_static"],)).fetchone()[0]))}
    rot, trans = tuple(tf["OS1_A"]["q_xyzw"]), tuple(tf["OS1_A"]["t"])
    gts = [g for g in b.gt() if g["measurement_state"] == "MEASURING"]
    keep = gts[::S7_EVERY] if bag == S7 else [gts[i] for i in np.linspace(0, len(gts) - 1, STATIC_FRAMES).astype(int)]
    chosen = {g["camera_stamp_ns"]: k for k, g in enumerate(keep)}
    n_cut, n_tune = (0, 0) if V2 else (int(len(keep) * S7_HOLDOUT_FROM), int(len(keep) * S7_TUNE_FROM))
    scans = dict(b.clouds())
    remover = L.GroundRemover()
    done = 0
    for g in gts:
        parts = [scans.get(s) for s in g.get("lidar_stamps_ns") or []]
        if not parts or any(p is None for p in parts):
            continue
        P = np.concatenate(parts).astype(np.float64)
        P = P[np.isfinite(P).all(1)]
        k = chosen.get(g["camera_stamp_ns"])
        if k is None:  # keep the tracker in step, store nothing
            L.team_preprocess(P, remover, rot, trans)
            continue
        split = split_v2(bag) if V2 else "holdout" if bag in HOLDOUT or (bag == S7 and k >= n_cut) else "tune" if bag in TUNE or (bag == S7 and k >= n_tune) else "train"
        gt, ignore = [], L.background_ignore_boxes()
        for o in g["objects"]:
            c = np.asarray(o.get("box_corners_world") or boxes[o["object_id"]], np.float64)
            (gt.append((L.CID[o["object_class"]], c)) if o["object_class"] in L.CID else ignore.append(c))
        rec = L.frame_record(P, rot, trans, remover, gt, ignore)
        (OUT / split).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / split / f"{bag}_{g['camera_stamp_ns']}.npz", **rec, scenario=bag)
        done += 1
    return bag, done, len(keep)


if __name__ == "__main__":
    with Pool(6) as pool:
        for bag, done, want in pool.imap_unordered(one, sorted(bag_dirs().items())):
            print(bag, done, "/", want, flush=True)
    counts = {s: len(list((OUT / s).glob("*.npz"))) for s in ("train", "tune", "holdout")}
    print("REAL_DONE", json.dumps(counts))
