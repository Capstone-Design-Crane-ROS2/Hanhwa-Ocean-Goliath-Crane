#!/usr/bin/env python3
"""Offline: cache the team LiDAR preprocessing per bag (system Python).

Uses tools/eval_objects_gt.load_preprocessed unchanged (scan merge by the
frame's lidar_stamps_ns, which equals the merge node's choice in every frame
checked by tools/check_projection.py -> ROI -> voxel 0.2 m -> TF RANSAC with
plane tracking over the MEASURING frames), then applies the object node's
height band (-1 .. 10 m above ground, lidar_object_node defaults). The kept
points (OS1_A, float32) of every MEASURING frame are saved, so clustering and
fusion can be re-run without reading the bags again.

Output: <out>/<scenario>/<bag>.npz with
    camera_stamps (F,) int64, lidar_stamps (F, 3) int64,
    offsets (F + 1,) int64, points (N, 3) float32,
    gt_json (F,) str        frame GT message (scoring only),
    scene_json str          gt.json,
    calib_json str          K, image size, world<-camera_A, world<-OS1_A.

Usage:
    python3 tools/build_lidar_cache.py [scenario_or_bag ...] [--out DIR]
"""

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lidar"))
sys.path.insert(0, str(ROOT / "tools"))

from eval_objects_gt import load_preprocessed  # noqa: E402
from lidar_object_node import (  # noqa: E402
    DEFAULT_CROP_MAX_HEIGHT,
    DEFAULT_CROP_MIN_HEIGHT,
)
from object_estimator import height_band_mask  # noqa: E402

DATA = Path("/srv/capstone_data/캡스톤디자인2_ROSbag_20261009")


def bag_dirs(paths):
    out = []
    for path in map(Path, paths):
        if (path / "bag").is_dir():
            out.append(path)
        else:
            out += sorted(p.parent.parent
                          for p in path.glob("**/bag/metadata.yaml"))
    return out


def calibration(bag_dir):
    db = sqlite3.connect(
        f"file:{bag_dir}/bag/bag_0.db3?mode=ro&immutable=1", uri=True)
    topics = {name: i for i, name in db.execute("select id, name from topics")}
    info = deserialize_message(db.execute(
        "select data from messages where topic_id=? order by timestamp limit 1",
        (topics["/camera_info"],)).fetchone()[0], CameraInfo)
    poses = {}
    for (data,) in db.execute(
            "select data from messages where topic_id=?",
            (topics["/tf_static"],)):
        for item in deserialize_message(data, TFMessage).transforms:
            r, t = item.transform.rotation, item.transform.translation
            poses[item.child_frame_id] = {
                "parent": item.header.frame_id,
                "rotation_xyzw": [r.x, r.y, r.z, r.w],
                "translation": [t.x, t.y, t.z]}
    return {"K": list(info.k), "width": info.width, "height": info.height,
            "camera_A": poses["camera_A"], "OS1_A": poses["OS1_A"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[str(DATA)])
    ap.add_argument("--out", default=str(Path.home() / "fusion_work"
                                         / "lidar_cache"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    bags = bag_dirs(args.paths)
    out_root = Path(args.out)
    print(f"{len(bags)} bags -> {out_root}", flush=True)
    start = time.perf_counter()
    for i, bag_dir in enumerate(bags, 1):
        target = out_root / bag_dir.parent.name / f"{bag_dir.name}.npz"
        if target.exists() and not args.overwrite:
            print(f"[{i}/{len(bags)}] skip {bag_dir.name}", flush=True)
            continue
        t0 = time.perf_counter()
        pose, scene, frames = load_preprocessed(str(bag_dir))
        kept = []
        for frame in frames:
            pts = frame["points"]
            band = height_band_mask(pts, pose, DEFAULT_CROP_MIN_HEIGHT,
                                    DEFAULT_CROP_MAX_HEIGHT)
            kept.append(np.asarray(pts[band], dtype=np.float32))
        offsets = np.concatenate([[0], np.cumsum([len(k) for k in kept])])
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.stem + ".tmp.npz")
        np.savez(
            tmp,
            camera_stamps=np.array([f["gt"]["camera_stamp_ns"]
                                    for f in frames], dtype=np.int64),
            lidar_stamps=np.array([f["gt"]["lidar_stamps_ns"]
                                   for f in frames], dtype=np.int64),
            offsets=offsets.astype(np.int64),
            points=np.concatenate(kept) if kept
            else np.empty((0, 3), np.float32),
            gt_json=np.array([json.dumps(f["gt"]) for f in frames]),
            scene_json=np.array(json.dumps(scene)),
            calib_json=np.array(json.dumps(calibration(bag_dir))),
            crop=np.array([DEFAULT_CROP_MIN_HEIGHT, DEFAULT_CROP_MAX_HEIGHT]),
        )
        tmp.replace(target)
        print(f"[{i}/{len(bags)}] {bag_dir.name}: {len(frames)} frames, "
              f"{offsets[-1]} pts, {time.perf_counter() - t0:.1f} s "
              f"(total {time.perf_counter() - start:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
