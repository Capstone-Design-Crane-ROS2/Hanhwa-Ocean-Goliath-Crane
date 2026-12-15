#!/usr/bin/env python3
"""Baseline: the teammate's temporary YOLO+LiDAR rule, re-scored (system Python).

Rule re-implemented from ~/capstone_rt/rt_yolo_lidar.py (that file is not
imported or modified; ultralytics is not needed because detections come from
the same cache as the fusion evaluation):
    raw merged scan -> ROI x,y,z in [-55, 55] x [-35, 35] x [-5, 15] (OS1_A)
    -> voxel 0.2 m (centroid) -> world -> drop |world z| < 0.08 (ground)
    -> per detection (conf >= 0.25): points projecting inside the box with
    depth > 0.1 -> sort by horizontal distance from the sensor, split where
    consecutive distances differ by > 0.5 m -> first group with
    >= max(3, 10 % of the points) (else the largest) -> median eval x, y.
Differences from the teammate's run, stated in the report:
    - scans: the merge node's choice (camera stamp + k*P, = GT lidar_stamps_ns)
      instead of "the last 3 clouds received";
    - detections: varied model cache (theirs: the 20261104 model);
    - scoring: this project's rule (box-centre reference, Hungarian on
      distance, gate 0.5 * diag + 1 m; detections without LiDAR points are
      matched by 2D IoU >= 0.3 like camera_only).
Uses the eval frame inside the rule (as the original does); it is a baseline,
not a candidate pipeline.

Usage: python3 tools/eval_teammate_rule.py [--split holdout --split S7]
           [--system-params config/system/<dataset>.yaml]
    (without --system-params: the 1st dataset zone of config/fusion)
"""

import argparse
import csv
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2

ROOT = Path(__file__).resolve().parents[1]
for sub in ("lidar", "fusion", "tools"):
    sys.path.insert(0, str(ROOT / sub))

from crane_site import Site  # noqa: E402
from detections import load_cache  # noqa: E402
from eval_fusion_gt import (  # noqa: E402
    DET_CACHE, HOME, LIDAR_CACHE, SPLIT_NOTE, gt_records, match_frame, pct,
    split_of, to_eval)
from lidar_merge_360 import extract_xyz  # noqa: E402
from object_estimator import ReferencePose  # noqa: E402
from projection import Camera  # noqa: E402

ROI_LO, ROI_HI = np.array([-55.0, -35.0, -5.0]), np.array([55.0, 35.0, 15.0])
GROUND_Z, GAP, VOX = 0.08, 0.5, 0.2
DATA = Path("/srv/capstone_data/캡스톤디자인2_ROSbag_20261009")


def voxel(p, size=VOX):
    if len(p) == 0:
        return p
    idx = np.floor(p / size).astype(np.int64)
    idx -= idx.min(axis=0)
    ext = idx.max(axis=0) + 1
    key = (idx[:, 0] * ext[1] + idx[:, 1]) * ext[2] + idx[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv, p[:, i], len(cnt))
                            for i in range(3)]) / cnt[:, None]


def teammate_estimates(raw, lidar_pose, camera, ev, dets, sensor_world):
    p = raw[np.isfinite(raw).all(1) & (np.abs(raw).sum(1) > 0.01)]
    p = voxel(p[((p >= ROI_LO) & (p <= ROI_HI)).all(1)].astype(np.float64))
    w = lidar_pose.to_reference(p) if len(p) else np.empty((0, 3))
    w = w[np.abs(w[:, 2]) >= GROUND_Z]
    e = to_eval(w[:, :2], ev) if len(w) else np.empty((0, 2))
    s = to_eval(sensor_world[:2], ev)
    uv, depth, _ = camera.project_points(w) if len(w) else (
        np.empty((0, 2)), np.empty(0), None)
    out = []
    for d in dets:
        x0, y0, x1, y1 = d.box_xyxy
        with np.errstate(invalid="ignore"):
            mask = (depth > 0.1) & (uv[:, 0] >= x0) & (uv[:, 0] <= x1) \
                & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
        est = None
        if mask.sum() >= 2:
            sel = e[mask]
            r = np.linalg.norm(sel - s, axis=1)
            o = np.argsort(r)
            groups = np.split(o, np.where(np.diff(r[o]) > GAP)[0] + 1)
            need = max(3, 0.1 * len(o))
            g = sel[next((k for k in groups if len(k) >= need),
                         max(groups, key=len))]
            est = [float(np.median(g[:, 0])), float(np.median(g[:, 1]))]
        out.append({"xy": est, "box": d.box_xyxy, "cls": d.class_name})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", action="append")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--gate-extra", type=float, default=1.0)
    ap.add_argument("--out", default=str(HOME / "results" / "eval"
                                         / "teammate_rule_varied"))
    ap.add_argument("--system-params",
                    help="config/system/<dataset>.yaml of the bags: zone as "
                         "the fusion node with system_params_file; default: "
                         "config/fusion/zone.yaml (1st dataset only)")
    args = ap.parse_args()
    site = (Site.from_system_params(args.system_params)
            if args.system_params else Site.legacy())
    print(site.describe(), flush=True)
    rows = []
    for npz in sorted(LIDAR_CACHE.glob("*/*.npz")):
        bag = npz.stem
        split = split_of(bag)
        if args.split and split not in args.split:
            continue
        data = np.load(npz)
        calib = json.loads(str(data["calib_json"]))
        scene = json.loads(str(data["scene_json"]))
        ev = scene["eval_frame"]
        camera = Camera.from_tf(calib["K"], calib["width"], calib["height"],
                                calib["camera_A"]["rotation_xyzw"],
                                calib["camera_A"]["translation"])
        pose = ReferencePose(calib["OS1_A"]["rotation_xyzw"],
                             calib["OS1_A"]["translation"])
        zone = site.at_pose(pose).zone
        sensor = np.array(calib["OS1_A"]["translation"])
        _, det_frames = load_cache(DET_CACHE / npz.parent.name / f"{bag}.json",
                                   args.conf)
        db = sqlite3.connect(f"file:{DATA / npz.parent.name / bag}/bag/"
                             "bag_0.db3?mode=ro&immutable=1", uri=True)
        tid = dict(db.execute("select name, id from topics"))
        scans = {}
        for (blob,) in db.execute("select data from messages where topic_id=?",
                                  (tid["/point_cloud_A"],)):
            msg = deserialize_message(blob, PointCloud2)
            scans[msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec] = msg
        for k, cam_stamp in enumerate(data["camera_stamps"]):
            gt = json.loads(str(data["gt_json"][k]))
            parts = [scans.get(int(s)) for s in data["lidar_stamps"][k]]
            if any(p is None for p in parts):
                continue
            raw = np.concatenate([extract_xyz(p) for p in parts])
            dets = det_frames.get(int(cam_stamp), {}).get("detections", [])
            preds = teammate_estimates(raw, pose, camera, ev, dets, sensor)
            pts = data["points"][data["offsets"][k]:data["offsets"][k + 1]]
            gts = gt_records(gt, scene, camera, pose, ev,
                             pose.to_reference(pts), sensor[:2], zone)
            pairs = match_frame(preds, gts, args.gate_extra)
            hit = {j: i for i, j in pairs}
            for j, g in enumerate(gts):
                i = hit.get(j)
                rec = {"bag": bag, "split": split, "class": g["class"],
                       "in_zone": g["in_zone"], "status": g["status"],
                       "matched": i is not None}
                if i is not None and preds[i]["xy"] is not None:
                    rec["err_xy"] = float(np.linalg.norm(
                        np.subtract(preds[i]["xy"], g["gt_xy"])))
                    rec["err_x"] = float(preds[i]["xy"][0] - g["gt_xy"][0])
                    rec["class_ok"] = preds[i]["cls"] == g["class"]
                rows.append(rec)
        print(f"{split:10s} {bag}: done", flush=True)

    summary = {"split_note": SPLIT_NOTE, "rule": "teammate rt_yolo_lidar.py, "
               "re-implemented; varied model cache; this project's scoring"}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["split"], "all")].append(r)
        if r["in_zone"]:
            groups[(r["split"], "zone")].append(r)
    for (split, scope), v in sorted(groups.items()):
        m = [r for r in v if r["matched"]]
        e = [r["err_xy"] for r in m if "err_xy" in r]
        summary[f"{split}/{scope}"] = {
            "gt": len(v), "detected": round(len(m) / len(v), 4),
            "with_position": len(e),
            "err_xy_p50_p90": [pct(e, 50), pct(e, 90)],
            "abs_err_x_p50": pct([abs(r["err_x"]) for r in m if "err_x" in r], 50)}
    by_class = defaultdict(list)
    for r in rows:
        if r["split"] == "holdout" and "err_xy" in r:
            by_class[r["class"]].append(r["err_xy"])
    summary["holdout_by_class_err_xy_p50_p90"] = {
        c: [pct(v, 50), pct(v, 90)] for c, v in sorted(by_class.items())}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1,
                                                 ensure_ascii=False))
    with open(out / "gt_records.csv", "w", newline="", encoding="utf8") as h:
        w = csv.DictWriter(h, sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
