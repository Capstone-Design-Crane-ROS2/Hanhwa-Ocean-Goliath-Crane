#!/usr/bin/env python3
"""Check fusion/projection.py on the dataset (system Python, bags read only).

1. Regression: the centre of the 15 m centre worker (S2 x015, P_row_01) must
   project to about (972, 294), the value validated in camera_work, and the
   new Camera must agree with camera_work's gt_projection.Camera.
2. LiDAR-camera alignment: for each GT object, the merged scan (scans chosen
   like lidar_merge_360: camera stamp + k*P, k = -1, 0, 1, within 2 ms) after
   ROI and voxel is moved to world with the OS1_A TF; points inside the GT 3D
   box are projected and counted inside the GT 2D box. Overlay images are
   written for a visual check.

GT is used here only to score and draw.

Usage:
    python3 tools/check_projection.py [bag_dir ...] [--out DIR] [--frames N]
"""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lidar"))
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "tools"))

from eval_objects_gt import gt_boxes, inside_box  # noqa: E402
from lidar_merge_360 import extract_xyz  # noqa: E402
from object_estimator import ReferencePose  # noqa: E402
from projection import EDGES, Camera, cloud_to_world  # noqa: E402
from roi_filter import filter_roi  # noqa: E402
from voxel_filter import voxel_downsample  # noqa: E402

DATA = Path("/srv/capstone_data/캡스톤디자인2_ROSbag_20261009")
DEFAULT_BAGS = [
    "S2_거리스윕_3명/cap02_row_sweep_3p_1_50_s14_x015.0m_run01",
    "S2_거리스윕_3명/cap02_row_sweep_3p_1_50_s02_x003.0m_run01",
    "S2_거리스윕_3명/cap02_row_sweep_3p_1_50_s21_x050.0m_run01",
    "S1a_클래스갤러리_차량/cap01a_gallery_vehicles_25m_s01_yaw000_run01",
    "S1b_클래스갤러리_소품/cap01b_gallery_props_18m_s01_yaw000_run01",
    "S4_차량방향_8방향/s10_yaw_sweep_vehicles_s01_yaw045_run01",
    "S7_트럭횡단/cap07_truck_crossing_25m_s00_static_run01",
]
REGRESSION = ("cap02_row_sweep_3p_1_50_s14_x015.0m_run01", "P_row_01",
              (972.0, 294.0))
PERIOD_NS = 33_333_333
TOLERANCE_NS = 2_000_000
CAMERA_WORK = Path.home() / "camera_work" / "scripts"


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class Bag:
    """Read-only access to one bag's sqlite file."""

    def __init__(self, bag_dir):
        self.dir = Path(bag_dir)
        self.db = sqlite3.connect(
            f"file:{self.dir}/bag/bag_0.db3?mode=ro&immutable=1", uri=True
        )
        self.topics = {name: i for i, name in self.db.execute(
            "select id, name from topics")}
        with open(self.dir / "gt.json", encoding="utf8") as handle:
            self.scene = json.load(handle)

    def rows(self, topic, columns="id, timestamp"):
        return self.db.execute(
            f"select {columns} from messages where topic_id=? "
            "order by timestamp", (self.topics[topic],)).fetchall()

    def data(self, row_id):
        return self.db.execute(
            "select data from messages where id=?", (row_id,)).fetchone()[0]

    def calibration(self):
        """(Camera, lidar ReferencePose) from /camera_info and /tf_static."""
        info = deserialize_message(
            self.rows("/camera_info", "data")[0][0], CameraInfo)
        poses = {}
        for (data,) in self.rows("/tf_static", "data"):
            for item in deserialize_message(data, TFMessage).transforms:
                r, t = item.transform.rotation, item.transform.translation
                poses[item.child_frame_id] = (
                    (r.x, r.y, r.z, r.w), (t.x, t.y, t.z))
        camera = Camera.from_tf(info.k, info.width, info.height,
                                *poses["camera_A"])
        return camera, ReferencePose(*poses["OS1_A"]), poses

    def measuring(self):
        """[(recorded timestamp, GT dict)] of MEASURING frames."""
        out = []
        for row_id, recorded, data in self.rows(
                "/eval/ground_truth", "id, timestamp, data"):
            gt = json.loads(deserialize_message(data, String).data)
            if gt.get("measurement_state") == "MEASURING":
                out.append((recorded, gt))
        return out

    def image_at(self, recorded, camera_stamp):
        """BGR image whose header stamp is camera_stamp (searched by time)."""
        rows = self.rows("/rgb")
        order = np.argsort([abs(ts - recorded) for _, ts in rows])
        for k in order[:6]:
            msg = deserialize_message(self.data(rows[k][0]), Image)
            if stamp_ns(msg.header) == camera_stamp:
                rgb = np.frombuffer(msg.data, np.uint8).reshape(
                    msg.height, msg.width, 3)
                return rgb[:, :, ::-1].copy()
        raise LookupError(f"/rgb {camera_stamp} not found")

    def merged_scan(self, recorded, camera_stamp, window_ns=1_500_000_000):
        """Merge-node rule: scans at camera + k*P (k=-1,0,1) within 2 ms.

        Returns (points (N, 3) in OS1_A, chosen scan stamps) or (None, ...).
        """
        scans = {}
        for row_id, ts in self.rows("/point_cloud_A"):
            if abs(ts - recorded) <= window_ns:
                msg = deserialize_message(self.data(row_id), PointCloud2)
                scans[stamp_ns(msg.header)] = msg
        chosen = []
        for k in (-1, 0, 1):
            target = camera_stamp + k * PERIOD_NS
            hit = [s for s in scans if abs(s - target) <= TOLERANCE_NS]
            chosen.append(hit[0] if hit else None)
        if None in chosen:
            return None, chosen
        return np.concatenate([extract_xyz(scans[s]) for s in chosen]), chosen


def regression_check(bag, camera):
    """Centre of the 15 m centre worker, and agreement with gt_projection."""
    result = {}
    name, object_id, expected = REGRESSION
    if bag.dir.name == name:
        item = next(o for o in bag.scene["ground_truth"]
                    if o["object_id"] == object_id)
        uv, _ = camera.project([item["box_center_world"]])
        result["worker_15m_center_px"] = np.round(uv[0], 1).tolist()
        result["worker_15m_expected_px"] = list(expected)
        result["worker_15m_diff_px"] = float(
            np.abs(uv[0] - np.array(expected)).max())

    if (CAMERA_WORK / "gt_projection.py").exists():
        sys.path.insert(0, str(CAMERA_WORK))
        import gt_projection  # camera_work original (validated)
        R = camera.pose._r
        t = camera.pose._t
        old = gt_projection.Camera(camera.K, R, t, camera.w, camera.h)
        corners = np.concatenate([
            np.asarray(o["box_corners_world"], float).reshape(-1, 8, 3)[0]
            for o in bag.scene["ground_truth"]])
        uv_new, ok_new = camera.project(corners)
        uv_old, ok_old = old.project(corners)
        same = ok_new == ok_old
        diff = np.nanmax(np.abs(uv_new[ok_new] - uv_old[ok_new])) \
            if ok_new.any() else 0.0
        result["vs_gt_projection_max_px"] = float(diff)
        result["vs_gt_projection_mask_equal"] = bool(same.all())
    return result


def draw(image, camera, world_pts, depth_color, boxes, stats):
    vis = image.copy()
    uv, depth, in_image = camera.project_points(world_pts)
    for (u, v), c in zip(uv[in_image].astype(int), depth_color[in_image]):
        cv2.circle(vis, (u, v), 2, tuple(int(x) for x in c), -1)
    for (object_id, cls, corners), st in zip(boxes, stats):
        cuv, front = camera.project(corners)
        for a, b in EDGES:
            if front[a] and front[b]:
                cv2.line(vis, tuple(cuv[a].astype(int)),
                         tuple(cuv[b].astype(int)), (0, 255, 0), 2,
                         cv2.LINE_AA)
        if st["box2d"]:
            u0, v0, u1, v1 = map(int, st["box2d"])
            cv2.rectangle(vis, (u0, v0), (u1, v1), (0, 255, 255), 1)
            text = (f"{cls} n={st['lidar_in_box3d']} "
                    f"in2d={st['in_box2d_ratio']:.2f}"
                    if st["lidar_in_box3d"] else f"{cls} n=0")
            cv2.putText(vis, text, (u0, max(v0 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                        cv2.LINE_AA)
    for (u, v) in uv[stats_points_mask(stats, len(world_pts))
                     & in_image].astype(int):
        cv2.circle(vis, (u, v), 3, (0, 0, 255), -1)
    return vis


def stats_points_mask(stats, n):
    mask = np.zeros(n, dtype=bool)
    for st in stats:
        mask |= st.pop("_mask")
    return mask


def check_frame(bag, camera, lidar_pose, recorded, gt):
    image = bag.image_at(recorded, gt["camera_stamp_ns"])
    raw, chosen = bag.merged_scan(recorded, gt["camera_stamp_ns"])
    record = {
        "bag": bag.dir.name,
        "camera_stamp_ns": gt["camera_stamp_ns"],
        "merge_scans_ns": chosen,
        "merge_equals_gt_lidar_stamps": chosen == gt.get("lidar_stamps_ns"),
    }
    if raw is None:
        record["status"] = "missing_scan"
        return record, image
    roi, _ = filter_roi(raw)
    voxel = voxel_downsample(roi, 0.2)
    world = cloud_to_world(voxel, lidar_pose)

    rng = np.linalg.norm(voxel, axis=1)
    norm = np.clip(rng / 60.0 * 255, 0, 255).astype(np.uint8)
    colors = cv2.applyColorMap(norm.reshape(-1, 1), cv2.COLORMAP_TURBO)
    colors = colors.reshape(-1, 3)

    boxes = gt_boxes(gt, bag.scene)
    stats = []
    for object_id, cls, corners in boxes:
        box = camera.box2d(corners)
        inside = inside_box(world, corners, margin=0.15)
        st = {"object_id": object_id, "class": cls,
              "box2d": list(box["box"]) if box else None,
              "truncation": round(box["truncation"], 3) if box else None,
              "lidar_in_box3d": int(inside.sum()),
              "in_box2d_ratio": None, "_mask": inside}
        if box and inside.any():
            uv, _, _ = camera.project_points(world[inside])
            u0, v0, u1, v1 = box["box"]
            with np.errstate(invalid="ignore"):
                ok = ((uv[:, 0] >= u0) & (uv[:, 0] <= u1)
                      & (uv[:, 1] >= v0) & (uv[:, 1] <= v1))
            st["in_box2d_ratio"] = float(ok.mean())
        stats.append(st)

    vis = draw(image, camera, world, colors, boxes, stats)
    record["status"] = "ok"
    record["objects"] = stats
    return record, vis


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="*")
    ap.add_argument("--out", default=str(
        Path.home() / "fusion_work" / "results" / "proj_check"))
    ap.add_argument("--frames", type=int, default=1,
                    help="MEASURING frames per bag (S7 always gets 3)")
    args = ap.parse_args()

    bags = args.bags or [str(DATA / b) for b in DEFAULT_BAGS]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report = {"regression": {}, "frames": []}
    for bag_dir in bags:
        bag = Bag(bag_dir)
        camera, lidar_pose, _ = bag.calibration()
        report["regression"][bag.dir.name] = regression_check(bag, camera)
        frames = bag.measuring()
        n = 3 if bag.dir.name.startswith("cap07") else args.frames
        picks = np.linspace(0, len(frames) - 1, n).round().astype(int)
        for k in picks:
            recorded, gt = frames[k]
            record, vis = check_frame(bag, camera, lidar_pose, recorded, gt)
            report["frames"].append(record)
            path = out / f"{bag.dir.name}_m{k:03d}.jpg"
            cv2.imwrite(str(path), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            summary = ", ".join(
                f"{o['class']}:{o['lidar_in_box3d']}/"
                f"{'-' if o['in_box2d_ratio'] is None else round(o['in_box2d_ratio'], 2)}"
                for o in record.get("objects", []))
            print(f"{bag.dir.name} m{k:03d} {record['status']} "
                  f"merge==gt:{record['merge_equals_gt_lidar_stamps']} "
                  f"[{summary}]", flush=True)
        print(bag.dir.name, report["regression"][bag.dir.name], flush=True)

    with open(out / "summary.json", "w", encoding="utf8") as handle:
        json.dump(report, handle, indent=1, ensure_ascii=False)
    print("written", out)


if __name__ == "__main__":
    main()
