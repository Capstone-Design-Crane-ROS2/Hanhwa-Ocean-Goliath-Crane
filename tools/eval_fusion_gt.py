#!/usr/bin/env python3
"""Offline step (b): fuse the cached detections with the cached LiDAR data
and score against the GT (system Python, no bag access).

Inputs
    detection cache  ~/fusion_work/det_cache/<run>/<scenario>/<bag>.json
    LiDAR cache      ~/fusion_work/lidar_cache/<scenario>/<bag>.npz
LiDAR objects are made exactly like lidar_object_node (Euclidean 0.6 m,
estimate_objects with the world pose and default limits) from the cached,
already height-banded points.

Scoring (GT used only here)
    GT status   in_image (2D box exists), lidar_observable (>= 3 kept points
                in the box with 0.15 m margin, like eval_objects_gt),
                out_of_roi (GT centre outside the team ROI in OS1_A),
                blind (in ROI, not observable)
    matching    predictions with a position (fused, lidar_only) vs GT by
                Hungarian on horizontal distance of the corrected centre,
                gate 0.5 * GT footprint diagonal + gate_extra m;
                camera_only vs remaining GT by 2D IoU >= 0.3
    GT position box centre = mean of the 8 corners of the camera-time frame
                GT (primary, user decision 2026-11-09); errors are also given
                against ground_truth{x, y} (asset origin; differs from the
                box centre by 0.47 m for scissor_lift, <= 0.10 m otherwise)
    zone        detection rates are given for GT whose box centre is in the
                zone (primary) and for all GT
    baseline    LiDAR only: every team object, bbox centre, same matching
    GT 외 실물   unmatched predictions at a position (1 m cell, eval) present
                in >= 80 % of a bag's frames and carrying a YOLO class (or
                within 2 m of such a cell); persistent ones without a class
                are "fixed_unclassified", the rest "false_positive_candidate".
                Camera-only boxes: same class, centre within a 20 px cell.

Splits (instruction list; split file from the YOLO team not yet received ->
"분할 파일 미확인"): holdout, validation, S7 (partly trained), train.

Tuning (config/fusion/tuning.yaml, off unless --tuning is given or one of
the --max-shift-* / --edge-* / --min-points-small options is set; without
them the result equals v2).

Calibration error test (--calib-*): the fusion uses a perturbed camera_A
(rotation about the camera_A axes, world translation, fx/fy scale); the GT
status and 2D boxes keep the true camera.

Extra metrics: fusion_rate = GT matched by a fused object / GT;
wrong_fusion = fused objects matched to a GT of another class + unmatched
fused objects in the zone that are false_positive_candidate.

Usage:
    python3 tools/eval_fusion_gt.py [--split validation] [--conf 0.25]
        [--min-r-obj 0.5] [--tuning FILE] [--out DIR] [--tag NAME]
        [--system-params config/system/<dataset>.yaml] [--class-sizes FILE]
    Without --system-params the zone / crane mask / front are the 1st
    dataset values of config/fusion (do not use it for other datasets).
"""

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for sub in ("lidar", "fusion", "tools"):
    sys.path.insert(0, str(ROOT / sub))

from association import AssociationParams  # noqa: E402
from crane_site import Site  # noqa: E402
from cluster_extractor import EuclideanClusterExtractor  # noqa: E402
from correction import CorrectionParams, load_class_sizes  # noqa: E402
from detections import load_cache  # noqa: E402
from eval_objects_gt import gt_boxes, inside_box  # noqa: E402
from fusion_core import (  # noqa: E402
    FusionConfig, apply_tuning, fuse_frame, load_tuning)
from object_estimator import ReferencePose, estimate_objects  # noqa: E402
from projection import Camera  # noqa: E402
from roi_filter import DEFAULT_ROI  # noqa: E402

HOME = Path.home() / "fusion_work"
DET_CACHE = HOME / "det_cache" / "varied_960_c0.05"
LIDAR_CACHE = HOME / "lidar_cache"

HOLDOUT = {
    "cap01a_gallery_vehicles_25m_s01_yaw000_run01",
    "cap01b_gallery_props_18m_s01_yaw000_run01",
    *(f"cap02_row_sweep_3p_1_50_s{s:02d}_x{x:05.1f}m_run01"
      for s, x in ((2, 3), (6, 7), (10, 11), (14, 15), (17, 30), (21, 50))),
    "s10_yaw_sweep_vehicles_s01_yaw045_run01",
    "s10_yaw_sweep_vehicles_s05_yaw225_run01",
}
VALIDATION = {
    "cap02_row_sweep_3p_1_50_s04_x005.0m_run01",
    "cap02_row_sweep_3p_1_50_s19_x040.0m_run01",
    "s10_yaw_sweep_vehicles_s03_yaw135_run01",
}
SPLIT_NOTE = "지시서 목록 기준, 분할 파일 미확인"
MIN_OBSERVED = 3
IGNORE_CLASS = {"static_prop"}


def split_of(bag):
    if bag in HOLDOUT:
        return "holdout"
    if bag in VALIDATION:
        return "validation"
    if bag.startswith("cap07"):
        return "S7"
    return "train"


def to_eval(xy, ev):
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([ev["dx"] * (xy[..., 0] - ev["ox"]),
                     ev["sy"] * (xy[..., 1] - ev["oy"])], axis=-1)


def point_rect_distance(p, corners_xy):
    """Horizontal distance from p to a rectangle (4 corners, in order)."""
    a = corners_xy
    inside = True
    best = np.inf
    for i in range(4):
        s, e = a[i], a[(i + 1) % 4]
        edge = e - s
        t = np.clip((p - s) @ edge / (edge @ edge), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (s + t * edge))))
        cross = edge[0] * (p - s)[1] - edge[1] * (p - s)[0]
        inside &= cross >= 0
    # Corners may be clockwise; test both orientations.
    inside_cw = all(
        ((a[(i + 1) % 4] - a[i])[0] * (p - a[i])[1]
         - (a[(i + 1) % 4] - a[i])[1] * (p - a[i])[0]) <= 0
        for i in range(4))
    return 0.0 if inside or inside_cw else best


def near_ray_error(points_xy, footprint_xy, sensor_xy):
    """Closest point along the sensor ray: points minus GT footprint."""
    d = points_xy.mean(axis=0) - sensor_xy
    ray = d / max(np.linalg.norm(d), 1e-9)
    return float(((points_xy - sensor_xy) @ ray).min()
                 - ((footprint_xy - sensor_xy) @ ray).min())


def iou2d(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) \
        - inter
    return inter / union if union > 0 else 0.0


def hungarian(cost, valid):
    if not valid.any():
        return []
    rows, cols = linear_sum_assignment(np.where(valid, cost, 1e6))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]


def gt_records(gt, scene, camera, lidar_pose, ev, world_pts, sensor_xy,
               zone):
    """GT objects of one frame with status and reference positions."""
    lo, hi = DEFAULT_ROI.as_arrays()
    frame_objects = {o["object_id"]: o for o in gt["objects"]}
    out = []
    for object_id, cls, corners in gt_boxes(gt, scene):
        fo = frame_objects[object_id]
        g = fo.get("ground_truth") or {}
        box = camera.box2d(corners)
        observed = int(inside_box(world_pts, corners, 0.15).sum()) \
            if len(world_pts) else 0
        center_os1 = lidar_pose.to_cloud(corners.mean(axis=0)[None])[0]
        in_roi = bool(((center_os1 >= lo) & (center_os1 <= hi)).all())
        if observed >= MIN_OBSERVED:
            status = "lidar_observable"
        elif not in_roi:
            status = "out_of_roi"
        else:
            status = "blind"
        footprint = corners[:4, :2]
        center_world = corners.mean(axis=0)
        rec = {
            "object_id": object_id, "class": cls,
            "gt_xy": to_eval(center_world[:2], ev).tolist(),
            "gt_xy_origin": [g.get("x"), g.get("y")] if g else None,
            "in_zone": bool(zone.contains(center_world[:2])[0]),
            "front_x": float(to_eval(footprint, ev)[:, 0].min()),
            "footprint_world": footprint,
            "near_hdist": point_rect_distance(sensor_xy, footprint),
            "diag": float(np.linalg.norm(footprint[2] - footprint[0])),
            "box2d": list(box["box"]) if box else None,
            "truncation": box["truncation"] if box else None,
            "in_image": box is not None,
            "lidar_points": observed,
            "status": status,
            "moving": bool(fo.get("moving", False)),
        }
        out.append(rec)
    return out


def match_frame(preds, gts, gate_extra):
    """Indices (pred, gt) for positioned preds, then camera_only by IoU."""
    pos = [i for i, p in enumerate(preds) if p["xy"] is not None]
    pairs = []
    if pos and gts:
        cost = np.array([[np.linalg.norm(np.subtract(preds[i]["xy"],
                                                     g["gt_xy"]))
                          for g in gts] for i in pos])
        gate = np.array([0.5 * g["diag"] + gate_extra for g in gts])[None, :]
        pairs = [(pos[r], c) for r, c in hungarian(cost, cost <= gate)]
    used = {c for _, c in pairs}
    cam = [i for i, p in enumerate(preds) if p["xy"] is None and p["box"]]
    rest = [j for j, g in enumerate(gts) if j not in used and g["box2d"]]
    if cam and rest:
        iou = np.array([[iou2d(preds[i]["box"], gts[j]["box2d"])
                         for j in rest] for i in cam])
        pairs += [(cam[r], rest[c])
                  for r, c in hungarian(1 - iou, iou >= 0.3)]
    return pairs


def perturbed_camera(camera, args, bag):
    """Camera with the --calib-* errors applied (same camera when none)."""
    rot = np.array(args.calib_rot_deg or (0.0, 0.0, 0.0), float)
    trans = np.array(args.calib_trans_m or (0.0, 0.0, 0.0), float)
    if args.calib_random_rot_deg or args.calib_random_trans_m:
        rng = np.random.default_rng(args.calib_seed)
        if args.calib_random_rot_deg:
            axis = rng.normal(size=3)
            rot = rot + np.degrees(Rotation.from_rotvec(
                np.radians(args.calib_random_rot_deg) * axis
                / np.linalg.norm(axis)).as_euler("xyz"))
        if args.calib_random_trans_m:
            d = rng.normal(size=3)
            trans = trans + args.calib_random_trans_m * d / np.linalg.norm(d)
    if not rot.any() and not trans.any() and args.calib_f_scale == 1.0:
        return camera
    pose = camera.pose
    q = (Rotation.from_quat(pose.rotation_xyzw)
         * Rotation.from_euler("xyz", rot, degrees=True)).as_quat()
    K = camera.K.copy()
    K[0, 0] *= args.calib_f_scale
    K[1, 1] *= args.calib_f_scale
    return Camera(K, camera.w, camera.h, ReferencePose(
        tuple(q), tuple(np.asarray(pose.translation, float) + trans)))


def evaluate_bag(npz_path, det_path, config, args):
    data = np.load(npz_path)
    calib = json.loads(str(data["calib_json"]))
    scene = json.loads(str(data["scene_json"]))
    ev = scene["eval_frame"]
    camera = Camera.from_tf(calib["K"], calib["width"], calib["height"],
                            calib["camera_A"]["rotation_xyzw"],
                            calib["camera_A"]["translation"])
    fuse_camera = perturbed_camera(camera, args, Path(npz_path).stem)
    lidar_pose = ReferencePose(calib["OS1_A"]["rotation_xyzw"],
                               calib["OS1_A"]["translation"])
    site = args.site.at_pose(lidar_pose)
    config = replace(config, zone=site.zone, crane_mask=site.crane_mask,
                     front=site.front)
    sensor = np.array(calib["OS1_A"]["translation"])
    _, det_frames = load_cache(det_path)
    extractor = EuclideanClusterExtractor()
    bag = Path(npz_path).stem
    split = split_of(bag)
    scenario = Path(npz_path).parent.name.split("_")[0]

    records, unmatched, base, frames_info, times = [], [], [], [], []
    for k, cam_stamp in enumerate(data["camera_stamps"]):
        gt = json.loads(str(data["gt_json"][k]))
        pts = data["points"][data["offsets"][k]:data["offsets"][k + 1]]
        dets = det_frames.get(int(cam_stamp), {}).get("detections", [])

        t0 = time.perf_counter()
        objects, _ = estimate_objects(pts, extractor.extract(pts), lidar_pose)
        result = fuse_frame([pts[o.point_indices] for o in objects],
                            [o.id for o in objects], dets, fuse_camera,
                            lidar_pose, config, keep_points=True)
        times.append((time.perf_counter() - t0) * 1e3)

        world = lidar_pose.to_reference(pts)
        gts = gt_records(gt, scene, camera, lidar_pose, ev, world, sensor[:2],
                         config.zone)
        preds = []
        for obj in result.objects:
            has = obj.center_corrected is not None
            preds.append({
                "obj": obj,
                "xy": to_eval(obj.center_corrected[:2], ev).tolist()
                if has else None,
                "box": obj.box_xyxy,
            })
        pairs = match_frame(preds, gts, args.gate_extra)
        matched_gt = {j: i for i, j in pairs}
        common = {"bag": bag, "scenario": scenario, "split": split,
                  "camera_stamp_ns": int(cam_stamp)}
        for j, g in enumerate(gts):
            rec = dict(common, **{k2: g[k2] for k2 in (
                "object_id", "class", "status", "in_image", "truncation",
                "lidar_points", "moving", "in_zone")})
            rec["gt_x"], rec["gt_y"] = g["gt_xy"]
            if g["gt_xy_origin"] is not None:
                rec["gt_origin_x"], rec["gt_origin_y"] = g["gt_xy_origin"]
            i = matched_gt.get(j)
            rec["matched"] = i is not None
            if i is not None:
                obj = preds[i]["obj"]
                rec.update({"source": obj.source, "pred_class": obj.cls,
                            "score": obj.score,
                            "class_ok": obj.cls == g["class"],
                            "box_edge": "box_edge" in obj.flags,
                            "capped": "correction_capped" in obj.flags})
                if obj.center_corrected is not None:
                    raw = to_eval(obj.center_raw[:2], ev)
                    cor = to_eval(obj.center_corrected[:2], ev)
                    gxy = np.array(g["gt_xy"], float)
                    rec.update({
                        "err_xy_raw": float(np.linalg.norm(raw - gxy)),
                        "err_xy_corrected": float(np.linalg.norm(cor - gxy)),
                        "err_x_raw": float(raw[0] - gxy[0]),
                        "err_x_corrected": float(cor[0] - gxy[0]),
                        "shift_m": obj.correction["shift_m"],
                        "correction_method": obj.correction["method"],
                        "fragments": "fragment_merged" in obj.flags,
                        "obs_diag": float(np.hypot(*np.ptp(
                            obj.points_world[:, :2], axis=0))),
                        "err_front_x": float(to_eval(
                            obj.points_world[:, :2], ev)[:, 0].min()
                            - g["front_x"]),
                        "err_near_hdist": float(
                            obj.nearest_horizontal_distance - g["near_hdist"]),
                        # near face along the sensor ray: visible surface
                        # minus GT box face (> 0: surface inside the box)
                        "err_near_ray": near_ray_error(
                            obj.points_world[:, :2], g["footprint_world"],
                            sensor[:2]),
                    })
                    if g["gt_xy_origin"] is not None:
                        oxy = np.array(g["gt_xy_origin"], float)
                        rec["err_xy_raw_origin"] = float(
                            np.linalg.norm(raw - oxy))
                        rec["err_xy_corrected_origin"] = float(
                            np.linalg.norm(cor - oxy))
                    alt = (obj.correction.get("alternatives") or {}).get(
                        "catalog_aabb")
                    if alt:
                        rec["err_xy_catalog_aabb"] = float(np.linalg.norm(
                            to_eval(alt["center_corrected_world"][:2], ev)
                            - gxy))
            records.append(rec)
        used = {i for i, _ in pairs}
        for i, p in enumerate(preds):
            if i in used:
                continue
            obj = p["obj"]
            in_zone = None
            if obj.center_corrected is not None:
                in_zone = bool(config.zone.contains(obj.center_corrected[:2])[0])
            unmatched.append(dict(common, source=obj.source, pred_class=obj.cls,
                                  score=obj.score, xy=p["xy"],
                                  box=None if obj.box_xyxy is None
                                  else [round(v, 1) for v in obj.box_xyxy],
                                  in_zone=in_zone, flags=";".join(obj.flags),
                                  point_count=obj.point_count))

        # LiDAR-only baseline: all team objects, bbox centre, same gate.
        bpreds = [{"xy": to_eval(o.center_reference[:2], ev).tolist(),
                   "box": None} for o in objects]
        bpairs = match_frame(bpreds, gts, args.gate_extra)
        bmatched = {j: i for i, j in bpairs}
        for j, g in enumerate(gts):
            i = bmatched.get(j)
            rec = dict(common, object_id=g["object_id"], cls=g["class"],
                       status=g["status"], in_zone=g["in_zone"],
                       matched=i is not None)
            if i is not None:
                rec["err_xy"] = float(np.linalg.norm(
                    np.subtract(bpreds[i]["xy"], g["gt_xy"])))
                rec["err_x"] = float(bpreds[i]["xy"][0] - g["gt_xy"][0])
                if g["gt_xy_origin"] is not None:
                    rec["err_xy_origin"] = float(np.linalg.norm(
                        np.subtract(bpreds[i]["xy"], g["gt_xy_origin"])))
            base.append(rec)
        bused = {i for i, _ in bpairs}
        frames_info.append(dict(common, **result.counts,
                                baseline_unmatched_in_zone=sum(
                                    1 for i, o in enumerate(objects)
                                    if i not in bused and config.zone.contains(
                                        o.center_reference[:2])[0]),
                                baseline_objects=len(objects)))
    return records, unmatched, base, frames_info, times


def pct(values, q):
    values = [v for v in values if v is not None]
    return round(float(np.percentile(values, q)), 3) if values else None


def classify_unmatched(unmatched, frames, radius=1.5, min_share=0.8,
                       min_iou=0.5, classed_radius=3.0):
    """Label unmatched predictions with evidence.

    Persistence (per bag): the share of the bag's frames in which some
    unmatched prediction lies within `radius` m (eval xy) of this one; for
    camera-only boxes, a same-class unmatched box with IoU >= min_iou.
        gt_external_real          persistent (>= min_share) and a YOLO class
                                  on it, or a persistent classed prediction
                                  within `classed_radius` m in the same bag
                                  (fragments; forklift L = 3.73 m) or in
                                  another bag (all bags share one site; YOLO
                                  missed the background forklift in two S2
                                  bags) -> evidence "same_bag"/"other_bag"
        fixed_unclassified        persistent, never classed (LiDAR only)
        false_positive_candidate  not persistent
    A 1 m grid was tried first; positions on cell borders (the background
    forklift at the zone edge) split across cells and lost persistence.
    """
    nframes = defaultdict(int)
    for f in frames:
        nframes[f["bag"]] += 1
    by_bag = defaultdict(list)
    for r in unmatched:
        by_bag[r["bag"]].append(r)
    classed_sites = defaultdict(list)   # bag -> [(xy, class)]
    for bag, rows in by_bag.items():
        pos = [r for r in rows if r["xy"] is not None]
        if not pos:
            continue
        xy = np.array([r["xy"] for r in pos])
        stamps = np.array([r["camera_stamp_ns"] for r in pos])
        for i, r in enumerate(pos):
            near = np.linalg.norm(xy - xy[i], axis=1) <= radius
            r["cell_frame_share"] = round(
                len(set(stamps[near].tolist())) / nframes[bag], 3)
            if r["pred_class"] != "unknown" and r["cell_frame_share"] >= min_share:
                classed_sites[bag].append((xy[i], r["pred_class"]))
    for bag, rows in by_bag.items():
        for r in rows:
            if r["xy"] is None:
                same = [q for q in rows if q["xy"] is None
                        and q["pred_class"] == r["pred_class"]
                        and iou2d(q["box"], r["box"]) >= min_iou]
                share = len({q["camera_stamp_ns"] for q in same}) / nframes[bag]
                r["cell_frame_share"] = round(share, 3)
                r["category"] = ("gt_external_real" if share >= min_share
                                 else "false_positive_candidate")
                r["evidence"] = f"box persistent {share:.2f}, class {r['pred_class']}"
                continue
            if r["cell_frame_share"] < min_share:
                r["category"] = "false_positive_candidate"
                r["evidence"] = f"position share {r['cell_frame_share']:.2f}"
                continue
            xy = np.array(r["xy"])
            if r["pred_class"] != "unknown":
                r["category"], r["evidence"] = "gt_external_real", "own class"
                continue
            hit = None
            for src in [bag] + [b for b in classed_sites if b != bag]:
                for cxy, cls in classed_sites[src]:
                    if np.linalg.norm(cxy - xy) <= classed_radius:
                        hit = ("same_bag" if src == bag else "other_bag", cls)
                        break
                if hit:
                    break
            if hit:
                r["category"] = "gt_external_real"
                r["evidence"] = f"{hit[0]} {hit[1]} within {classed_radius} m"
            else:
                r["category"] = "fixed_unclassified"
                r["evidence"] = "persistent, no class"
    return unmatched


def summarize(records, unmatched, base, frames):
    def group(rows, key):
        out = defaultdict(list)
        for r in rows:
            out[key(r)].append(r)
        return out

    def stats(rows):
        n = len(rows)
        matched = [r for r in rows if r["matched"]]
        cls_rows = [r for r in matched if r["class"] not in IGNORE_CLASS
                    and r.get("pred_class") not in (None, "unknown")]
        fused = [r for r in matched if "err_xy_corrected" in r
                 and r["source"] == "fused"]

        def pp(key):
            return [pct([r.get(key) for r in fused], 50),
                    pct([r.get(key) for r in fused], 90)]
        return {
            "gt": n,
            "detected": round(len(matched) / n, 4) if n else None,
            "by_source": {s: sum(r.get("source") == s for r in matched)
                          for s in ("fused", "camera_only", "lidar_only")},
            "class_acc": round(sum(r["class_ok"] for r in cls_rows)
                               / len(cls_rows), 4) if cls_rows else None,
            "fused_n": len(fused),
            "err_xy_raw_p50_p90": pp("err_xy_raw"),
            "err_xy_corr_p50_p90": pp("err_xy_corrected"),
            "origin_err_xy_raw_p50_p90": pp("err_xy_raw_origin"),
            "origin_err_xy_corr_p50_p90": pp("err_xy_corrected_origin"),
            "abs_err_x_raw_p50": pct([abs(r["err_x_raw"]) for r in fused], 50),
            "abs_err_x_corr_p50": pct([abs(r["err_x_corrected"])
                                       for r in fused], 50),
            "err_front_x_p50_p90_abs": [
                pct([abs(r["err_front_x"]) for r in fused], 50),
                pct([abs(r["err_front_x"]) for r in fused], 90)],
            "front_x_bias_mean": round(float(np.mean(
                [r["err_front_x"] for r in fused])), 3) if fused else None,
            "fusion_rate": round(sum(r.get("source") == "fused"
                                     for r in matched) / n, 4) if n else None,
            "fused_wrong_class": sum(r.get("source") == "fused"
                                     and not r["class_ok"]
                                     and r["class"] not in IGNORE_CLASS
                                     for r in matched),
        }

    def base_stats(rows):
        n = len(rows)
        m = [r for r in rows if r["matched"]]
        return {"gt": n, "detected": round(len(m) / n, 4) if n else None,
                "err_xy_p50_p90": [pct([r["err_xy"] for r in m], 50),
                                   pct([r["err_xy"] for r in m], 90)],
                "origin_err_xy_p50_p90": [
                    pct([r.get("err_xy_origin") for r in m], 50),
                    pct([r.get("err_xy_origin") for r in m], 90)],
                "abs_err_x_p50": pct([abs(r["err_x"]) for r in m], 50)}

    summary = {"split_note": SPLIT_NOTE,
               "reference": "GT box centre (8-corner mean, camera time); "
                            "origin_* = vs ground_truth (asset origin)"}
    for scope, keep in (("zone", lambda r: r["in_zone"]),
                        ("all", lambda r: True)):
        recs = [r for r in records if keep(r)]
        bases = [r for r in base if keep(r)]
        summary[f"by_split_{scope}"] = {
            sp: stats(v) for sp, v in group(recs, lambda r: r["split"]).items()}
        summary[f"by_split_status_{scope}"] = {
            sp: {st: stats(x) for st, x in group(v, lambda r: r["status"]).items()}
            for sp, v in group(recs, lambda r: r["split"]).items()}
        summary[f"baseline_by_split_{scope}"] = {
            sp: base_stats(v) for sp, v in group(bases, lambda r: r["split"]).items()}
        summary[f"baseline_by_split_status_{scope}"] = {
            sp: {st: base_stats(x) for st, x in group(v, lambda r: r["status"]).items()}
            for sp, v in group(bases, lambda r: r["split"]).items()}
    summary["by_split_class_all"] = {
        sp: {c: stats(x) for c, x in group(v, lambda r: r["class"]).items()}
        for sp, v in group(records, lambda r: r["split"]).items()}

    classify_unmatched(unmatched, frames)
    summary["unmatched_by_split"] = {}
    for split, rows in group(unmatched, lambda r: r["split"]).items():
        nframes = sum(1 for f in frames if f["split"] == split)
        cats = {}
        for (src, zone, cat), v in group(rows, lambda r: (
                r["source"], {True: "in", False: "out", None: "no_pos"}[r["in_zone"]],
                r["category"])).items():
            cats[f"{src}/{zone}/{cat}"] = round(len(v) / nframes, 3)
        summary["unmatched_by_split"][split] = {
            "frames": nframes,
            "fused_false_positive_in_zone": sum(
                r["source"] == "fused" and r["in_zone"]
                and r["category"] == "false_positive_candidate" for r in rows),
            "per_frame": dict(sorted(cats.items())),
            "baseline_unmatched_in_zone_per_frame": round(float(np.mean(
                [f["baseline_unmatched_in_zone"] for f in frames
                 if f["split"] == split])), 3),
        }
    tele = [r for r in records if "err_xy_catalog_aabb" in r]
    if tele:
        summary["telehandler_catalog_aabb"] = {
            split: {"n": len(v),
                    "raw_p50": pct([r["err_xy_raw"] for r in v], 50),
                    "obb_lshape_p50": pct([r["err_xy_corrected"] for r in v], 50),
                    "catalog_aabb_p50": pct([r["err_xy_catalog_aabb"]
                                             for r in v], 50)}
            for split, v in group(tele, lambda r: r["split"]).items()}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", action="append",
                    help="holdout / validation / S7 / train (repeatable; "
                         "default all)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-r-obj", type=float, default=0.5)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--gate-extra", type=float, default=1.0)
    ap.add_argument("--min-points-heading", type=int,
                    default=CorrectionParams.min_points_heading)
    ap.add_argument("--no-correct-class", action="append", default=[],
                    help="class whose front-face correction is off "
                         "(repeatable)")
    ap.add_argument("--tuning", help="tuning.yaml to apply (default: none = v2)")
    ap.add_argument("--max-shift-m", type=float)
    ap.add_argument("--max-shift-ratio", type=float)
    ap.add_argument("--edge-margin-px", type=float)
    ap.add_argument("--edge-scale", type=float)
    ap.add_argument("--min-points-small", type=int)
    ap.add_argument("--small-footprint", type=float)
    ap.add_argument("--calib-rot-deg", type=float, nargs=3,
                    metavar=("RX", "RY", "RZ"),
                    help="camera_A rotation error about its x (right = "
                         "pitch), y (up = yaw), z (back = roll) axes")
    ap.add_argument("--calib-trans-m", type=float, nargs=3,
                    metavar=("DX", "DY", "DZ"), help="world translation error")
    ap.add_argument("--calib-random-rot-deg", type=float, default=0.0,
                    help="rotation error of this size about a random axis")
    ap.add_argument("--calib-random-trans-m", type=float, default=0.0,
                    help="translation error of this size, random direction")
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--calib-f-scale", type=float, default=1.0,
                    help="fx and fy scale (1.01 = +1 %%)")
    ap.add_argument("--det-cache", default=str(DET_CACHE))
    ap.add_argument("--lidar-cache", default=str(LIDAR_CACHE))
    ap.add_argument("--out", default=str(HOME / "results" / "eval"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--system-params",
                    help="config/system/<dataset>.yaml of the bags: zone, "
                         "crane mask and front as the fusion node with "
                         "system_params_file (fusion/crane_site.py); "
                         "default: config/fusion zone.yaml / crane_mask.yaml "
                         "(1st dataset only)")
    ap.add_argument("--class-sizes", help="class_sizes.yaml (default: "
                                          "config/fusion/class_sizes.yaml)")
    args = ap.parse_args()
    args.site = (Site.from_system_params(args.system_params)
                 if args.system_params else Site.legacy())
    print(args.site.describe(), flush=True)

    sizes, entries = (load_class_sizes(args.class_sizes) if args.class_sizes
                      else load_class_sizes())
    config = FusionConfig(
        class_sizes=sizes, zone=None, crane_mask=None,
        conf_threshold=args.conf,
        association=AssociationParams(min_r_obj=args.min_r_obj,
                                      merge_fragments=not args.no_merge),
        correction=CorrectionParams(
            min_points_heading=args.min_points_heading),
        no_correction=frozenset(args.no_correct_class),
        aabb_references={c: tuple(e["reference_catalog"][:2])
                         for c, e in entries.items()
                         if "reference_catalog" in e},
    )
    tuning = load_tuning(args.tuning) if args.tuning else {}
    for key, group, field in (
            ("max_shift_m", "correction", "max_shift_m"),
            ("max_shift_ratio", "correction", "max_shift_ratio"),
            ("min_points_small", "association", "min_points_small"),
            ("small_footprint", "association", "small_max_footprint"),
            ("edge_margin_px", "config", "edge_margin_px"),
            ("edge_scale", "config", "edge_correction_scale")):
        if getattr(args, key) is not None:
            tuning.setdefault(group, {})[field] = getattr(args, key)
    config = apply_tuning(config, tuning)

    records, unmatched, base, frames, times = [], [], [], [], []
    for npz in sorted(Path(args.lidar_cache).glob("*/*.npz")):
        bag = npz.stem
        if args.split and split_of(bag) not in args.split:
            continue
        det = Path(args.det_cache) / npz.parent.name / f"{bag}.json"
        r, u, b, f, t = evaluate_bag(npz, det, config, args)
        records += r
        unmatched += u
        base += b
        frames += f
        times += t
        print(f"{split_of(bag):10s} {bag}: {len(f)} frames, "
              f"GT {len(r)}, detected {sum(x['matched'] for x in r)}",
              flush=True)

    summary = summarize(records, unmatched, base, frames)
    summary["params"] = {k: v for k, v in vars(args).items() if k != "site"}
    summary["site"] = args.site.describe()
    summary["offline_fuse_ms_p50_p95"] = [pct(times, 50), pct(times, 95)]

    tag = args.tag or (f"conf{args.conf:g}_robj{args.min_r_obj:g}"
                       + ("_nomerge" if args.no_merge else ""))
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w", encoding="utf8") as handle:
        json.dump(summary, handle, indent=1, ensure_ascii=False)
    for name, rows in (("gt_records.csv", records),
                       ("unmatched.csv", unmatched),
                       ("baseline_lidar_only.csv", base),
                       ("frames.csv", frames)):
        if rows:
            keys = sorted({k for r in rows for k in r})
            with open(out / name, "w", newline="", encoding="utf8") as handle:
                writer = csv.DictWriter(handle, keys)
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps({k: summary[k] for k in (
        "by_split_zone", "baseline_by_split_zone", "unmatched_by_split")},
        indent=1, ensure_ascii=False))
    print("written", out)


if __name__ == "__main__":
    main()
