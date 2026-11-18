"""Camera-LiDAR fusion for one frame (no ROS).

Inputs are what the ROS topics carry, so the offline tools and the node share
this code:
    LiDAR objects   per-object points in OS1_A (/lidar/objects/points grouped
                    by object_id) and their LiDAR ids
    detections      camera Detection list (/camera/detections)
    calibration     Camera (K, world <- camera_A), world <- OS1_A pose

Processing uses only world, OS1_A and camera_A. GT and the eval frame are
not used here; the zone and crane mask are fixed world boxes from config.

Output per object (source):
    fused       detection + LiDAR object(s): class, score, positions
    camera_only detection without LiDAR: class, score, box, no position
                (phase 1; ground back-projection is phase 2)
    lidar_only  LiDAR object without detection, not crane, centre inside
                the zone: class "unknown"
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from association import AssociationParams, associate
from background import CraneMask, Zone
from correction import (
    CorrectionParams,
    correct_center,
    nearest_point,
)
from detections import Detection

SCHEMA = "fusion-objects-v1"
UNKNOWN = "unknown"


@dataclass
class FusionConfig:
    class_sizes: Dict[str, tuple]
    zone: Zone
    crane_mask: CraneMask
    conf_threshold: float = 0.25
    association: AssociationParams = field(default_factory=AssociationParams)
    correction: CorrectionParams = field(default_factory=CorrectionParams)
    # {class: (x, y)} world-AABB references reported as an alternative
    # correction (telehandler catalog value).
    aabb_references: Dict[str, tuple] = field(default_factory=dict)
    # Classes whose front-face correction is off (outer size includes a boom
    # or arm, so a body-based correction does not apply).
    no_correction: frozenset = frozenset()


@dataclass
class FusedObject:
    source: str                         # fused / camera_only / lidar_only
    cls: str
    score: Optional[float]
    det_index: Optional[int]
    box_xyxy: Optional[tuple]
    lidar_ids: List[int]
    point_count: int = 0
    center_raw: Optional[np.ndarray] = None
    center_corrected: Optional[np.ndarray] = None
    correction: Optional[dict] = None
    nearest_point: Optional[np.ndarray] = None
    nearest_horizontal_distance: Optional[float] = None
    nearest_distance: Optional[float] = None
    size_observed: Optional[np.ndarray] = None
    size_class: Optional[tuple] = None
    match: Optional[dict] = None
    flags: List[str] = field(default_factory=list)
    points_world: Optional[np.ndarray] = None   # kept for evaluation only


@dataclass
class FusionResult:
    objects: List[FusedObject]
    counts: Dict[str, int]


def _round(v, digits=3):
    return None if v is None else np.round(np.asarray(v, float), digits).tolist()


def object_to_dict(obj):
    """JSON-ready dict (fusion-objects-v1 object), world coordinates."""
    return {
        "class": obj.cls,
        "score": None if obj.score is None else round(obj.score, 4),
        "source": obj.source,
        "lidar_ids": obj.lidar_ids,
        "det_index": obj.det_index,
        "box_xyxy": _round(obj.box_xyxy, 1),
        "point_count": obj.point_count,
        "center_raw_world": _round(obj.center_raw),
        "center_corrected_world": _round(obj.center_corrected),
        "correction": obj.correction,
        "nearest_point_world": _round(obj.nearest_point),
        "nearest_horizontal_distance_m": None
        if obj.nearest_horizontal_distance is None
        else round(obj.nearest_horizontal_distance, 3),
        "nearest_distance_m": None if obj.nearest_distance is None
        else round(obj.nearest_distance, 3),
        "size_observed_m": _round(obj.size_observed),
        "size_class_m": None if obj.size_class is None
        else list(obj.size_class),
        "match": obj.match,
        "flags": obj.flags,
    }


def _positions(obj, pts_world, sensor_world, size, config, cls):
    lo, hi = pts_world.min(axis=0), pts_world.max(axis=0)
    obj.size_observed = hi - lo
    obj.point_count = len(pts_world)
    obj.nearest_point, obj.nearest_horizontal_distance = nearest_point(
        pts_world, sensor_world)
    obj.nearest_distance = float(np.min(np.linalg.norm(
        pts_world - sensor_world, axis=1)))
    disabled = cls in config.no_correction
    corr = correct_center(pts_world, sensor_world,
                          None if disabled else size, config.correction,
                          None if disabled else config.aabb_references.get(cls))
    if disabled:
        corr.method = "class_disabled"
    obj.center_raw = corr.center_raw
    obj.center_corrected = corr.center_corrected
    obj.correction = {
        "method": corr.method,
        "shift_m": round(corr.shift_m, 3),
        "expected_depth_m": None if corr.expected_depth is None
        else round(corr.expected_depth, 3),
        "observed_depth_m": round(corr.observed_depth, 3),
        "heading_deg": None if corr.heading_deg is None
        else round(corr.heading_deg, 1),
    }
    if corr.alternatives:
        obj.correction["alternatives"] = {
            name: {"center_corrected_world": _round(alt["center_corrected"]),
                   "expected_depth_m": round(alt["expected_depth"], 3),
                   "shift_m": round(alt["shift_m"], 3)}
            for name, alt in corr.alternatives.items()}


def fuse_frame(object_points, lidar_ids, detections: List[Detection], camera,
               lidar_pose, config: FusionConfig, keep_points=False):
    """Fuse one frame.

    Args:
        object_points: list of (n_i, 3) OS1_A arrays, one per LiDAR object.
        lidar_ids: LiDAR object id per entry (from /lidar/objects).
        detections: camera detections of the same camera stamp.
        camera: projection.Camera.
        lidar_pose: ReferencePose world <- OS1_A.
        config: FusionConfig.
        keep_points: store world points on the objects (evaluation).

    Returns:
        FusionResult.
    """
    sensor_world = lidar_pose.to_reference(np.zeros((1, 3)))[0]
    world = [lidar_pose.to_reference(p) for p in object_points]
    n_objects = len(world)
    if n_objects:
        all_world = np.concatenate(world)
        labels = np.concatenate([np.full(len(w), i) for i, w in
                                 enumerate(world)])
    else:
        all_world = np.empty((0, 3))
        labels = np.empty(0, dtype=np.int64)
    uv, _, in_image = camera.project_points(all_world)

    dets = [d for d in detections if d.score >= config.conf_threshold]
    det_index = [i for i, d in enumerate(detections)
                 if d.score >= config.conf_threshold]
    boxes = np.array([d.box_xyxy for d in dets], dtype=np.float64).reshape(-1, 4)
    names = [d.class_name for d in dets]
    assoc = associate(uv, in_image, labels, n_objects, boxes, names,
                      [w[:, :2] for w in world], config.class_sizes,
                      config.association)

    objects: List[FusedObject] = []
    for m in assoc.matches:
        det = dets[m.det_index]
        pts = np.concatenate([world[o] for o in m.object_indices])
        size = config.class_sizes.get(det.class_name)
        obj = FusedObject(
            source="fused", cls=det.class_name, score=det.score,
            det_index=det_index[m.det_index], box_xyxy=det.box_xyxy,
            lidar_ids=[int(lidar_ids[o]) for o in m.object_indices],
            size_class=size,
            match={"r_obj": round(m.r_obj, 3), "r_box": round(m.r_box, 3),
                   "n_in": m.n_in},
        )
        if m.fragments_merged:
            obj.flags.append("fragment_merged")
        _positions(obj, pts, sensor_world, size, config, det.class_name)
        if keep_points:
            obj.points_world = pts
        objects.append(obj)

    for b in assoc.unmatched_dets:
        det = dets[b]
        objects.append(FusedObject(
            source="camera_only", cls=det.class_name, score=det.score,
            det_index=det_index[b], box_xyxy=det.box_xyxy, lidar_ids=[],
            size_class=config.class_sizes.get(det.class_name)))

    counts = {"lidar_objects": n_objects, "detections": len(dets),
              "fused": len(assoc.matches),
              "camera_only": len(assoc.unmatched_dets),
              "lidar_only": 0, "lidar_crane": 0, "lidar_out_of_zone": 0}
    for o in assoc.unmatched_objects:
        pts = world[o]
        if config.crane_mask.is_crane(pts):
            counts["lidar_crane"] += 1
            continue
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if not config.zone.contains(((lo + hi) / 2.0)[:2])[0]:
            counts["lidar_out_of_zone"] += 1
            continue
        obj = FusedObject(source="lidar_only", cls=UNKNOWN, score=None,
                          det_index=None, box_xyxy=None,
                          lidar_ids=[int(lidar_ids[o])])
        _positions(obj, pts, sensor_world, None, config, UNKNOWN)
        if assoc.n_visible[o] == 0:
            obj.flags.append("outside_camera_view")
        if keep_points:
            obj.points_world = pts
        objects.append(obj)
        counts["lidar_only"] += 1
    return FusionResult(objects, counts)
