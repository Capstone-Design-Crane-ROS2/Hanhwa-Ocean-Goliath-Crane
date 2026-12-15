"""Shared LiDAR bits. Preprocessing and clustering are the team's own functions (team repo lidar/, main @ 6663463),
called exactly as their offline evaluator tools/eval_objects_gt.py calls them. Run with
  PYTHONPATH=pylibs ../yolo/venv/Scripts/python.exe <script>
The team code is taken from this repository's lidar/ folder, or from TEAM_LIDAR_DIR (e.g. a checkout of 6663463).
"""
import sys
from pathlib import Path

import numpy as np
import os  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "yolo")))

ROOT = Path(__file__).parent
sys.path[:0] = [os.environ.get("TEAM_LIDAR_DIR", str(ROOT.resolve().parents[1] / "lidar")), _YOLO_DIR]

from cluster_extractor import ClusterParams, EuclideanClusterExtractor  # noqa: E402
from common import BACKGROUND, CID, CLASSES  # noqa: E402
from ground_filter import GroundRemover, prior_from_transform  # noqa: E402
from object_estimator import EstimatorParams, ReferencePose, estimate_objects, height_band_mask  # noqa: E402
from roi_filter import filter_roi  # noqa: E402
from voxel_filter import voxel_downsample  # noqa: E402

BG = len(CLASSES)  # cluster label for "not one of the 22 classes"
IGNORE = -1
OX, OY = 398.88435030873717, 0.052  # eval frame origin of the shipyard (common.background_boxes)
BOX_MARGIN = 0.15  # team evaluator: voxel centroids may sit slightly outside a GT box
PURITY = 0.5  # team evaluator: a cluster belongs to a GT box when at least half its points are inside


def team_preprocess(points_sensor, remover, rot_xyzw, trans):
    """ROI -> voxel 0.2 m -> TF-based RANSAC ground removal. Returns non-ground points (sensor frame)."""
    roi, _ = filter_roi(np.asarray(points_sensor, np.float64))
    vox = voxel_downsample(roi, 0.2)
    ground, _ = remover.process(vox, prior_from_transform(rot_xyzw, trans, 0.0))
    return vox[~ground]


def team_objects(points_sensor, pose):
    """Height band -1..10 m -> Euclidean clustering 0.6 m -> estimator limits. Returns (cropped points, objects)."""
    keep = np.flatnonzero(height_band_mask(points_sensor, pose, -1.0, 10.0))
    cropped = points_sensor[keep]
    groups = EuclideanClusterExtractor(ClusterParams()).extract(cropped)
    objects, _ = estimate_objects(cropped, groups, pose, EstimatorParams())
    return cropped, objects


def inside_box(world, corners, margin=BOX_MARGIN):
    """Points inside a possibly yawed box (bottom 4 then top 4 corners), as in the team evaluator."""
    corners = np.asarray(corners, np.float64)
    origin = corners[0]
    inside = np.ones(len(world), dtype=bool)
    for corner in (corners[1], corners[3], corners[4]):
        axis = corner - origin
        length = np.linalg.norm(axis)
        along = (world - origin) @ (axis / length)
        inside &= (along > -margin) & (along < length + margin)
    return inside


def background_ignore_boxes(margin=1.25):
    """Parked shipyard objects the GT does not list: neither target nor background (same list the YOLO data greys out)."""
    out = []
    for x, y, _c, hl, hw, h in BACKGROUND:
        hl, hw = hl * margin, hw * margin
        cx, cy = x + OX, y + OY
        out.append(np.array([[cx - hl, cy - hw, 0], [cx + hl, cy - hw, 0], [cx + hl, cy + hw, 0], [cx - hl, cy + hw, 0],
                             [cx - hl, cy - hw, h * margin], [cx + hl, cy - hw, h * margin], [cx + hl, cy + hw, h * margin], [cx - hl, cy + hw, h * margin]]))
    return out


def label_clusters(world, objects, gt, ignore):
    """Cluster label: class id of the GT box holding >= half its points, IGNORE if it sits in an ignore box, else BG."""
    labels = []
    for obj in objects:
        w = world[obj.point_indices]
        lab = BG
        best = 0.0
        for cid, corners in gt:
            frac = inside_box(w, corners).mean()
            if frac >= PURITY and frac > best:
                best, lab = frac, cid
        if lab == BG and any(inside_box(w, c).mean() >= 0.3 for c in ignore):
            lab = IGNORE
        labels.append(lab)
    return np.array(labels, np.int16)


def frame_record(points_sensor, rot_xyzw, trans, remover, gt, ignore):
    """Everything both models need from one frame, in world coordinates (z up, ground at 0)."""
    pose = ReferencePose(tuple(rot_xyzw), tuple(trans))
    ng = team_preprocess(points_sensor, remover, rot_xyzw, trans)
    cropped, objects = team_objects(ng, pose)
    world = pose.to_reference(cropped).astype(np.float32)
    cluster = np.full(len(cropped), -1, np.int16)
    for i, obj in enumerate(objects):
        cluster[obj.point_indices] = i
    labels = label_clusters(world, objects, gt, ignore)
    return dict(points=world, cluster=cluster, cluster_label=labels,
                gt_cls=np.array([c for c, _ in gt], np.int16), gt_corners=np.array([c for _, c in gt], np.float32).reshape(-1, 8, 3),
                ign_corners=np.array(ignore, np.float32).reshape(-1, 8, 3), sensor=np.array(trans, np.float32))
