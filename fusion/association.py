"""Associate LiDAR objects with camera detections (no ROS, NumPy + SciPy).

A LiDAR object's points are projected into the image; only points that land
inside the image count (tall objects leave the frame at the top, which must
not lower their ratio). For object o and (slightly enlarged) box b:

    n_in(o, b)   visible points of o inside b
    r_obj(o, b)  n_in / visible points of o      how much of o is in b
    r_box(o, b)  n_in / visible points of all objects inside b
                                                  how much of b's LiDAR is o

A pair is a candidate when r_obj >= min_r_obj and n_in >= min_points.
Small classes (max(L, W) <= small_max_footprint) may use a lower point
minimum, min_points_small (0 = off, same minimum for every class): a traffic
cone at 18 m often has fewer than 3 points inside its box.
Primary pairs are assigned 1:1 by the Hungarian method with cost
1 - r_obj * r_box. Then, for each matched box, other unassigned candidates
of that box are merged in as fragments (e.g. a truck's cab and bed) when the
merged footprint stays within the class size times max_size_ratio and the
fragment is within one class length of the primary.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class AssociationParams:
    min_r_obj: float = 0.5
    min_points: int = 3
    box_margin_ratio: float = 0.05   # of the box's shorter side
    box_margin_min_px: float = 3.0
    merge_fragments: bool = True
    max_size_ratio: float = 1.3      # merged footprint vs class footprint
    min_points_small: int = 0        # point minimum for small classes;
                                     # 0 = off (min_points for all)
    small_max_footprint: float = 1.0  # [m] max(L, W) of a "small" class

    def __post_init__(self):
        if not 0 < self.min_r_obj <= 1:
            raise ValueError("min_r_obj must be in (0, 1]")
        if self.min_points < 1:
            raise ValueError("min_points must be >= 1")
        if self.box_margin_ratio < 0 or self.box_margin_min_px < 0:
            raise ValueError("box margins must be >= 0")
        if self.max_size_ratio <= 0:
            raise ValueError("max_size_ratio must be > 0")
        if self.min_points_small < 0:
            raise ValueError("min_points_small must be >= 0 (0 = off)")


@dataclass
class Match:
    """One detection with its LiDAR objects (primary first)."""

    det_index: int
    object_indices: List[int]
    r_obj: float
    r_box: float
    n_in: int
    fragments_merged: int = 0


@dataclass
class Association:
    matches: List[Match] = field(default_factory=list)
    unmatched_dets: List[int] = field(default_factory=list)
    unmatched_objects: List[int] = field(default_factory=list)
    n_in: Optional[np.ndarray] = None       # (objects, dets)
    n_visible: Optional[np.ndarray] = None  # (objects,)


def enlarged_boxes(boxes, params):
    """(B, 4) xyxy boxes grown by the margin on every side."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    short = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    margin = np.maximum(short * params.box_margin_ratio,
                        params.box_margin_min_px)
    return boxes + np.stack([-margin, -margin, margin, margin], axis=1)


def count_in_boxes(uv, in_image, labels, n_objects, boxes):
    """Visible points per (object, box).

    Args:
        uv: (N, 2) pixels of all object points.
        in_image: (N,) bool, point is in front and inside the image.
        labels: (N,) object index of each point.
        n_objects: Number of objects.
        boxes: (B, 4) xyxy.

    Returns:
        (n_in (n_objects, B) int, n_visible (n_objects,) int)
    """
    labels = np.asarray(labels, dtype=np.int64)
    visible = np.asarray(in_image, dtype=bool)
    n_visible = np.bincount(labels[visible], minlength=n_objects)
    n_in = np.zeros((n_objects, len(boxes)), dtype=np.int64)
    if not visible.any() or not len(boxes):
        return n_in, n_visible
    u, v = uv[visible, 0][:, None], uv[visible, 1][:, None]
    inside = ((u >= boxes[:, 0]) & (u <= boxes[:, 2])
              & (v >= boxes[:, 1]) & (v <= boxes[:, 3]))   # (Nv, B)
    vis_labels = labels[visible]
    for b in range(len(boxes)):
        n_in[:, b] = np.bincount(vis_labels[inside[:, b]],
                                 minlength=n_objects)
    return n_in, n_visible


def ratios(n_in, n_visible):
    """(r_obj, r_box) matrices; 0 where undefined."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r_obj = np.where(n_visible[:, None] > 0,
                         n_in / np.maximum(n_visible[:, None], 1), 0.0)
        box_total = n_in.sum(axis=0, keepdims=True)
        r_box = np.where(box_total > 0, n_in / np.maximum(box_total, 1), 0.0)
    return r_obj, r_box


def _footprint_ok(world_xy, class_size, ratio):
    """Merged points' horizontal extent fits the class footprint * ratio.

    The extent is measured along the points' principal axes, so a yawed
    object is not penalised.
    """
    if class_size is None or len(world_xy) < 2:
        return True
    centered = world_xy - world_xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    extent = np.sort(proj.max(axis=0) - proj.min(axis=0))[::-1]
    length, width = sorted(class_size[:2], reverse=True)
    return extent[0] <= length * ratio and extent[1] <= max(width, length) * ratio


def min_points_per_box(class_names, class_sizes, params):
    """(B,) point minimum of each box's class."""
    out = np.full(len(class_names), params.min_points, dtype=np.int64)
    if params.min_points_small > 0:
        for b, name in enumerate(class_names):
            size = class_sizes.get(name)
            if size is not None and max(size[0], size[1]) \
                    <= params.small_max_footprint:
                out[b] = params.min_points_small
    return out


def associate(uv, in_image, labels, n_objects, boxes, class_names,
              object_world_xy, class_sizes: Dict[str, tuple], params=None):
    """Match LiDAR objects to detections.

    Args:
        uv, in_image, labels: per object point (see count_in_boxes).
        n_objects: Number of LiDAR objects.
        boxes: (B, 4) detection boxes (not enlarged).
        class_names: Detection class per box.
        object_world_xy: list of (n_i, 2) world xy per object, for the
            fragment merge checks.
        class_sizes: {class: (L, W, H)}; missing classes skip size checks.
        params: AssociationParams.

    Returns:
        Association.
    """
    params = params or AssociationParams()
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n_in, n_visible = count_in_boxes(
        uv, in_image, labels, n_objects, enlarged_boxes(boxes, params))
    r_obj, r_box = ratios(n_in, n_visible)
    min_points = min_points_per_box(class_names, class_sizes, params)
    candidate = (r_obj >= params.min_r_obj) & (n_in >= min_points[None, :])

    result = Association(n_in=n_in, n_visible=n_visible)
    used_objects = set()
    matched_dets = set()
    if candidate.any():
        cost = np.where(candidate, 1.0 - r_obj * r_box, 10.0)
        rows, cols = linear_sum_assignment(cost)
        for o, b in zip(rows, cols):
            if not candidate[o, b]:
                continue
            result.matches.append(Match(int(b), [int(o)], float(r_obj[o, b]),
                                        float(r_box[o, b]), int(n_in[o, b])))
            used_objects.add(int(o))
            matched_dets.add(int(b))

    if params.merge_fragments:
        for match in result.matches:
            b = match.det_index
            size = class_sizes.get(class_names[b])
            primary = match.object_indices[0]
            merged_xy = object_world_xy[primary]
            others = [o for o in np.argsort(-r_obj[:, b])
                      if candidate[o, b] and int(o) not in used_objects]
            for o in others:
                o = int(o)
                frag_xy = object_world_xy[o]
                if size is not None:
                    # nearest-neighbour gap; a dense (n x m) distance matrix
                    # took ~35 ms per frame on the S1a gallery (2026-11-09)
                    gap = float(cKDTree(merged_xy).query(frag_xy, k=1)[0].min())
                    if gap > max(size[0], size[1]):
                        continue
                combined = np.vstack([merged_xy, frag_xy])
                if not _footprint_ok(combined, size, params.max_size_ratio):
                    continue
                merged_xy = combined
                match.object_indices.append(o)
                match.fragments_merged += 1
                match.n_in += int(n_in[o, b])
                used_objects.add(o)

    result.matches.sort(key=lambda m: m.det_index)
    result.unmatched_dets = [b for b in range(len(boxes))
                             if b not in matched_dets]
    result.unmatched_objects = [o for o in range(n_objects)
                                if o not in used_objects]
    return result
