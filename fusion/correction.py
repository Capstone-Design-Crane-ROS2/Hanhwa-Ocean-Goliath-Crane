"""Class-size centre correction and nearest-face distance (no ROS, NumPy).

LiDAR sees only the faces turned toward the sensor, so the centre of the
measured points lies too close to the sensor. The detected class's size
(L along the object's heading, W across, H) fixes this per object axis:

    heading  L-shape fit: the rectangle orientation whose edges the visible
             points lie closest to (closeness criterion, 1 deg steps); the
             axis whose visible extent best matches L (relative error) is L.
    per axis (L axis with L, W axis with W):
             visible extent >= full_extent_ratio * dimension -> fully seen,
             centre = middle of the visible extent;
             otherwise only the near side is seen, centre = the visible end
             nearer the sensor + dimension / 2, away from the sensor.
    no heading (too few points): along the sensor ray,
             centre = closest point + max((L + W) / 2, observed depth) / 2.

History (validation, 2026-11-08): moving the centre along the ray by half
the class depth over-corrected L-shaped views of yawed vehicles, whose two
visible faces already span the object (truck 0.11 -> 0.41 m in x); a PCA
heading picked the diagonal of such views.

Small classes (max(L, W) <= min_correct_footprint) are not corrected: for
people the LiDAR points lie inside the GT box rather than on its faces, and
the raw centre was already within 0.04 m (validation); moving it by half the
box depth made it worse.

Shift cap (off by default, CorrectionParams.max_shift_m / max_shift_ratio):
the horizontal move raw -> corrected is limited to the smaller of an absolute
limit and a share of the observed footprint diagonal. A class size much
larger than what is seen (telehandler L = 11 m incl. its boom) otherwise
pushes the centre several metres away from the sensor.

All coordinates are world (z up, ground at z = 0).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

DEFAULT_SIZES = Path(__file__).resolve().parents[1] / "config" / "fusion" \
    / "class_sizes.yaml"


def load_class_sizes(path=DEFAULT_SIZES):
    """{class: (L, W, H)} and {class: full entry} from class_sizes.yaml."""
    import yaml
    with open(path, encoding="utf8") as handle:
        data = yaml.safe_load(handle)
    if data.get("schema") != "fusion-class-sizes-v1":
        raise ValueError(f"Unexpected schema in {path}")
    sizes = {name: tuple(float(v) for v in entry["size"])
             for name, entry in data["classes"].items()}
    return sizes, data["classes"]


@dataclass(frozen=True)
class CorrectionParams:
    near_percentile: float = 0.0       # 0 = closest point (clusters are
                                       # already outlier-free)
    min_points_heading: int = 10
    angle_step_deg: float = 1.0
    min_correct_footprint: float = 1.0  # classes with max(L, W) <= this
                                        # are not corrected
    full_extent_ratio: float = 0.7      # visible / class extent counted as
                                        # fully seen on that axis
    max_extent_excess: float = 0.15     # visible extent may exceed the class
                                        # dimension by this share
    closeness_d0: float = 0.01          # [m] distance floor of the score
    max_shift_m: float = 0.0            # [m] cap on shift_m; 0 = off
    max_shift_ratio: float = 0.0        # cap as a share of the observed
                                        # footprint diagonal; 0 = off

    def __post_init__(self):
        if self.max_shift_m < 0 or self.max_shift_ratio < 0:
            raise ValueError("shift caps must be >= 0 (0 = off)")


@dataclass
class Correction:
    center_raw: np.ndarray            # measured box centre (world)
    center_corrected: np.ndarray
    method: str        # "lshape" / "no_heading" / "small_skip" / "none"
    shift_m: float                    # horizontal move raw -> corrected
    expected_depth: Optional[float]
    observed_depth: float
    heading_deg: Optional[float]      # direction of the class L axis
    alternatives: Dict[str, dict] = field(default_factory=dict)
    capped: bool = False              # shift limited by the shift cap


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def lshape_heading(xy, size, params):
    """Unit vector of the object's L axis, or None.

    Closeness-criterion rectangle fit over angles in [0, 90), restricted to
    plausible orientations: for an assignment of the two rectangle axes to
    (L, W), neither visible extent may exceed its class dimension by more
    than max_extent_excess. At 50 m (about 140 points) the unconstrained fit
    picked a wrong heading in half of the frames (validation, 2026-11-08).
    Among the plausible assignments the one with the smallest relative
    mismatch |extent - dim| / dim is used. None if nothing is plausible.
    """
    if len(xy) < params.min_points_heading:
        return None
    centered = xy - xy.mean(axis=0)
    angles = np.radians(np.arange(0.0, 90.0, params.angle_step_deg))
    a = np.stack([np.cos(angles), np.sin(angles)], axis=1)      # (A, 2)
    b = np.stack([-np.sin(angles), np.cos(angles)], axis=1)
    pa, pb = centered @ a.T, centered @ b.T                     # (N, A)
    ea = pa.max(axis=0) - pa.min(axis=0)
    eb = pb.max(axis=0) - pb.min(axis=0)
    length, width = size[0], size[1]
    limit = 1.0 + params.max_extent_excess
    keep_ok = (ea <= length * limit) & (eb <= width * limit)
    swap_ok = (ea <= width * limit) & (eb <= length * limit)
    plausible = keep_ok | swap_ok
    if not plausible.any():
        return None
    # Closeness criterion (Zhang et al., 2017, "Efficient L-shape fitting
    # for vehicle detection using laser scanners"): points should lie close
    # to an edge of the rectangle. Minimum area was too weak at 50 m
    # (wrong heading 5.49 m^2 vs true 5.69 m^2).
    d1 = np.minimum(pa - pa.min(axis=0), pa.max(axis=0) - pa)
    d2 = np.minimum(pb - pb.min(axis=0), pb.max(axis=0) - pb)
    score = (1.0 / np.maximum(np.minimum(d1, d2), params.closeness_d0)).sum(axis=0)
    k = int(np.argmax(np.where(plausible, score, -np.inf)))
    keep = abs(ea[k] - length) / length + abs(eb[k] - width) / width
    swap = abs(ea[k] - width) / width + abs(eb[k] - length) / length
    if not keep_ok[k]:
        return b[k]
    if not swap_ok[k]:
        return a[k]
    return a[k] if keep <= swap else b[k]


def rectangle_depth(size, long_axis, ray):
    """Extent of an L x W rectangle (L along long_axis) along the ray."""
    cos = abs(float(long_axis @ ray))
    sin = np.sqrt(max(0.0, 1.0 - cos * cos))
    return size[0] * cos + size[1] * sin


def fit_rectangle_center(xy, sensor_xy, long_axis, size, full_ratio):
    """Centre (x, y) of an L x W rectangle (L along long_axis) fitted to the
    visible points, axis by axis (see module docstring)."""
    short_axis = np.array([-long_axis[1], long_axis[0]])
    center = np.zeros(2)
    for axis, dim in ((long_axis, size[0]), (short_axis, size[1])):
        proj = xy @ axis
        lo, hi = float(proj.min()), float(proj.max())
        if hi - lo >= full_ratio * dim:
            c = (lo + hi) / 2.0
        elif float(sensor_xy @ axis) <= (lo + hi) / 2.0:
            c = lo + dim / 2.0          # sensor on the low side
        else:
            c = hi - dim / 2.0
        center += c * axis
    return center


def shift_limit(xy, params):
    """Largest allowed horizontal shift [m] for these points, or None."""
    limits = []
    if params.max_shift_m > 0:
        limits.append(params.max_shift_m)
    if params.max_shift_ratio > 0:
        extent = xy.max(axis=0) - xy.min(axis=0)
        limits.append(params.max_shift_ratio * float(np.hypot(*extent)))
    return min(limits) if limits else None


def cap_shift(center_raw, corrected, limit):
    """(corrected, capped): horizontal move scaled down to `limit`."""
    move = corrected[:2] - center_raw[:2]
    norm = float(np.linalg.norm(move))
    if limit is None or norm <= limit:
        return corrected, False
    out = corrected.copy()
    out[:2] = center_raw[:2] + move * (limit / norm)
    return out, True


def aabb_depth(size_xy, ray):
    """Depth of a world axis-aligned rectangle (x, y extents) along the ray."""
    return size_xy[0] * abs(ray[0]) + size_xy[1] * abs(ray[1])


def correct_center(points_world, sensor_world, size, params=None,
                   aabb_reference=None):
    """Front-face corrected centre.

    Args:
        points_world: (N, 3) object points.
        sensor_world: (3,) LiDAR origin in world.
        size: (L, W, H) of the class, or None (no correction).
        aabb_reference: optional world-AABB (x, y) extents; when given, the
            result also holds the AABB-based centre under alternatives
            (used for the telehandler catalog value).

    Returns:
        Correction.
    """
    params = params or CorrectionParams()
    pts = np.asarray(points_world, dtype=np.float64)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center_raw = (lo + hi) / 2.0
    sensor_xy = np.asarray(sensor_world, dtype=np.float64)[:2]
    xy = pts[:, :2]

    ray = _unit(xy.mean(axis=0) - sensor_xy)
    normal = np.array([-ray[1], ray[0]])
    along = (xy - sensor_xy) @ ray
    near = float(np.percentile(along, params.near_percentile))
    far = float(np.percentile(along, 100.0 - params.near_percentile))
    observed = far - near
    lateral = float((center_raw[:2] - sensor_xy) @ normal)

    if size is None:
        return Correction(center_raw, center_raw.copy(), "none", 0.0, None,
                          observed, None)
    if max(size[0], size[1]) <= params.min_correct_footprint:
        return Correction(center_raw, center_raw.copy(), "small_skip", 0.0,
                          None, observed, None)

    def with_z(xy_c):
        z = lo[2] + size[2] / 2.0 if len(size) > 2 else center_raw[2]
        return np.array([xy_c[0], xy_c[1], z])

    axis = lshape_heading(xy, size, params)
    if axis is None:
        depth, heading, method = (size[0] + size[1]) / 2.0, None, "no_heading"
        corrected = with_z(sensor_xy + ray * (near + max(depth, observed) / 2.0)
                           + normal * lateral)
    else:
        depth = rectangle_depth(size, axis, ray)
        heading = float(np.degrees(np.arctan2(axis[1], axis[0])))
        method = "lshape"
        corrected = with_z(fit_rectangle_center(
            xy, sensor_xy, axis, size, params.full_extent_ratio))

    corrected, capped = cap_shift(center_raw, corrected,
                                  shift_limit(xy, params))
    result = Correction(
        center_raw=center_raw,
        center_corrected=corrected,
        method=method,
        shift_m=float(np.linalg.norm(corrected[:2] - center_raw[:2])),
        expected_depth=float(depth),
        observed_depth=observed,
        heading_deg=heading,
        capped=capped,
    )
    if aabb_reference is not None:
        # World axis-aligned rectangle with the catalog extents.
        alt = with_z(fit_rectangle_center(
            xy, sensor_xy, np.array([1.0, 0.0]),
            (aabb_reference[0], aabb_reference[1]), params.full_extent_ratio))
        result.alternatives["catalog_aabb"] = {
            "center_corrected": alt,
            "expected_depth": float(aabb_depth(aabb_reference, ray)),
            "shift_m": float(np.linalg.norm(alt[:2] - center_raw[:2])),
        }
    return result


def nearest_point(points_world, sensor_world):
    """(point, horizontal distance) of the point closest to the sensor."""
    pts = np.asarray(points_world, dtype=np.float64)
    d = np.linalg.norm(pts[:, :2] - np.asarray(sensor_world)[:2], axis=1)
    k = int(np.argmin(d))
    return pts[k], float(d[k])
