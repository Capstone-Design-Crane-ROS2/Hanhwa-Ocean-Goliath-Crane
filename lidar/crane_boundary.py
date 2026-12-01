"""Crane collision boundary models (ROS-free).

A boundary answers two questions for an object's world box:
    distance(bbox_min, bbox_max)  signed horizontal distance from the
                                  boundary to the nearest box point, > 0
                                  outside (free side), <= 0 touching or
                                  inside the boundary
    normal(bbox_min, bbox_max)    unit horizontal vector pointing away from
                                  the boundary at that nearest point; the
                                  closing speed is -normal . v_relative

Only PlaneBoundary exists now: the crane contact face as a vertical plane of
unlimited width, the only crane geometry in the dataset (gt.json eval_frame:
x_eval = world_x - ox is the distance out from the face). This is a first
approach-risk indicator, not a collision prediction: the real crane outline,
its height and its motion are unknown.

Extension points:
    - Another outline (2D polygon, 3D box) implements the same two methods
      and describe(); object_motion.py only uses this interface.
    - Crane motion: CraneState.velocity_xy is subtracted from the object
      velocity (relative velocity). Static (zero) by default.

Moving crane (CraneMount, CraneMotionEstimator):
    The sensor is mounted on the crane, so the sensor TF (world <- sensor at
    the scan stamp) is the crane pose. The face plane and the exclusion
    boxes are given in world coordinates for one reference sensor pose
    (where the dataset config measured them, e.g. 2nd dataset: sensor at
    x 154.0, face at x 156.0). CraneMount.at(pose) moves them rigidly with
    the sensor's horizontal pose (x, y, yaw). Object boxes are already in
    the world frame through the same TF, so object velocities are ground
    velocities; the crane velocity comes from the sensor poses over a short
    window (CraneMotionEstimator) and the TTC uses the relative velocity.
"""

import math

from dataclasses import dataclass

import numpy as np


def box_corners_xy(bbox_min, bbox_max):
    """4 horizontal corners of an axis-aligned world box, (4, 2)."""
    x0, y0 = float(bbox_min[0]), float(bbox_min[1])
    x1, y1 = float(bbox_max[0]), float(bbox_max[1])
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


@dataclass(frozen=True)
class PlaneBoundary:
    """Vertical plane through point_xy with outward normal normal_xy.

    Outward = away from the crane, toward where objects come from. The
    plane has no width limit: an object far to the side still counts.
    """

    point_xy: tuple = (398.884, 0.052)
    normal_xy: tuple = (1.0, 0.0)

    def __post_init__(self):
        p = np.asarray(self.point_xy, dtype=np.float64)
        n = np.asarray(self.normal_xy, dtype=np.float64)
        if p.shape != (2,) or n.shape != (2,):
            raise ValueError("point_xy and normal_xy need 2 values")
        if not (np.isfinite(p).all() and np.isfinite(n).all()):
            raise ValueError("boundary values must be finite")
        length = np.linalg.norm(n)
        if length < 1e-9:
            raise ValueError("normal_xy must not be zero")
        object.__setattr__(self, "_p", p)
        object.__setattr__(self, "_n", n / length)

    def distance(self, bbox_min, bbox_max):
        offsets = (box_corners_xy(bbox_min, bbox_max) - self._p) @ self._n
        return float(offsets.min())

    def normal(self, bbox_min=None, bbox_max=None):
        return self._n.copy()

    @property
    def point(self):
        return self._p.copy()

    def describe(self):
        return {
            "type": "plane",
            "point_xy": np.round(self._p, 3).tolist(),
            "normal_xy": np.round(self._n, 6).tolist(),
            "width": "unlimited",
        }


@dataclass(frozen=True)
class CraneState:
    """Crane motion in the reference frame. Static unless a source exists.

    known=False: the crane velocity could not be estimated (start of a
    moving-crane bag, TF gap); then no TTC is computed (velocity_unknown).
    """

    velocity_xy: tuple = (0.0, 0.0)
    known: bool = True

    def __post_init__(self):
        v = np.asarray(self.velocity_xy, dtype=np.float64)
        if v.shape != (2,) or not np.isfinite(v).all():
            raise ValueError("velocity_xy needs 2 finite values")
        object.__setattr__(self, "_v", v)

    @property
    def velocity(self):
        return self._v.copy()

    @property
    def static(self):
        return self.known and not np.any(self._v)


@dataclass(frozen=True)
class ExclusionZone:
    """World axis-aligned box. Objects whose center is inside are excluded
    from boundary risk (e.g. the crane's own structure seen by the LiDAR)."""

    box_min: tuple
    box_max: tuple

    def __post_init__(self):
        lo = np.asarray(self.box_min, dtype=np.float64)
        hi = np.asarray(self.box_max, dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,):
            raise ValueError("exclusion box needs 3 + 3 values")
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("exclusion box must be finite")
        if np.any(lo > hi):
            raise ValueError("exclusion box min must be <= max")
        object.__setattr__(self, "_lo", lo)
        object.__setattr__(self, "_hi", hi)

    def contains(self, point):
        p = np.asarray(point, dtype=np.float64)
        return bool(np.all(p >= self._lo) and np.all(p <= self._hi))

    def describe(self):
        return {"min": np.round(self._lo, 3).tolist(),
                "max": np.round(self._hi, 3).tolist()}


def zones_from_flat(values):
    """[x0, y0, z0, x1, y1, z1, ...] -> list of ExclusionZone."""
    values = [float(v) for v in values]
    if len(values) % 6:
        raise ValueError("exclusion boxes need 6 values each")
    return [ExclusionZone(tuple(values[k:k + 3]), tuple(values[k + 3:k + 6]))
            for k in range(0, len(values), 6)]


# ---------------------------------------------------------------------------
# Moving crane


def yaw_of_quaternion(q_xyzw):
    """Heading (rad) of the rotated x axis projected on the ground."""
    x, y, z, w = (float(v) for v in q_xyzw)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass(frozen=True)
class Pose2D:
    """Horizontal pose (world <- crane): position x, y and yaw (rad)."""

    x: float
    y: float
    yaw: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x, self.y, self.yaw)):
            raise ValueError("pose must be finite")

    @property
    def rotation(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    @property
    def position(self):
        return np.array([self.x, self.y], dtype=np.float64)


def _relative(pose, reference):
    """(R, t) mapping reference-pose world xy to pose world xy."""
    rot = pose.rotation @ reference.rotation.T
    return rot, pose.position - rot @ reference.position


@dataclass(frozen=True)
class MovedExclusionZone:
    """ExclusionZone carried rigidly from the reference pose to pose."""

    zone: ExclusionZone
    reference: Pose2D
    pose: Pose2D

    def __post_init__(self):
        rot, shift = _relative(self.pose, self.reference)
        object.__setattr__(self, "_rot", rot)
        object.__setattr__(self, "_shift", shift)

    def contains(self, point):
        p = np.asarray(point, dtype=np.float64)
        xy = self._rot.T @ (p[:2] - self._shift)   # back to the reference
        return self.zone.contains((xy[0], xy[1], p[2]))

    def describe(self):
        """World axis-aligned box around the moved zone (exact while the
        yaw does not change, as on a rail crane)."""
        lo, hi = self.zone._lo, self.zone._hi
        corners = box_corners_xy(lo, hi) @ self._rot.T + self._shift
        out = {"min": np.round([*corners.min(axis=0), lo[2]], 3).tolist(),
               "max": np.round([*corners.max(axis=0), hi[2]], 3).tolist()}
        yaw = math.degrees(self.pose.yaw - self.reference.yaw)
        yaw = (yaw + 180.0) % 360.0 - 180.0
        if abs(yaw) > 1e-6:
            out["yaw_deg"] = round(yaw, 3)
        return out


@dataclass(frozen=True)
class CraneMount:
    """Face plane and exclusion zones that move with the crane.

    boundary / zones are world values valid while the crane (sensor) is at
    reference; at(pose) returns them for another pose.
    """

    boundary: PlaneBoundary
    reference: Pose2D
    zones: tuple = ()

    def at(self, pose):
        rot, shift = _relative(pose, self.reference)
        plane = PlaneBoundary(tuple(rot @ self.boundary.point + shift),
                              tuple(rot @ self.boundary.normal()))
        zones = [MovedExclusionZone(zone, self.reference, pose)
                 for zone in self.zones]
        return plane, zones

    def describe(self):
        return {"reference_pose": [round(self.reference.x, 3),
                                   round(self.reference.y, 3),
                                   round(math.degrees(self.reference.yaw),
                                         3)],
                "boundary_at_reference": self.boundary.describe()}


@dataclass(frozen=True)
class CraneMotionParams:
    """Crane velocity from successive sensor poses (seconds, m/s)."""

    window_s: float = 0.5     # least-squares window of poses
    min_span_s: float = 0.05  # need at least this time span for a velocity
    max_gap_s: float = 1.0    # pose gap / stamp going back: start over
    max_speed: float = 3.0    # faster pose change: outlier, start over
    still_speed: float = 0.02  # below this the crane counts as static

    def __post_init__(self):
        for name in ("window_s", "min_span_s", "max_gap_s", "max_speed",
                     "still_speed"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.min_span_s > self.window_s:
            raise ValueError("min_span_s must be <= window_s")


class CraneMotionEstimator:
    """Crane velocity (world xy) from the sensor pose at each scan stamp.

    Least-squares slope of x(t), y(t) over the last window_s. Unknown
    (CraneState known=False) until the samples span min_span_s, and again
    after a gap, a backwards stamp or a pose jump faster than max_speed
    (all start a new window: one bad TF sample cannot set the velocity).
    """

    def __init__(self, params=None):
        self.params = params or CraneMotionParams()
        self.samples = []        # (stamp_ns, x, y)
        self.resets = 0
        self.outliers = 0

    def reset(self):
        self.samples = []

    def update(self, stamp_ns, pose):
        p = self.params
        if self.samples:
            last_t, last_x, last_y = self.samples[-1]
            dt = (stamp_ns - last_t) * 1e-9
            if dt == 0:
                return self.state()
            jump = math.hypot(pose.x - last_x, pose.y - last_y)
            if dt < 0 or dt > p.max_gap_s:
                self.resets += 1
                self.samples = []
            elif jump > p.max_speed * dt + 0.01:
                self.outliers += 1
                self.samples = []
        self.samples.append((int(stamp_ns), float(pose.x), float(pose.y)))
        horizon = stamp_ns - int(p.window_s * 1e9)
        self.samples = [s for s in self.samples if s[0] >= horizon]
        return self.state()

    def state(self):
        p = self.params
        if len(self.samples) < 2:
            return CraneState(known=False)
        a = np.asarray(self.samples, dtype=np.float64)
        t = (a[:, 0] - a[0, 0]) * 1e-9
        if t[-1] - t[0] < p.min_span_s:
            return CraneState(known=False)
        tc = t - t.mean()
        v = (tc @ (a[:, 1:] - a[:, 1:].mean(axis=0))) / (tc @ tc)
        if np.linalg.norm(v) < p.still_speed:
            v = np.zeros(2)
        return CraneState(tuple(v))
