"""Crane site geometry for fusion: crane front, monitoring zone, crane mask.

Source (system run): the same params_file the launch passes to the LiDAR
nodes (config/system/<dataset>.yaml), section
lidar_object_node.ros__parameters.crane, read with the risk path's own code
(lidar/crane_boundary.py):
    front     PlaneBoundary(face_point_x/y, face_normal_x/y); an object's
              front distance is the plane distance of its nearest point
              (PlaneBoundary.distance of that point), outward > 0
    mask      exclusion_boxes (zones_from_flat), exclusion_enabled; an
              object is crane structure when its world box centre is inside
              a box (lidar/object_motion.py rule, centre = bbox centre as
              the LiDAR node's estimate.center_method "bbox")
    moving    motion_source "tf": face and boxes hold while the crane frame
              (crane.frame_id, empty = the LiDAR frame) is at
              reference_pose [x, y, yaw_deg]; CraneMount.at(pose) moves
              them with the pose at the LiDAR stamp. "static": fixed.
Keys missing in the YAML take the lidar_object_node.py defaults (read from
that file with ast; it imports rclpy, so it is not imported here).

Monitoring zone (fusion only; the risk path has none): the size stays
config/fusion/zone.yaml definition_eval (out 0..55 m from the face, lateral
-15..15 m, + = left looking outward); only its origin is the front above, so
it moves with the crane. With the 1st dataset params (face (398.884, 0.052),
normal +x) this is exactly zone.yaml's world rectangle.

Standalone (no params file): Site.legacy() keeps the old fixed world values
of zone.yaml (rectangle, crane_front) and crane_mask.yaml (50 % point rule).
Those files hold 1st dataset values only.
"""

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from background import CONFIG, _yaml, load_crane_mask, load_zone
from crane_boundary import (
    CraneMount, PlaneBoundary, Pose2D, yaw_of_quaternion, zones_from_flat)

LIDAR_OBJECT_NODE = Path(__file__).resolve().parents[1] / "lidar" \
    / "lidar_object_node.py"
MOTION_SOURCES = ("static", "tf")


def lidar_node_defaults(path=LIDAR_OBJECT_NODE):
    """DEFAULT_FACE_POINT / _NORMAL / _EXCLUSION_BOXES of the LiDAR node."""
    wanted = {"DEFAULT_FACE_POINT", "DEFAULT_FACE_NORMAL",
              "DEFAULT_EXCLUSION_BOXES"}
    found = {}
    for node in ast.parse(Path(path).read_text(encoding="utf8")).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in wanted):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"{path}: {sorted(missing)} not found")
    return found


def zone_size(path=CONFIG / "zone.yaml"):
    """((out_min, out_max), (lat_min, lat_max)) from definition_eval."""
    d = _yaml(path)["definition_eval"]
    return tuple(map(float, d["x"])), tuple(map(float, d["y"]))


def crane_pose(reference_pose):
    """Pose2D (x, y, yaw) of a ReferencePose (world <- crane frame), as
    lidar_object_node.crane_pose."""
    x, y, _ = reference_pose.translation
    return Pose2D(float(x), float(y),
                  yaw_of_quaternion(reference_pose.rotation_xyzw))


@dataclass(frozen=True)
class FaceZone:
    """Rectangle in the crane-front frame: out = (p - point) . normal,
    lateral = (p - point) . left, left = normal turned +90 deg."""

    point_xy: Tuple[float, float]
    normal_xy: Tuple[float, float]
    out_range: Tuple[float, float]
    lateral_range: Tuple[float, float]

    def contains(self, xy):
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        n = np.asarray(self.normal_xy, dtype=np.float64)
        n = n / np.linalg.norm(n)
        left = np.array([-n[1], n[0]])
        d = xy - np.asarray(self.point_xy, dtype=np.float64)
        out, lat = d @ n, d @ left
        return ((out >= self.out_range[0]) & (out <= self.out_range[1])
                & (lat >= self.lateral_range[0])
                & (lat <= self.lateral_range[1]))


@dataclass(frozen=True)
class CenterExclusionMask:
    """Crane mask with the LiDAR / risk rule: the object's world box centre
    lies in one of the exclusion zones (ExclusionZone or
    MovedExclusionZone)."""

    zones: tuple = ()

    def is_crane(self, points_world):
        pts = np.asarray(points_world, dtype=np.float64)
        if not len(pts) or not self.zones:
            return False
        center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
        return any(zone.contains(center) for zone in self.zones)


@dataclass(frozen=True)
class SiteFrame:
    """Geometry valid for one LiDAR stamp."""

    zone: object            # .contains(xy) -> bool array
    crane_mask: object      # .is_crane(points_world) -> bool
    front: PlaneBoundary    # .distance(p, p) = outward distance of p


class Site:
    """Fixed geometry, or geometry that moves with the crane pose."""

    def __init__(self, front, zones, size=None, mount=None, crane_frame="",
                 source="", fixed=None):
        self.front = front
        self.zones = tuple(zones)
        self.size = size
        self.mount = mount
        self.crane_frame = crane_frame
        self.source = source
        self._fixed = fixed

    @property
    def moving(self):
        return self.mount is not None

    @classmethod
    def from_system_params(cls, path, zone_path=CONFIG / "zone.yaml",
                           node="lidar_object_node"):
        data = _yaml(path) or {}
        crane = (((data.get(node) or {}).get("ros__parameters") or {})
                 .get("crane") or {})
        defaults = lidar_node_defaults()
        point = (float(crane.get("face_point_x",
                                 defaults["DEFAULT_FACE_POINT"][0])),
                 float(crane.get("face_point_y",
                                 defaults["DEFAULT_FACE_POINT"][1])))
        normal = (float(crane.get("face_normal_x",
                                  defaults["DEFAULT_FACE_NORMAL"][0])),
                  float(crane.get("face_normal_y",
                                  defaults["DEFAULT_FACE_NORMAL"][1])))
        front = PlaneBoundary(point, normal)
        zones = (zones_from_flat(crane.get(
            "exclusion_boxes", defaults["DEFAULT_EXCLUSION_BOXES"]))
            if bool(crane.get("exclusion_enabled", True)) else [])
        source = str(crane.get("motion_source", "static"))
        if source not in MOTION_SOURCES:
            raise ValueError(f"crane.motion_source must be one of "
                             f"{MOTION_SOURCES}, got {source!r}")
        mount = None
        if source == "tf":
            ref = [float(v) for v in crane.get("reference_pose",
                                               [0.0, 0.0, 0.0])]
            if len(ref) != 3:
                raise ValueError("crane.reference_pose needs [x, y, yaw_deg]")
            mount = CraneMount(front, Pose2D(ref[0], ref[1],
                                             math.radians(ref[2])),
                               tuple(zones))
        return cls(front, zones, zone_size(zone_path), mount,
                   str(crane.get("frame_id", "")),
                   f"{path} ({node}.crane, motion_source {source})")

    @classmethod
    def legacy(cls, zone_path=CONFIG / "zone.yaml",
               mask_path=CONFIG / "crane_mask.yaml"):
        """Old fixed world values (1st dataset) for standalone runs."""
        data = _yaml(zone_path)["crane_front"]
        front = PlaneBoundary((float(data["x_world"]), 0.0),
                              (float(data["outward_sign"]), 0.0))
        fixed = SiteFrame(load_zone(zone_path), load_crane_mask(mask_path),
                          front)
        return cls(front, (), fixed=fixed,
                   source=f"{zone_path} + {mask_path} (fixed, 1st dataset)")

    def _frame(self, front, zones):
        return SiteFrame(FaceZone(tuple(front.point),
                                  tuple(front.normal()), *self.size),
                         CenterExclusionMask(tuple(zones)), front)

    def at(self, pose: Optional[Pose2D] = None):
        """SiteFrame for the crane pose (ignored unless moving)."""
        if self._fixed is not None:
            return self._fixed
        if self.mount is None:
            return self._frame(self.front, self.zones)
        if pose is None:
            raise ValueError("moving crane needs the crane pose")
        front, zones = self.mount.at(pose)
        return self._frame(front, zones)

    def at_pose(self, reference_pose):
        """SiteFrame for a world <- LiDAR ReferencePose (offline tools: the
        LiDAR is the crane frame; crane.frame_id is not looked up)."""
        return self.at(crane_pose(reference_pose) if self.moving else None)

    def describe(self):
        f = self.front.describe()
        text = (f"site from {self.source}: face {f['point_xy']} normal "
                f"{f['normal_xy']}")
        if self._fixed is None:
            text += (f", exclusion boxes {len(self.zones)}, zone out "
                     f"{self.size[0]} lateral {self.size[1]} m from the face")
        if self.mount is not None:
            text += (f", moves with {self.crane_frame or '<LiDAR frame>'} "
                     f"from reference {self.mount.describe()['reference_pose']}")
        return text
