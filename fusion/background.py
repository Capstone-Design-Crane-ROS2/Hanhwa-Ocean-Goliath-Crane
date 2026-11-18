"""Filters for LiDAR-only objects (no ROS, NumPy).

Phase 1: crane self-structure mask and the monitoring zone. Both are world
axis-aligned boxes/rectangles read from config/fusion/*.yaml, so no GT or
eval-frame conversion happens at run time. (Phase 2 adds a background map.)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "config" / "fusion"


@dataclass(frozen=True)
class Zone:
    """World rectangle; a point is inside when x0 <= x <= x1, y0 <= y <= y1."""

    x: Tuple[float, float]
    y: Tuple[float, float]

    def contains(self, xy):
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        return ((xy[:, 0] >= self.x[0]) & (xy[:, 0] <= self.x[1])
                & (xy[:, 1] >= self.y[0]) & (xy[:, 1] <= self.y[1]))


@dataclass(frozen=True)
class CraneMask:
    """World boxes of the crane's own structure."""

    boxes: List[Tuple[np.ndarray, np.ndarray]]
    min_inside_ratio: float = 0.5

    def inside_ratio(self, points_world):
        pts = np.asarray(points_world, dtype=np.float64)
        if not len(pts) or not self.boxes:
            return 0.0
        inside = np.zeros(len(pts), dtype=bool)
        for lo, hi in self.boxes:
            inside |= ((pts >= lo) & (pts <= hi)).all(axis=1)
        return float(inside.mean())

    def is_crane(self, points_world):
        return self.inside_ratio(points_world) >= self.min_inside_ratio


def _yaml(path):
    import yaml
    with open(path, encoding="utf8") as handle:
        return yaml.safe_load(handle)


def load_zone(path=CONFIG / "zone.yaml"):
    data = _yaml(path)
    if data.get("schema") != "fusion-zone-v1" or data.get("frame") != "world":
        raise ValueError(f"Unexpected zone config: {path}")
    return Zone(tuple(map(float, data["x"])), tuple(map(float, data["y"])))


def load_crane_mask(path=CONFIG / "crane_mask.yaml"):
    data = _yaml(path)
    if data.get("schema") != "fusion-crane-mask-v1" or data.get("frame") != "world":
        raise ValueError(f"Unexpected crane mask config: {path}")
    boxes = [(np.array(b["min"], float), np.array(b["max"], float))
             for b in data["boxes"]]
    return CraneMask(boxes, float(data.get("min_inside_ratio", 0.5)))


def load_crane_front(path=CONFIG / "zone.yaml"):
    """(world x of the crane front plane, outward sign) for distances."""
    data = _yaml(path)["crane_front"]
    return float(data["x_world"]), float(data["outward_sign"])
