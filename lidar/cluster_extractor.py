"""Object candidate extraction: which points belong to which object.

This module only answers "which points form one object". It knows nothing
about position, size or ROS; object_estimator.py computes those from any
group of point indices.

Any extractor implementing ObjectExtractor can be swapped in or run next to
EuclideanClusterExtractor, e.g. a future YOLO frustum extractor that selects
the points projecting inside each 2D detection and receives the detections
through ``context``.
"""

from dataclasses import dataclass
from typing import List, Protocol

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


class ObjectExtractor(Protocol):
    """Groups points into object candidates."""

    def extract(self, points, context=None) -> List[np.ndarray]:
        """Return one int64 index array into ``points`` per candidate.

        Args:
            points: (N, 3) XYZ array.
            context: Extra per-frame input (e.g. 2D detections). Extractors
                that need none ignore it.
        """
        ...


@dataclass(frozen=True)
class ClusterParams:
    """Euclidean clustering parameters (metres, point counts)."""

    tolerance: float = 0.6
    min_points: int = 5
    max_points: int = 3000

    def __post_init__(self):
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and > 0")
        if self.min_points < 1:
            raise ValueError("min_points must be >= 1")
        if self.max_points < self.min_points:
            raise ValueError("max_points must be >= min_points")


def label_components(points, tolerance):
    """Label connected components of the "closer than tolerance" graph.

    Args:
        points: (N, 3) finite array.
        tolerance: Link distance in metres.

    Returns:
        (N,) int array of component labels.
    """
    count = len(points)
    if count == 0:
        return np.empty(0, dtype=np.int32)

    pairs = cKDTree(points).query_pairs(tolerance, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
        shape=(count, count),
    )
    return connected_components(graph, directed=False)[1]


class EuclideanClusterExtractor:
    """Euclidean clustering: connected components within ``tolerance``."""

    def __init__(self, params=None):
        self.params = params or ClusterParams()

    def extract(self, points, context=None):
        """See ObjectExtractor. Non-finite points belong to no candidate.

        Clusters outside [min_points, max_points] are dropped. Candidates
        are ordered by their lowest point index, so the result is
        deterministic for a given input.
        """
        pts = np.asarray(points)
        if pts.size == 0:
            return []
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(
                f"Expected points shape (N, 3), got {pts.shape}"
            )

        valid = np.flatnonzero(np.isfinite(pts).all(axis=1))
        if not len(valid):
            return []

        labels = label_components(
            pts[valid].astype(np.float64), self.params.tolerance
        )
        counts = np.bincount(labels)
        keep = (
            (counts >= self.params.min_points)
            & (counts <= self.params.max_points)
        )

        # Group point positions by label in one sort instead of one
        # comparison per label. The stable sort keeps indices ascending.
        kept = np.flatnonzero(keep[labels])
        order = kept[np.argsort(labels[kept], kind="stable")]
        boundaries = np.cumsum(counts[keep])[:-1]
        groups = np.split(valid[order], boundaries) if len(order) else []
        groups.sort(key=lambda group: group[0])
        return [group.astype(np.int64) for group in groups]


# ---------------------------------------------------------------------------
# Optional: elevated-fragment merge (off by default)


@dataclass(frozen=True)
class FragmentMergeParams:
    """Merge a cluster floating above a ground-standing cluster into it.

    A fragment F joins body B (world coordinates, z up, ground at ground_z)
    only when ALL hold:
        F's lowest point >= ground_z + min_elevation_m (F does not touch
            the ground: roofs, booms; people, cones, crouching workers and
            anything else standing on the ground are never merged)
        F is not column-shaped (height >= 1.0 m and footprint <= 1.2 m:
            a person standing on a truck bed stays separate)
        B's lowest point < ground_z + body_max_bottom_m (B stands on the
            ground: a vehicle, not another floating part)
        points(F) <= max_ratio * points(B)
        >= min_inside of F's points lie in B's xy box widened by widen_m
        3D gap(F, B) <= max_gap_m
    One pass, largest clusters first, no chains. Candidate C3 of
    docs/report_step10_risk_dynamic_crane.md (tools/exp_split_merge.py
    metrics); not enabled anywhere by default.
    """

    min_elevation_m: float = 1.5
    body_max_bottom_m: float = 0.5
    max_ratio: float = 0.5
    min_inside: float = 0.75
    widen_m: float = 0.3
    max_gap_m: float = 1.2
    ground_z: float = 0.0

    def __post_init__(self):
        for name in ("min_elevation_m", "body_max_bottom_m", "max_ratio",
                     "min_inside", "widen_m", "max_gap_m", "ground_z"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for name in ("min_elevation_m", "body_max_bottom_m", "max_ratio",
                     "widen_m", "max_gap_m"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if not 0 <= self.min_inside <= 1:
            raise ValueError("min_inside must be in [0, 1]")


def _column_shaped(world):
    lo, hi = world.min(axis=0), world.max(axis=0)
    return hi[2] - lo[2] >= 1.0 and max(hi[:2] - lo[:2]) <= 1.2


def merge_elevated_fragments(groups, world, params=None):
    """Returns (groups, merged count). world: (N, 3) world points of the
    same indexing as the groups. Order: by lowest point index, as the
    extractor."""
    p = params or FragmentMergeParams()
    if len(groups) < 2:
        return list(groups), 0
    world = np.asarray(world, dtype=np.float64)
    order = sorted(range(len(groups)), key=lambda i: -len(groups[i]))
    lows = {i: world[groups[i], 2].min() - p.ground_z for i in order}
    roots, parent, trees = [], {}, {}
    for i in order:
        pts = world[groups[i]]
        target = None
        if lows[i] >= p.min_elevation_m and not _column_shaped(pts):
            best = 0.0
            for k in roots:
                body = world[groups[k]]
                if (lows[k] >= p.body_max_bottom_m
                        or len(pts) > p.max_ratio * len(body)):
                    continue
                lo = body[:, :2].min(axis=0) - p.widen_m
                hi = body[:, :2].max(axis=0) + p.widen_m
                inside = float(np.all((pts[:, :2] >= lo)
                                      & (pts[:, :2] <= hi), axis=1).mean())
                if inside < p.min_inside or inside <= best:
                    continue
                if k not in trees:
                    trees[k] = cKDTree(body)
                if trees[k].query(pts, k=1)[0].min() > p.max_gap_m:
                    continue
                target, best = k, inside
        if target is None:
            roots.append(i)
        else:
            parent[i] = target
    merged = {r: [groups[r]] for r in roots}
    for i, k in parent.items():
        merged[k].append(groups[i])
    out = [np.sort(np.concatenate(merged[r])).astype(np.int64)
           for r in roots]
    out.sort(key=lambda g: g[0])
    return out, len(parent)
