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


# ---------------------------------------------------------------------------
# Person-shaped corrections (on by default in the object node): a body
# split vertically into two clusters is rejoined, and a cluster of several
# adjacent people is split. Both act only on person-shaped geometry, so
# vehicles, cones and other objects are left as Euclidean clustering made
# them. Evidence: docs/results/step15_person_clusters/.


@dataclass(frozen=True)
class VerticalRejoinParams:
    """Rejoin an upper cluster U into a lower cluster L of the same body.

    U joins L (world coordinates, z up, ground at ground_z) only when ALL
    hold:
        L stands on the ground (lowest point <= ground_z + bottom_max_m)
        U is above L (U's lowest point > L's lowest point)
        vertical gap U.bottom - L.top in [min_gap_m, max_gap_m]
            (real bodies come apart at a 0.55-0.65 m scan-line gap, just
            above the 0.6 m Euclidean tolerance)
        >= min_inside of U's points lie in L's xy box widened by widen_m
        the union is person-shaped: height <= union_max_height_m and
            longer xy side <= union_max_side_m
    Smallest gap first, one U per L, no chains.
    """

    bottom_max_m: float = 0.5
    min_gap_m: float = -0.2
    max_gap_m: float = 0.9
    widen_m: float = 0.2
    min_inside: float = 0.8
    union_max_height_m: float = 2.2
    union_max_side_m: float = 0.9
    ground_z: float = 0.0

    def __post_init__(self):
        for name in ("bottom_max_m", "min_gap_m", "max_gap_m", "widen_m",
                     "min_inside", "union_max_height_m", "union_max_side_m",
                     "ground_z"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.max_gap_m < self.min_gap_m:
            raise ValueError("max_gap_m must be >= min_gap_m")
        if not 0 <= self.min_inside <= 1:
            raise ValueError("min_inside must be in [0, 1]")


def rejoin_vertical_fragments(groups, world, params=None):
    """Returns (groups, rejoined count); see VerticalRejoinParams."""
    p = params or VerticalRejoinParams()
    if len(groups) < 2:
        return list(groups), 0
    world = np.asarray(world, dtype=np.float64)
    boxes = [(world[g].min(axis=0), world[g].max(axis=0)) for g in groups]
    candidates = []
    for a, (alo, ahi) in enumerate(boxes):
        if alo[2] - p.ground_z > p.bottom_max_m:
            continue
        for b, (blo, bhi) in enumerate(boxes):
            if a == b or blo[2] <= alo[2]:
                continue
            gap = blo[2] - ahi[2]
            if not p.min_gap_m <= gap <= p.max_gap_m:
                continue
            ulo, uhi = np.minimum(alo, blo), np.maximum(ahi, bhi)
            if (uhi[2] - ulo[2] > p.union_max_height_m
                    or max(uhi[:2] - ulo[:2]) > p.union_max_side_m):
                continue
            up = world[groups[b], :2]
            inside = np.all((up >= alo[:2] - p.widen_m)
                            & (up <= ahi[:2] + p.widen_m), axis=1).mean()
            if inside >= p.min_inside:
                candidates.append((gap, a, b))
    used, pairs = set(), []
    for _, a, b in sorted(candidates):
        if a in used or b in used:
            continue
        used.update((a, b))
        pairs.append((a, b))
    if not pairs:
        return list(groups), 0
    absorbed = {b for _, b in pairs}
    joined = {a: np.sort(np.concatenate([groups[a], groups[b]]))
              for a, b in pairs}
    out = [joined.get(i, g).astype(np.int64)
           for i, g in enumerate(groups) if i not in absorbed]
    out.sort(key=lambda g: g[0])
    return out, len(pairs)


@dataclass(frozen=True)
class PersonSplitParams:
    """Split a cluster of several adjacent people into one per person.

    Adjacent people (~0.3 m apart) link through legs, hands and shoulders
    at the 0.6 m tolerance, but their upper bodies stay apart. A cluster C
    (world coordinates, z up, ground at ground_z) is split only when ALL
    hold, otherwise it is kept unchanged:
        C is person-height: lowest point <= ground_z + bottom_max_m,
            min_height_m <= height <= max_height_m, and wide: longer xy
            side >= min_side_m
        its upper band [band_low_m, band_high_m] above ground has >= 2 xy
            components (link sub_tolerance_m, >= min_peak_points points,
            centres >= min_separation_m apart; closer ones are fused)
        assigning every point to the nearest component centre (xy) leaves
            <= max_residual of the points farther than assign_radius_m
        EVERY part is person-like: longer xy side <= part_max_side_m,
            height >= part_min_height_m, lowest point <= bottom_max_m,
            >= min_points points, and its top part_top_window_m is
            narrower than part_max_top_width_m (head / shoulders; flat
            tops such as racks and shelves fail)
    A vehicle, a person next to a vehicle or cone, a person with a cart and
    similar mixed clusters fail a part check and stay merged.
    """

    bottom_max_m: float = 0.5
    min_height_m: float = 1.2
    max_height_m: float = 2.3
    min_side_m: float = 0.9
    band_low_m: float = 1.0
    band_high_m: float = 1.8
    sub_tolerance_m: float = 0.3
    min_peak_points: int = 3
    min_separation_m: float = 0.35
    assign_radius_m: float = 0.6
    max_residual: float = 0.1
    part_max_side_m: float = 0.9
    part_min_height_m: float = 1.0
    part_max_top_width_m: float = 0.55
    part_top_window_m: float = 0.4
    min_points: int = 5
    ground_z: float = 0.0

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("sub_tolerance_m", "assign_radius_m",
                     "part_max_side_m", "part_max_top_width_m",
                     "part_top_window_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.band_high_m <= self.band_low_m:
            raise ValueError("band_high_m must be > band_low_m")
        if self.max_height_m < self.min_height_m:
            raise ValueError("max_height_m must be >= min_height_m")
        if not 0 <= self.max_residual <= 1:
            raise ValueError("max_residual must be in [0, 1]")
        if self.min_peak_points < 1 or self.min_points < 1:
            raise ValueError("point counts must be >= 1")


def _person_parts(w, g, p):
    """Index arrays of the person parts of one cluster, or None."""
    lo, hi = w.min(axis=0), w.max(axis=0)
    size = hi - lo
    if not (lo[2] - p.ground_z <= p.bottom_max_m
            and p.min_height_m <= size[2] <= p.max_height_m
            and max(size[:2]) >= p.min_side_m):
        return None
    z = w[:, 2] - p.ground_z
    band = np.flatnonzero((z >= p.band_low_m) & (z <= p.band_high_m))
    if len(band) < 2 * p.min_peak_points:
        return None
    labels = label_components(w[band, :2], p.sub_tolerance_m)
    counts = np.bincount(labels)
    centers = [w[band[labels == c], :2].mean(axis=0)
               for c in np.flatnonzero(counts >= p.min_peak_points)]
    fused = True
    while fused and len(centers) > 1:
        fused = False
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                if (np.linalg.norm(centers[i] - centers[j])
                        < p.min_separation_m):
                    centers[i] = (centers[i] + centers[j]) / 2
                    del centers[j]
                    fused = True
                    break
            if fused:
                break
    if len(centers) < 2:
        return None
    dist = np.linalg.norm(w[:, None, :2] - np.array(centers)[None], axis=2)
    if (dist.min(axis=1) > p.assign_radius_m).mean() > p.max_residual:
        return None
    nearest = dist.argmin(axis=1)
    parts = []
    for c in range(len(centers)):
        idx = np.flatnonzero(nearest == c)
        if len(idx) < p.min_points:
            return None
        pw = w[idx]
        plo, phi = pw.min(axis=0), pw.max(axis=0)
        if (max(phi[:2] - plo[:2]) > p.part_max_side_m
                or phi[2] - plo[2] < p.part_min_height_m
                or plo[2] - p.ground_z > p.bottom_max_m):
            return None
        top = pw[pw[:, 2] > phi[2] - p.part_top_window_m]
        if (len(top) > 1 and max(top[:, :2].max(axis=0)
                                 - top[:, :2].min(axis=0))
                > p.part_max_top_width_m):
            return None
        parts.append(g[idx])
    return parts


def split_merged_people(groups, world, params=None):
    """Returns (groups, split count); see PersonSplitParams."""
    p = params or PersonSplitParams()
    world = np.asarray(world, dtype=np.float64)
    out, splits = [], 0
    for g in groups:
        parts = _person_parts(world[g], g, p)
        if parts is None:
            out.append(g)
        else:
            out.extend(parts)
            splits += 1
    if splits:
        out.sort(key=lambda g: g[0])
    return out, splits
