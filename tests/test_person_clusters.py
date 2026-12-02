"""Person-shaped cluster corrections (cluster_extractor.rejoin_vertical_
fragments / split_merged_people): a body split vertically is rejoined, a
cluster of adjacent people is split, and nothing else is touched."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))

from cluster_extractor import (  # noqa: E402
    EuclideanClusterExtractor,
    PersonSplitParams,
    VerticalRejoinParams,
    rejoin_vertical_fragments,
    split_merged_people,
)


def column(x, y, z0, z1, half=0.1, step=0.2):
    """A thin vertical column of points (a body seen at voxel 0.2)."""
    pts = []
    for z in np.arange(z0, z1 + 1e-9, step):
        for dx in np.arange(-half, half + 1e-9, 0.1):
            pts.append([x + dx, y, z])
    return np.array(pts)


def person(x, y, arms=0.0):
    """Legs to 0.9 m, torso with 0.4 m shoulders to 1.5 m, head to 1.75 m."""
    parts = [column(x, y, 0.1, 0.9, 0.1),
             np.vstack([column(x, y + dy, 1.0, 1.5, 0.1)
                        for dy in (-0.2, -0.1, 0.0, 0.1, 0.2)]),
             np.array([[x, y, 1.65]]), np.array([[x, y, 1.75]])]
    if arms:
        parts.append(np.array([[x, y + s * d, 1.3]
                               for s in (-1, 1)
                               for d in np.arange(0.3, arms + 1e-9, 0.15)]))
    return np.vstack(parts)


def bridge(y0, y1, z=0.3, x=0.0):
    """Hands / legs touching: links two bodies at the 0.6 m tolerance."""
    return np.array([[x, y, z] for y in np.arange(y0, y1 + 1e-9, 0.2)])


def surface_box(lo, hi, step=0.2):
    axes = [np.arange(a, b + 1e-9, step) for a, b in zip(lo, hi)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    lo, hi = np.asarray(lo), np.asarray(hi)
    return pts[np.any(np.isclose(pts, lo) | np.isclose(pts, hi), axis=1)]


def cluster(*parts):
    pts = np.vstack(parts)
    return pts, EuclideanClusterExtractor().extract(pts)


class VerticalRejoinTest(unittest.TestCase):
    def test_body_split_by_scan_line_gap_is_rejoined(self):
        legs = column(0.0, 0.0, 0.1, 0.6)           # top at 0.5 m
        upper = column(0.0, 0.0, 1.2, 1.8)          # 0.7 m vertical gap
        pts, groups = cluster(legs, upper)
        self.assertEqual(len(groups), 2)
        out, n = rejoin_vertical_fragments(groups, pts)
        self.assertEqual((len(out), n), (1, 1))
        self.assertEqual(len(out[0]), len(pts))

    def test_union_too_tall_or_wide_is_not_joined(self):
        # A load hanging 1.5 m above a person: union taller than 2.2 m.
        pts, groups = cluster(person(0.0, 0.0), column(0.0, 0.0, 2.6, 3.0))
        self.assertEqual(rejoin_vertical_fragments(groups, pts)[1], 0)
        # A wide fragment over a person: union wider than 0.9 m.
        wide = np.array([[0.0, y, 2.0] for y in np.arange(-0.6, 0.61, 0.2)])
        pts, groups = cluster(column(0.0, 0.0, 0.1, 1.2), wide)
        self.assertEqual(rejoin_vertical_fragments(groups, pts)[1], 0)

    def test_side_by_side_objects_are_not_joined(self):
        # A cone 0.8 m beside a person: not above it, never joined.
        cone = column(0.0, 1.1, 0.0, 0.6, half=0.1)
        pts, groups = cluster(person(0.0, 0.0), cone)
        self.assertEqual(len(groups), 2)
        self.assertEqual(rejoin_vertical_fragments(groups, pts)[1], 0)

    def test_floating_pair_needs_ground_contact(self):
        pts, groups = cluster(column(0.0, 0.0, 1.0, 1.4),
                              column(0.0, 0.0, 2.1, 2.4))
        self.assertEqual(rejoin_vertical_fragments(groups, pts)[1], 0)

    def test_params_validated(self):
        with self.assertRaises(ValueError):
            VerticalRejoinParams(max_gap_m=-1.0)
        with self.assertRaises(ValueError):
            VerticalRejoinParams(min_inside=1.5)


class PersonSplitTest(unittest.TestCase):
    def test_two_touching_people_are_split(self):
        a, b = person(0.0, 0.0), person(0.0, 0.8)
        pts, groups = cluster(a, b, bridge(0.0, 0.8))
        self.assertEqual(len(groups), 1)             # merged at 0.6 m
        out, n = split_merged_people(groups, pts)
        self.assertEqual((len(out), n), (2, 1))
        sides = sorted(np.median(pts[g, 1]) for g in out)
        self.assertAlmostEqual(sides[0], 0.0, delta=0.15)
        self.assertAlmostEqual(sides[1], 0.8, delta=0.15)

    def test_three_people_in_a_row(self):
        pts, groups = cluster(person(0.0, 0.0), person(0.0, 0.8),
                              person(0.0, 1.6), bridge(0.0, 1.6))
        out, n = split_merged_people(groups, pts)
        self.assertEqual((len(out), n), (3, 1))

    def test_single_person_with_arms_out_is_not_split(self):
        pts, groups = cluster(person(0.0, 0.0, arms=0.45))
        self.assertEqual(split_merged_people(groups, pts)[1], 0)

    def test_vehicle_is_not_split(self):
        car = surface_box((0.0, 0.0, 0.2), (4.4, 1.8, 1.5))
        pts, groups = cluster(car)
        self.assertEqual(split_merged_people(groups, pts)[1], 0)

    def test_person_next_to_vehicle_stays_as_clustered(self):
        car = surface_box((1.0, -2.2, 0.2), (5.4, -0.4, 1.5))
        pts, groups = cluster(car, person(0.6, 0.0))
        before = len(groups)
        out, n = split_merged_people(groups, pts)
        self.assertEqual((len(out), n), (before, 0))

    def test_flat_topped_rack_is_not_split(self):
        uprights = [column(0.0, y, 0.1, 1.9) for y in (0.0, 0.7, 1.4)]
        top = np.array([[dx, y, 2.0] for y in np.arange(-0.2, 1.61, 0.2)
                        for dx in (-0.25, 0.25)])
        pts, groups = cluster(*uprights, top, bridge(0.0, 1.4))
        self.assertEqual(split_merged_people(groups, pts)[1], 0)

    def test_ground_offset(self):
        a, b = person(0.0, 0.0), person(0.0, 0.8)
        pts = np.vstack([a, b, bridge(0.0, 0.8)]) + [0.0, 0.0, 5.0]
        groups = EuclideanClusterExtractor().extract(pts)
        self.assertEqual(split_merged_people(groups, pts)[1], 0)
        self.assertEqual(split_merged_people(
            groups, pts, PersonSplitParams(ground_z=5.0))[1], 1)

    def test_params_validated(self):
        with self.assertRaises(ValueError):
            PersonSplitParams(band_low_m=1.8, band_high_m=1.0)
        with self.assertRaises(ValueError):
            PersonSplitParams(sub_tolerance_m=0.0)
        with self.assertRaises(ValueError):
            PersonSplitParams(max_residual=2.0)


if __name__ == "__main__":
    unittest.main()
