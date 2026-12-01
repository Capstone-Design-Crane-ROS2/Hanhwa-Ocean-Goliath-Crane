"""Optional elevated-fragment merge (cluster_extractor.merge_elevated_
fragments): roofs above a vehicle join it, ground-standing objects never."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))

from cluster_extractor import (  # noqa: E402
    EuclideanClusterExtractor,
    FragmentMergeParams,
    merge_elevated_fragments,
)


def grid(lo, hi, step=0.2):
    axes = [np.arange(a, b + 1e-9, step) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def surface_box(lo, hi, step=0.2):
    """Points on the faces of a box (a vehicle seen by the LiDAR)."""
    pts = grid(lo, hi, step)
    lo, hi = np.asarray(lo), np.asarray(hi)
    on = np.any(np.isclose(pts, lo) | np.isclose(pts, hi), axis=1)
    return pts[on]


VEHICLE = surface_box((0.0, 0.0, 0.2), (8.0, 2.4, 2.6))       # fire truck
ROOF = grid((2.0, 0.8, 3.3), (5.0, 1.6, 3.5))                 # 0.7 m above


def run(*parts, **params):
    pts = np.vstack(parts)
    groups = EuclideanClusterExtractor().extract(pts)
    merged, n = merge_elevated_fragments(groups, pts,
                                         FragmentMergeParams(**params))
    return groups, merged, n


class FragmentMergeTest(unittest.TestCase):
    def test_roof_joins_vehicle(self):
        groups, merged, n = run(VEHICLE, ROOF)
        self.assertEqual((len(groups), len(merged), n), (2, 1, 1))
        self.assertEqual(len(merged[0]), len(VEHICLE) + len(ROOF))

    def test_ground_objects_never_merge(self):
        # cone in the empty box corner, crouching worker, standing person
        # next to the vehicle: all touch the ground
        cone = grid((8.7, 2.9, 0.05), (9.0, 3.1, 0.7), 0.1)
        crouch = grid((-0.9, 1.0, 0.0), (-0.7, 1.4, 1.0), 0.1)
        person = grid((3.0, 3.1, 0.0), (3.4, 3.3, 1.7), 0.1)
        groups, merged, n = run(VEHICLE, ROOF, cone, crouch, person)
        self.assertEqual(n, 1)                        # only the roof
        self.assertEqual(len(merged), len(groups) - 1)

    def test_person_on_truck_bed_stays_separate(self):
        bed = surface_box((0.0, 0.0, 0.2), (8.0, 2.4, 1.4))
        person = grid((4.0, 1.0, 2.1), (4.4, 1.2, 3.8), 0.1)  # column
        groups, merged, n = run(bed, person)
        self.assertEqual(n, 0)

    def test_floating_object_outside_footprint_stays(self):
        sign = grid((10.0, 0.5, 3.3), (11.0, 1.5, 3.5))
        _, _, n = run(VEHICLE, sign)
        self.assertEqual(n, 0)

    def test_low_threshold_and_large_fragment(self):
        _, _, n = run(VEHICLE, ROOF, min_elevation_m=4.0)
        self.assertEqual(n, 0)
        _, _, n = run(VEHICLE, ROOF, max_ratio=0.01)
        self.assertEqual(n, 0)

    def test_no_merge_returns_same_groups(self):
        pts = np.vstack([VEHICLE])
        groups = EuclideanClusterExtractor().extract(pts)
        merged, n = merge_elevated_fragments(groups, pts)
        self.assertEqual(n, 0)
        self.assertEqual([g.tolist() for g in merged],
                         [g.tolist() for g in groups])

    def test_rejects_invalid(self):
        with self.assertRaises(ValueError):
            FragmentMergeParams(min_inside=1.5)
        with self.assertRaises(ValueError):
            FragmentMergeParams(max_gap_m=-1.0)


if __name__ == "__main__":
    unittest.main()
