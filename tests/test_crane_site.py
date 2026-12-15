"""Unit tests for fusion/crane_site.py (crane front, zone, mask from the
system params file, moved with the crane)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from background import load_zone  # noqa: E402
from crane_boundary import Pose2D  # noqa: E402
from crane_site import (  # noqa: E402
    CenterExclusionMask, FaceZone, Site, crane_pose, lidar_node_defaults)
from object_estimator import ReferencePose  # noqa: E402

SYSTEM = ROOT / "config" / "system"
DS1 = SYSTEM / "dataset_20261009.yaml"
DS2 = SYSTEM / "dataset_20261122.yaml"
REAL = SYSTEM / "real_20261119.yaml"


def blob(center, half=(0.3, 0.3, 0.9), n=20):
    c = np.asarray(center, float)
    h = np.asarray(half, float)
    return c + np.linspace(-1, 1, n)[:, None] * h


class FirstDatasetTest(unittest.TestCase):
    """1st dataset params: same zone and front as zone.yaml."""

    def setUp(self):
        self.site = Site.from_system_params(DS1)
        self.frame = self.site.at()

    def test_static(self):
        self.assertFalse(self.site.moving)
        self.assertEqual(len(self.site.zones), 7)

    def test_zone_equals_zone_yaml_rectangle(self):
        old = load_zone()
        xs = np.linspace(395.0, 457.0, 125)
        ys = np.linspace(-17.0, 17.0, 69)
        grid = np.array([(x, y) for x in xs for y in ys])
        # points within 1 mm of an edge may differ by rounding (398.884
        # vs ox 398.88435): keep them out of the comparison
        edge = ((np.abs(grid[:, 0] - 398.884) < 1e-3)
                | (np.abs(grid[:, 0] - 453.884) < 1e-3)
                | (np.abs(grid[:, 1] + 14.948) < 1e-3)
                | (np.abs(grid[:, 1] - 15.052) < 1e-3))
        np.testing.assert_array_equal(self.frame.zone.contains(grid[~edge]),
                                      old.contains(grid[~edge]))

    def test_front_distance_is_x_from_398_884(self):
        p = np.array([413.9, 3.0, 1.0])
        self.assertAlmostEqual(self.frame.front.distance(p, p), 15.016)

    def test_mask_same_clusters_as_crane_mask_yaml(self):
        mask = self.frame.crane_mask
        self.assertTrue(mask.is_crane(blob((394.2, 0.0, 6.0))))       # main
        self.assertTrue(mask.is_crane(blob((391.2, -1.3, 6.9), (0.03, 0.2, 0.15))))
        self.assertTrue(mask.is_crane(blob((400.0, -12.5, 1.1), (0.7, 0.6, 0.6))))
        self.assertFalse(mask.is_crane(blob((410.0, 0.0, 0.9))))      # person
        # box 3 (y 28.8..30.2): only in the params file
        self.assertTrue(mask.is_crane(blob((400.7, 29.5, 0.5), (0.3, 0.3, 0.3))))


class SecondDatasetTest(unittest.TestCase):
    """2nd dataset params: face x 156, moving with the LiDAR pose."""

    def setUp(self):
        self.site = Site.from_system_params(DS2)

    def test_reference_pose(self):
        self.assertTrue(self.site.moving)
        f = self.site.at(Pose2D(154.0, 0.052, math.pi))
        p = np.array([166.0, 0.0, 0.0])
        self.assertAlmostEqual(f.front.distance(p, p), 10.0)
        self.assertTrue(f.zone.contains([[156.5, 14.5]])[0])
        self.assertFalse(f.zone.contains([[155.5, 0.0]])[0])
        self.assertFalse(f.zone.contains([[211.5, 0.0]])[0])
        self.assertTrue(f.crane_mask.is_crane(blob((150.0, 0.0, 7.0))))
        self.assertFalse(f.crane_mask.is_crane(blob((150.0, 0.0, 0.9))))

    def test_moves_with_the_crane(self):
        f = self.site.at(Pose2D(159.0, 0.052, math.pi))   # +5 m travel
        p = np.array([166.0, 0.0, 0.0])
        self.assertAlmostEqual(f.front.distance(p, p), 5.0)
        self.assertFalse(f.zone.contains([[160.5, 0.0]])[0])
        self.assertTrue(f.zone.contains([[161.5, 0.0]])[0])
        self.assertTrue(f.zone.contains([[215.5, 0.0]])[0])
        self.assertTrue(f.crane_mask.is_crane(blob((160.5, 0.0, 7.0))))

    def test_needs_pose(self):
        with self.assertRaises(ValueError):
            self.site.at()

    def test_pose_from_reference_pose(self):
        # yaw 180 deg about z: quaternion (0, 0, 1, 0)
        pose = crane_pose(ReferencePose((0.0, 0.0, 1.0, 0.0),
                                        (154.0, 0.052, 5.669)))
        self.assertAlmostEqual(pose.x, 154.0)
        self.assertAlmostEqual(abs(pose.yaw), math.pi)
        f = self.site.at_pose(ReferencePose((0.0, 0.0, 1.0, 0.0),
                                            (156.0, 0.052, 5.669)))
        p = np.array([166.0, 0.0, 0.0])
        self.assertAlmostEqual(f.front.distance(p, p), 8.0)


class OtherTest(unittest.TestCase):

    def test_real_params_load(self):
        site = Site.from_system_params(REAL)
        self.assertFalse(site.moving)
        self.assertEqual(len(site.zones), 21)
        p = np.array([7.0, 0.0, 0.0])
        self.assertAlmostEqual(site.at().front.distance(p, p), 5.0)

    def test_defaults_from_lidar_node(self):
        d = lidar_node_defaults()
        self.assertEqual(tuple(d["DEFAULT_FACE_POINT"]), (398.884, 0.052))
        self.assertEqual(len(d["DEFAULT_EXCLUSION_BOXES"]), 6)

    def test_missing_keys_take_lidar_node_defaults(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as handle:
            handle.write("lidar_merge_360:\n  ros__parameters: {}\n")
            handle.flush()
            site = Site.from_system_params(handle.name)
        self.assertEqual(tuple(site.front.point), (398.884, 0.052))
        self.assertEqual(len(site.zones), 1)

    def test_legacy_is_the_old_fixed_values(self):
        site = Site.legacy()
        f = site.at(Pose2D(0.0, 0.0, 0.0))     # pose ignored
        p = np.array([413.9, 0.0, 1.0])
        self.assertAlmostEqual(f.front.distance(p, p), 15.016)
        self.assertTrue(f.zone.contains([[400.0, 0.0]])[0])
        self.assertTrue(f.crane_mask.is_crane(blob((394.2, 0.0, 6.0))))

    def test_face_zone_rotated(self):
        zone = FaceZone((0.0, 0.0), (0.0, 1.0), (0.0, 10.0), (-2.0, 2.0))
        # outward +y; left of outward = -x
        np.testing.assert_array_equal(
            zone.contains([[0.0, 5.0], [-1.9, 5.0], [2.1, 5.0], [0.0, -0.1]]),
            [True, True, False, False])

    def test_center_mask_empty(self):
        self.assertFalse(CenterExclusionMask(()).is_crane(blob((0, 0, 0))))
        self.assertFalse(CenterExclusionMask(()).is_crane(np.empty((0, 3))))


if __name__ == "__main__":
    unittest.main()
