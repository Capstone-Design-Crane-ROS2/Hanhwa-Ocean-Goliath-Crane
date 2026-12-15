"""Unit tests for fusion/correction.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))

from correction import (  # noqa: E402
    CorrectionParams,
    aabb_depth,
    correct_center,
    load_class_sizes,
    lshape_heading,
    nearest_point,
    rectangle_depth,
)

SENSOR = np.array([0.0, 0.0, 5.0])


def front_face(distance, width, n=40, height=1.5):
    """Points on a face perpendicular to +x at the given distance."""
    y = np.linspace(-width / 2, width / 2, n)
    z = np.linspace(0.1, height, n)
    return np.column_stack([np.full(n, distance), y, z])


class SizesTest(unittest.TestCase):

    def test_load_config(self):
        sizes, entries = load_class_sizes()
        self.assertEqual(len(sizes), 23)          # 22 + large_vehicle (v3)
        self.assertEqual(sizes["large_vehicle"], (9.14, 2.70, 3.33))
        self.assertEqual(entries["large_vehicle"]["source"], "GT")
        self.assertEqual(sizes["telehandler"], (11.0, 6.83, 9.19))
        self.assertEqual(entries["telehandler"]["reference_catalog"],
                         [12.83, 10.75, 9.19])
        self.assertEqual(sizes["car"], (4.0, 2.53, 1.73))
        self.assertNotIn("static_prop", sizes)


def rectangle_outline(center, size, yaw_deg, n=60, visible="L"):
    """Points on the visible faces of a yawed L x W rectangle.

    visible="L": the two faces nearest -x (an L-shape); "front": one face.
    """
    L, W = size
    yaw = np.radians(yaw_deg)
    ax = np.array([np.cos(yaw), np.sin(yaw)])
    ay = np.array([-np.sin(yaw), np.cos(yaw)])
    corners = [center + sx * L / 2 * ax + sy * W / 2 * ay
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    # keep faces whose outward normal points toward -x (the sensor side)
    faces = []
    for s_, e_ in edges:
        mid = (s_ + e_) / 2
        if (mid - center)[0] < 0:
            faces.append((s_, e_))
    if visible == "front":
        faces = faces[:1]
    t = np.linspace(0, 1, n)[:, None]
    return np.concatenate([s_ + t * (e_ - s_) for s_, e_ in faces])


class DepthTest(unittest.TestCase):

    def test_rectangle_depth(self):
        ray = np.array([1.0, 0.0])
        self.assertAlmostEqual(rectangle_depth((4.0, 2.0), np.array([1.0, 0.0]), ray), 4.0)
        self.assertAlmostEqual(rectangle_depth((4.0, 2.0), np.array([0.0, 1.0]), ray), 2.0)

    def test_aabb_depth(self):
        ray = np.array([np.sqrt(0.5), np.sqrt(0.5)])
        self.assertAlmostEqual(aabb_depth((12.83, 10.75), ray),
                               (12.83 + 10.75) * np.sqrt(0.5))

    def test_lshape_heading_yawed_truck(self):
        params = CorrectionParams()
        for yaw in (20.0, 45.0, 135.0):
            xy = rectangle_outline(np.array([30.0, 0.0]), (4.9, 2.45), yaw)
            axis = lshape_heading(xy, (4.9, 2.45), params)
            angle = np.degrees(np.arctan2(axis[1], axis[0])) % 180.0
            self.assertAlmostEqual(angle, yaw % 180.0, delta=1.5)

    def test_lshape_single_long_face(self):
        # Only the long side (4 m) visible, along y -> L axis along y.
        xy = np.column_stack([np.full(40, 10.0), np.linspace(-2, 2, 40)])
        axis = lshape_heading(xy, (4.0, 2.0, 1.5), CorrectionParams())
        self.assertAlmostEqual(abs(axis[1]), 1.0, places=3)

    def test_lshape_single_short_face(self):
        # Only the short side (2 m) visible, along y -> L axis along x.
        xy = np.column_stack([np.full(40, 10.0), np.linspace(-1, 1, 40)])
        axis = lshape_heading(xy, (4.0, 2.0, 1.5), CorrectionParams())
        self.assertAlmostEqual(abs(axis[0]), 1.0, places=3)


class CorrectCenterTest(unittest.TestCase):

    def test_front_face_moves_back_by_half_depth(self):
        # Long side (4 m) faces the sensor at x = 10: centre at x = 11.
        pts = front_face(10.0, 4.0)
        corr = correct_center(pts, SENSOR, (4.0, 2.0, 1.5))
        self.assertEqual(corr.method, "lshape")
        self.assertAlmostEqual(corr.center_raw[0], 10.0)
        self.assertAlmostEqual(corr.center_corrected[0], 11.0, places=1)
        self.assertAlmostEqual(corr.center_corrected[1], 0.0, places=6)
        self.assertAlmostEqual(corr.shift_m, 1.0, places=1)
        self.assertAlmostEqual(corr.center_corrected[2], 0.1 + 0.75)

    def test_fully_seen_object_not_shifted(self):
        # Points already span the full class depth: no extra shift.
        x = np.linspace(10.0, 14.0, 50)
        pts = np.column_stack([x, np.zeros(50), np.linspace(0, 1, 50)])
        corr = correct_center(pts, SENSOR, (4.0, 0.5, 1.0))
        self.assertAlmostEqual(corr.center_corrected[0], 12.0, places=1)

    def test_no_size_no_correction(self):
        corr = correct_center(front_face(10.0, 1.0), SENSOR, None)
        self.assertEqual(corr.method, "none")
        np.testing.assert_allclose(corr.center_corrected, corr.center_raw)

    def test_few_points_no_heading(self):
        pts = front_face(10.0, 2.0, n=5)
        corr = correct_center(pts, SENSOR, (4.0, 2.0, 1.5))
        self.assertEqual(corr.method, "no_heading")
        self.assertAlmostEqual(corr.expected_depth, 3.0)

    def test_small_class_not_corrected(self):
        corr = correct_center(front_face(10.0, 0.4), SENSOR, (0.4, 0.54, 1.8))
        self.assertEqual(corr.method, "small_skip")
        np.testing.assert_allclose(corr.center_corrected, corr.center_raw)

    def test_yawed_truck_centre_recovered(self):
        center = np.array([30.0, 3.0])
        xy = rectangle_outline(center, (4.9, 2.45), 135.0)
        pts = np.column_stack([xy, np.full(len(xy), 1.0)])
        corr = correct_center(pts, SENSOR, (4.9, 2.45, 2.33))
        self.assertEqual(corr.method, "lshape")
        self.assertLess(np.linalg.norm(corr.center_corrected[:2] - center), 0.3)
        self.assertGreater(np.linalg.norm(corr.center_raw[:2] - center), 0.5)

    def test_aabb_alternative(self):
        corr = correct_center(front_face(30.0, 6.0), SENSOR,
                              (11.0, 6.83, 9.19),
                              aabb_reference=(12.83, 10.75))
        alt = corr.alternatives["catalog_aabb"]
        self.assertAlmostEqual(alt["expected_depth"], 12.83, places=1)
        self.assertAlmostEqual(alt["center_corrected"][0], 30.0 + 12.83 / 2,
                               places=1)


class ShiftCapTest(unittest.TestCase):

    def test_absolute_cap_limits_shift(self):
        # Uncapped the 4 m face moves back 1.0 m; a 0.4 m cap keeps 0.4 m
        # along the same direction.
        pts = front_face(10.0, 4.0)
        free = correct_center(pts, SENSOR, (4.0, 2.0, 1.5))
        capped = correct_center(pts, SENSOR, (4.0, 2.0, 1.5),
                                CorrectionParams(max_shift_m=0.4))
        self.assertFalse(free.capped)
        self.assertTrue(capped.capped)
        self.assertAlmostEqual(capped.shift_m, 0.4, places=6)
        move = capped.center_corrected[:2] - capped.center_raw[:2]
        free_move = free.center_corrected[:2] - free.center_raw[:2]
        np.testing.assert_allclose(move / 0.4,
                                   free_move / np.linalg.norm(free_move))

    def test_ratio_cap_uses_observed_footprint(self):
        # Observed footprint diagonal of the face = 4 m -> 0.1 * 4 = 0.4 m.
        pts = front_face(10.0, 4.0)
        corr = correct_center(pts, SENSOR, (4.0, 2.0, 1.5),
                              CorrectionParams(max_shift_ratio=0.1))
        self.assertTrue(corr.capped)
        self.assertAlmostEqual(corr.shift_m, 0.4, places=2)

    def test_cap_off_by_default_and_not_binding(self):
        pts = front_face(10.0, 4.0)
        base = correct_center(pts, SENSOR, (4.0, 2.0, 1.5))
        loose = correct_center(pts, SENSOR, (4.0, 2.0, 1.5),
                               CorrectionParams(max_shift_m=5.0))
        self.assertFalse(loose.capped)
        np.testing.assert_allclose(loose.center_corrected,
                                   base.center_corrected)

    def test_negative_cap_rejected(self):
        with self.assertRaises(ValueError):
            CorrectionParams(max_shift_m=-1.0)


class NearestTest(unittest.TestCase):

    def test_nearest_horizontal(self):
        pts = np.array([[5.0, 0.0, 0.0], [3.0, 4.0, 9.0], [10.0, 0.0, 5.0]])
        p, d = nearest_point(pts, SENSOR)
        np.testing.assert_allclose(p, [5.0, 0.0, 0.0])
        self.assertAlmostEqual(d, 5.0)


if __name__ == "__main__":
    unittest.main()
