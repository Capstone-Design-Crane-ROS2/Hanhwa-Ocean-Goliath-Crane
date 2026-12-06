"""Unit tests for fusion/projection.py (synthetic cameras, no bag data)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from object_estimator import ReferencePose  # noqa: E402
from projection import NEAR, Camera, cloud_to_world  # noqa: E402


K = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])
W, H = 1920, 1080


def camera(rotation=(0.0, 0.0, 0.0, 1.0), translation=(0.0, 0.0, 0.0)):
    return Camera.from_tf(K, W, H, rotation, translation)


def unit_box(center, half):
    c = np.asarray(center, dtype=float)
    x0, y0, z0 = c - half
    x1, y1, z1 = c + half
    return np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])


class AxisConventionTest(unittest.TestCase):
    """camera_A: x right, y up, looking along -z."""

    def test_point_on_axis_hits_principal_point(self):
        uv, depth, in_image = camera().project_points([[0.0, 0.0, -10.0]])
        np.testing.assert_allclose(uv[0], [960.0, 540.0])
        self.assertAlmostEqual(depth[0], 10.0)
        self.assertTrue(in_image[0])

    def test_right_and_up(self):
        uv, _ = camera().project([[1.0, 0.0, -10.0], [0.0, 1.0, -10.0]])
        np.testing.assert_allclose(uv[0], [1060.0, 540.0])  # right -> larger u
        np.testing.assert_allclose(uv[1], [960.0, 440.0])   # up -> smaller v

    def test_behind_is_nan_and_not_in_front(self):
        uv, in_front = camera().project([[0.0, 0.0, 5.0], [0.0, 0.0, -NEAR / 2]])
        self.assertFalse(in_front.any())
        self.assertTrue(np.isnan(uv).all())

    def test_in_image_mask(self):
        pts = [[0.0, 0.0, -10.0], [20.0, 0.0, -10.0], [0.0, 0.0, 10.0]]
        _, _, in_image = camera().project_points(pts)
        np.testing.assert_array_equal(in_image, [True, False, False])

    def test_empty_input(self):
        uv, depth, in_image = camera().project_points(np.empty((0, 3)))
        self.assertEqual(uv.shape, (0, 2))
        self.assertEqual(depth.shape, (0,))
        self.assertEqual(in_image.shape, (0,))


class PoseTest(unittest.TestCase):

    def test_translation(self):
        cam = camera(translation=(5.0, 0.0, 2.0))
        uv, _ = cam.project([[5.0, 0.0, -8.0]])  # 10 m straight ahead
        np.testing.assert_allclose(uv[0], [960.0, 540.0])

    def test_rotation_about_world_z(self):
        # Rotate the camera 90 deg about world z: camera x (right) -> world +y.
        q = (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))
        uv, _ = camera(rotation=q).project([[0.0, 1.0, -10.0]])
        np.testing.assert_allclose(uv[0], [1060.0, 540.0], atol=1e-9)

    def test_matches_explicit_matrix(self):
        rng = np.random.default_rng(0)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        t = rng.normal(size=3)
        cam = camera(rotation=tuple(q), translation=tuple(t))
        pts = rng.normal(size=(50, 3)) * 5
        x, y, z, w = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        expected = ((pts - t) @ R) * np.array([1.0, -1.0, -1.0])
        np.testing.assert_allclose(cam.to_optical(pts), expected, atol=1e-12)

    def test_cloud_to_world(self):
        pose = ReferencePose((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0))
        np.testing.assert_allclose(cloud_to_world([[1.0, 0.0, 0.0]], pose),
                                   [[2.0, 2.0, 3.0]])


class Box2dTest(unittest.TestCase):

    def test_box_fully_visible(self):
        result = camera().box2d(unit_box((0.0, 0.0, -10.0), 1.0))
        u0, v0, u1, v1 = result["box"]
        # Nearest face at depth 9: half-size 1 m -> 1000/9 px.
        self.assertAlmostEqual(u0, 960.0 - 1000.0 / 9.0)
        self.assertAlmostEqual(u1, 960.0 + 1000.0 / 9.0)
        self.assertAlmostEqual(v0, 540.0 - 1000.0 / 9.0)
        self.assertAlmostEqual(v1, 540.0 + 1000.0 / 9.0)
        self.assertAlmostEqual(result["truncation"], 0.0)
        self.assertEqual(result["box"], result["full"])

    def test_fully_behind_is_none(self):
        self.assertIsNone(camera().box2d(unit_box((0.0, 0.0, 10.0), 1.0)))

    def test_outside_image_is_none(self):
        self.assertIsNone(camera().box2d(unit_box((50.0, 0.0, -10.0), 1.0)))

    def test_crossing_near_plane_is_clipped(self):
        # Box spans depth -1..+3 around the camera: part behind the camera.
        result = camera().box2d(unit_box((0.0, -2.0, -1.0), 2.0))
        self.assertIsNotNone(result)
        u0, v0, u1, v1 = result["full"]
        self.assertTrue(np.isfinite([u0, v0, u1, v1]).all())
        self.assertGreater(result["truncation"], 0.0)
        self.assertLessEqual(result["truncation"], 1.0)

    def test_partial_truncation(self):
        # Centre at the right image edge: about half of the box is outside.
        x = (W - 960.0) * 10.0 / 1000.0
        result = camera().box2d(unit_box((x, 0.0, -10.0), 0.5))
        self.assertAlmostEqual(result["box"][2], W - 1.0)
        self.assertGreater(result["truncation"], 0.4)
        self.assertLess(result["truncation"], 0.6)


if __name__ == "__main__":
    unittest.main()
