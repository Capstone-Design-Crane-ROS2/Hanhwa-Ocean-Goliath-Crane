"""Unit tests for fusion/overlay.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from overlay import draw_frame, front_distance  # noqa: E402

FUSED = {"source": "fused", "class": "person", "score": 0.9,
         "box_xyxy": [100, 100, 150, 250],
         "nearest_point_world": [413.9, 0.0, 1.0], "front_distance_m": 15.0,
         "center_raw_world": [414.0, 0.0, 0.9], "size_observed_m": [0.4, 0.5, 1.8]}
CAMERA_ONLY = {"source": "camera_only", "class": "car", "score": 0.5,
               "box_xyxy": [500, 50, 560, 80]}
LIDAR_ONLY = {"source": "lidar_only", "class": "unknown", "score": None,
              "box_xyxy": None, "nearest_point_world": [400.0, -12.0, 0.5],
              "front_distance_m": 1.1,
              "center_raw_world": [400.5, -12.5, 1.0],
              "size_observed_m": [1.0, 1.0, 2.0]}


class OverlayTest(unittest.TestCase):

    def test_front_distance(self):
        # shown as given by the fusion node (no crane geometry here)
        self.assertAlmostEqual(front_distance(FUSED), 15.0)
        self.assertIsNone(front_distance(CAMERA_ONLY))

    def test_draw_scales_and_does_not_modify_input(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        out = draw_frame(img, [FUSED, CAMERA_ONLY, LIDAR_ONLY], camera=None,
                         header=["test"], scale=0.5)
        self.assertEqual(out.shape, (540, 960, 3))
        self.assertEqual(int(img.sum()), 0)
        self.assertGreater(int(out.sum()), 0)
        # fused box edge drawn in green at the scaled position
        self.assertTrue((out[50, 50:75, 1] > 150).any())

    def test_lidar_only_without_camera_goes_to_side_panel(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        out = draw_frame(img, [LIDAR_ONLY], camera=None)
        self.assertGreater(int(out[:150, :400].sum()), 0)


if __name__ == "__main__":
    unittest.main()
