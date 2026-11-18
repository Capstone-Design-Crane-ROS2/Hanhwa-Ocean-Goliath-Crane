"""Unit tests for fusion/fusion_core.py (synthetic camera and objects)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from background import CraneMask, Zone  # noqa: E402
from detections import Detection  # noqa: E402
from fusion_core import FusionConfig, fuse_frame, object_to_dict  # noqa: E402
from object_estimator import ReferencePose  # noqa: E402
from projection import Camera  # noqa: E402

K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
# Camera at the world origin looking along world +x: camera_A -z = world +x,
# camera_A x (right) = world -y, camera_A y (up) = world +z.
R = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def quat(Rm):
    w = np.sqrt(1 + np.trace(Rm)) / 2
    return ((Rm[2, 1] - Rm[1, 2]) / (4 * w), (Rm[0, 2] - Rm[2, 0]) / (4 * w),
            (Rm[1, 0] - Rm[0, 1]) / (4 * w), w)


CAMERA = Camera.from_tf(K, 1920, 1080, quat(R), (0.0, 0.0, 0.0))
IDENTITY = ReferencePose()


def person(x, y, n=30):
    return np.column_stack([np.full(n, x), np.linspace(y - 0.2, y + 0.2, n),
                            np.linspace(-1.5, 0.2, n)])


def box_of(points):
    uv, _ = CAMERA.project(points)
    return tuple(uv.min(axis=0)) + tuple(uv.max(axis=0))


def config():
    return FusionConfig(class_sizes={"person": (0.4, 0.54, 1.8)},
                        zone=Zone((0.0, 55.0), (-15.0, 15.0)),
                        crane_mask=CraneMask([(np.array([-3.0, -1, -1]),
                                               np.array([-1.0, 1, 1]))]))


class FuseFrameTest(unittest.TestCase):

    def test_fused_camera_only_lidar_only(self):
        p1 = person(10.0, 0.0)
        p2 = person(20.0, 5.0)       # LiDAR only, in zone, in view
        crane = np.array([[-2.0, 0.0, 0.0]] * 5)
        dets = [Detection(0, "person", 0.9, box_of(p1)),
                Detection(0, "person", 0.8, (100.0, 100.0, 150.0, 200.0)),
                Detection(0, "person", 0.1, box_of(p2))]   # below conf
        result = fuse_frame([p1, p2, crane], [7, 8, 9], dets, CAMERA,
                            IDENTITY, config())
        by_source = {}
        for obj in result.objects:
            by_source.setdefault(obj.source, []).append(obj)
        self.assertEqual(len(by_source["fused"]), 1)
        fused = by_source["fused"][0]
        self.assertEqual(fused.lidar_ids, [7])
        self.assertEqual(fused.cls, "person")
        # person: small class, not corrected (validation, 2026-11-08)
        self.assertEqual(fused.correction["method"], "small_skip")
        np.testing.assert_allclose(fused.center_corrected, fused.center_raw)
        self.assertEqual(len(by_source["camera_only"]), 1)
        self.assertIsNone(by_source["camera_only"][0].center_raw)
        self.assertEqual([o.lidar_ids for o in by_source["lidar_only"]], [[8]])
        self.assertEqual(by_source["lidar_only"][0].cls, "unknown")
        self.assertEqual(result.counts["lidar_crane"], 1)
        self.assertEqual(result.counts["detections"], 2)

    def test_out_of_zone_dropped(self):
        far = person(80.0, 0.0)
        result = fuse_frame([far], [1], [], CAMERA, IDENTITY, config())
        self.assertEqual(result.objects, [])
        self.assertEqual(result.counts["lidar_out_of_zone"], 1)

    def test_object_to_dict_is_json_ready(self):
        import json
        p1 = person(10.0, 0.0)
        result = fuse_frame([p1], [3], [Detection(0, "person", 0.9,
                                                  box_of(p1))],
                            CAMERA, IDENTITY, config())
        text = json.dumps(object_to_dict(result.objects[0]))
        self.assertIn('"source": "fused"', text)

    def test_empty_frame(self):
        result = fuse_frame([], [], [], CAMERA, IDENTITY, config())
        self.assertEqual(result.objects, [])


if __name__ == "__main__":
    unittest.main()
