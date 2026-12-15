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
from fusion_core import (  # noqa: E402
    FusionConfig, apply_tuning, edge_sides, fuse_frame, load_tuning,
    object_to_dict)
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

    def test_front_distance(self):
        from dataclasses import replace
        from crane_boundary import PlaneBoundary
        p1 = person(10.0, 0.0)
        p2 = person(20.0, 5.0)
        dets = [Detection(0, "person", 0.9, box_of(p1)),
                Detection(0, "person", 0.8, (100.0, 100.0, 150.0, 200.0))]
        cfg = replace(config(), front=PlaneBoundary((2.0, 0.0), (1.0, 0.0)))
        result = fuse_frame([p1, p2], [7, 8], dets, CAMERA, IDENTITY, cfg)
        front = {o.source: o.front_distance for o in result.objects}
        self.assertAlmostEqual(front["fused"], 8.0)
        self.assertAlmostEqual(front["lidar_only"], 18.0)
        self.assertIsNone(front["camera_only"])
        result = fuse_frame([p1, p2], [7, 8], dets, CAMERA, IDENTITY,
                            config())
        self.assertTrue(all(o.front_distance is None
                            for o in result.objects))
        self.assertIsNone(object_to_dict(result.objects[0])
                          ["front_distance_m"])

    def test_front_distance_is_nearest_to_the_plane(self):
        # The point nearest the sensor (8, 0) is 6 m from the plane x = 2,
        # but the object reaches x = 5 further to the side: 3 m.
        from dataclasses import replace
        from crane_boundary import PlaneBoundary
        pts = np.vstack([person(8.0, 0.0), person(5.0, -10.0)])
        cfg = replace(config(), front=PlaneBoundary((2.0, 0.0), (1.0, 0.0)))
        result = fuse_frame([pts], [7], [], CAMERA, IDENTITY, cfg)
        (obj,) = result.objects
        self.assertAlmostEqual(obj.front_distance, 3.0)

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

    def test_edge_box_flags_and_scale(self):
        # A car-sized front face whose box touches the left border: flagged,
        # and with edge_correction_scale 0 the correction is dropped.
        sizes = {"car": (4.0, 2.53, 1.73)}
        face = np.column_stack([np.full(60, 10.0), np.linspace(-2, 2, 60),
                                np.tile([-1.0, 0.0, 0.5], 20)])
        u0, v0, u1, v1 = box_of(face)
        det = [Detection(0, "car", 0.9, (2.0, v0, u1, v1))]
        cfg = config()
        cfg.class_sizes = sizes
        plain = fuse_frame([face], [1], det, CAMERA, IDENTITY, cfg).objects[0]
        self.assertNotIn("box_edge", plain.flags)
        cfg.edge_margin_px = 4.0
        flagged = fuse_frame([face], [1], det, CAMERA, IDENTITY, cfg).objects[0]
        self.assertIn("box_edge", flagged.flags)
        self.assertIn("box_edge_left", flagged.flags)
        np.testing.assert_allclose(flagged.center_corrected,
                                   plain.center_corrected)
        cfg.edge_correction_scale = 0.0
        off = fuse_frame([face], [1], det, CAMERA, IDENTITY, cfg).objects[0]
        np.testing.assert_allclose(off.center_corrected[:2],
                                   off.center_raw[:2])
        self.assertEqual(off.correction["shift_m"], 0.0)

    def test_edge_sides(self):
        self.assertEqual(edge_sides((2, 500, 900, 1078), 1920, 1080, 4),
                         ["left", "bottom"])
        self.assertEqual(edge_sides((2, 500, 900, 1078), 1920, 1080, 0), [])

    def test_tuning_file_off_and_on(self):
        import tempfile
        text = ("schema: fusion-tuning-v1\nenabled: {}\n"
                "shift_cap: {{max_m: 2.0}}\nedge_box: {{margin_px: 4}}\n"
                "small_objects: {{min_points: 1}}\n")
        with tempfile.TemporaryDirectory() as d:
            off, on = Path(d) / "off.yaml", Path(d) / "on.yaml"
            off.write_text(text.format("false"))
            on.write_text(text.format("true"))
            self.assertEqual(load_tuning(off), {})
            base = config()
            self.assertIs(apply_tuning(base, load_tuning(off)), base)
            tuned = apply_tuning(base, load_tuning(on))
        self.assertEqual(tuned.correction.max_shift_m, 2.0)
        self.assertEqual(tuned.association.min_points_small, 1)
        self.assertEqual(tuned.edge_margin_px, 4.0)
        self.assertEqual(base.correction.max_shift_m, 0.0)

    def test_repo_tuning_file_loads(self):
        tuned = apply_tuning(config(), load_tuning())
        self.assertIsInstance(tuned, FusionConfig)

    def test_empty_frame(self):
        result = fuse_frame([], [], [], CAMERA, IDENTITY, config())
        self.assertEqual(result.objects, [])


if __name__ == "__main__":
    unittest.main()
