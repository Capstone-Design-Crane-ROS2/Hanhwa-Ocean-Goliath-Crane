"""Unit tests for fusion/overlay_hold.py (demo overlay stabilization)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(ROOT / "lidar"))

from overlay import draw_frame, draw_notice  # noqa: E402
from overlay_hold import OverlayHold, box_iou  # noqa: E402

MS = 1_000_000
T0 = 19527_000 * MS


def obj(source, lidar_ids=(), box=None, cls="person"):
    return {"source": source, "class": cls if source != "lidar_only"
            else "unknown", "score": 0.9 if source != "lidar_only" else None,
            "lidar_ids": list(lidar_ids), "box_xyxy": box,
            "front_distance_m": 9.9}


def frame(t_ms, status, objects):
    return {"camera_stamp_ns": T0 + t_ms * MS, "status": status,
            "objects": objects}


WORKER = obj("fused", [3], [100, 100, 150, 250])
TRUCK = obj("fused", [7, 8], [600, 80, 900, 300], "truck_empty")


class OverlayHoldTest(unittest.TestCase):

    def setUp(self):
        self.hold = OverlayHold(hold_s=0.5, warmup_s=2.0)
        # past the warm-up with one full frame at 2.0 s
        self.hold.plan(frame(0, "full", [WORKER, TRUCK]), {3: 5, 7: 9, 8: 9})
        p = self.hold.plan(frame(2000, "full", [WORKER, TRUCK]),
                           {3: 5, 7: 9, 8: 9})
        self.assertEqual(p.kind, "draw")
        self.assertEqual(p.held, 0)

    def test_warmup_first_two_seconds(self):
        h = OverlayHold(warmup_s=2.0)
        self.assertEqual(h.plan(frame(0, "full", [WORKER])).kind, "warmup")
        self.assertEqual(h.plan(frame(1933, "full", [WORKER])).kind, "warmup")
        self.assertEqual(h.plan(frame(2000, "full", [WORKER])).kind, "draw")

    def test_loop_clears_held_without_new_warmup(self):
        # bag loop: 1.1 s backwards -> no "준비 중" again, old objects gone
        p = self.hold.plan(frame(900, "lidar_only", [obj("lidar_only", [2])]),
                           {2: 5})
        self.assertEqual(p.kind, "draw")
        self.assertEqual(p.held, 0)
        # a late frame of the old loop end, then the new loop goes on
        self.assertEqual(self.hold.plan(frame(2050, "full", [WORKER])).kind,
                         "draw")
        self.assertEqual(self.hold.plan(frame(800, "full", [WORKER])).kind,
                         "draw")

    def test_late_frame_is_not_a_restart(self):
        # a frame that waited for its LiDAR half arrives after newer ones
        self.hold.plan(frame(2133, "full", [WORKER]), {3: 5})
        p = self.hold.plan(frame(2067, "camera_only", [obj("camera_only", [],
                                                        [101, 99, 151, 249])]))
        self.assertEqual(p.kind, "draw")
        self.assertEqual(p.held, 1)
        # an older full frame does not replace the newer memory
        self.hold.plan(frame(2000, "full", [WORKER, TRUCK]), {3: 5})
        p = self.hold.plan(frame(2200, "lidar_only", []), {})
        self.assertEqual(p.held, 1)

    def test_lidar_only_same_track_is_held(self):
        # camera dropped: worker comes back as lidar_only UNKNOWN (track 5),
        # the truck is missing (outside the zone) -> both held, no UNKNOWN
        p = self.hold.plan(frame(2067, "lidar_only", [obj("lidar_only", [2])]),
                           {2: 5})
        self.assertEqual(p.held, 2)
        self.assertEqual([o["source"] for o in p.objects], ["fused", "fused"])
        self.assertTrue(all(o["held"] for o in p.objects))

    def test_unrelated_object_still_drawn(self):
        other = obj("lidar_only", [4])
        p = self.hold.plan(frame(2067, "lidar_only", [other]), {4: 11})
        self.assertEqual(p.held, 2)
        self.assertIn(other, p.objects)

    def test_camera_only_matched_by_box(self):
        cam = obj("camera_only", [], [102, 98, 152, 248])
        car = obj("camera_only", [], [400, 50, 460, 80], "car")
        p = self.hold.plan(frame(2067, "camera_only", [cam, car]), None)
        self.assertNotIn(cam, p.objects)          # shown by the held copy
        self.assertIn(car, p.objects)
        self.assertEqual(p.held, 2)

    def test_hold_ends_after_half_a_second(self):
        lone = obj("lidar_only", [2])
        p = self.hold.plan(frame(2500, "lidar_only", [lone]), {2: 5})
        self.assertEqual(p.held, 2)
        p = self.hold.plan(frame(2567, "lidar_only", [lone]), {2: 5})
        self.assertEqual(p.held, 0)
        self.assertEqual(p.objects, [lone])

    def test_timeout_keeps_previous_image(self):
        p = self.hold.plan(frame(2067, "timeout", []))
        self.assertEqual(p.kind, "keep")

    def test_full_frame_drawn_as_is_and_refreshes_memory(self):
        p = self.hold.plan(frame(2067, "full", [WORKER]), {3: 5})
        self.assertEqual(p.objects, [WORKER])
        p = self.hold.plan(frame(2133, "lidar_only", []), {})
        self.assertEqual(p.held, 1)              # only the worker now

    def test_box_iou(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(box_iou(None, [0, 0, 1, 1]), 0.0)


class OverlayDrawTest(unittest.TestCase):

    def test_held_box_dimmed_and_thin(self):
        img = np.zeros((400, 800, 3), np.uint8)
        a = draw_frame(img, [dict(WORKER)], None, None, 1.0)
        b = draw_frame(img, [dict(WORKER, held=True)], None, None, 1.0)
        # box edge pixel: full green vs dimmed green
        self.assertGreater(int(a[175, 100, 1]), int(b[175, 100, 1]))
        self.assertGreater(int(b[175, 100, 1]), 0)

    def test_notice_changes_middle(self):
        img = np.full((300, 500, 3), 128, np.uint8)
        draw_notice(img, "준비 중", "재생 시작 직후 2초")
        self.assertLess(int(img[150, 250].mean()), 128)   # dark box behind
        self.assertEqual(int(img[5, 5, 0]), 128)


if __name__ == "__main__":
    unittest.main()
