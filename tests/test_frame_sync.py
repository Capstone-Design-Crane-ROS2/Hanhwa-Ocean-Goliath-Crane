"""Unit tests for fusion/frame_sync.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fusion"))

from frame_sync import FrameAssembler  # noqa: E402

P = 33_333_333


def lidar(asm, cam, wall, objects=True, points=True):
    asm.add_sync(cam, cam + P, wall)
    if objects:
        asm.add_objects(cam + P, "objs", wall)
    if points:
        asm.add_points(cam + P, "pts", wall)


class FrameAssemblerTest(unittest.TestCase):

    def test_full_in_any_order(self):
        asm = FrameAssembler()
        asm.add_points(100 + P, "pts", 0.0)
        asm.add_objects(100 + P, "objs", 0.0)
        self.assertEqual(asm.poll(0.0), [])
        asm.add_detections(100, "dets", 0.1)
        self.assertEqual(asm.poll(0.1), [])   # sync missing
        asm.add_sync(100, 100 + P, 0.2)
        (frame,) = asm.poll(0.2)
        self.assertEqual((frame.status, frame.camera_stamp, frame.lidar_stamp),
                         ("full", 100, 100 + P))
        self.assertEqual((frame.detections, frame.objects, frame.points),
                         ("dets", "objs", "pts"))
        self.assertEqual(asm.pending, {})
        self.assertEqual(asm.lidar, {})

    def test_merge_skip_gives_camera_only(self):
        asm = FrameAssembler()
        asm.add_detections(100, "d100", 0.0)
        self.assertEqual(asm.poll(0.0), [])
        asm.add_detections(200, "d200", 0.1)
        lidar(asm, 200, 0.1)                  # later camera got its LiDAR
        frames = {f.camera_stamp: f for f in asm.poll(0.1)}
        self.assertEqual(frames[100].status, "camera_only")
        self.assertEqual(frames[100].reason, "merge skipped")
        self.assertEqual(frames[200].status, "full")

    def test_camera_drop_gives_lidar_only(self):
        asm = FrameAssembler()
        lidar(asm, 100, 0.0)
        self.assertEqual(asm.poll(0.0), [])   # camera may still come
        asm.add_detections(200, "d200", 0.1)
        frames = {f.camera_stamp: f for f in asm.poll(0.1)}
        self.assertEqual(frames[100].status, "lidar_only")
        self.assertEqual(frames[100].objects, "objs")

    def test_late_detection_is_not_a_second_frame(self):
        asm = FrameAssembler(max_wait_s=0.5)
        lidar(asm, 100, 0.0)
        (frame,) = asm.poll(0.6)               # detection did not come
        self.assertEqual(frame.status, "lidar_only")
        asm.add_detections(100, "late", 0.7)   # arrives just after
        lidar(asm, 200, 0.7)
        asm.add_detections(200, "d200", 0.7)
        frames = asm.poll(0.7)
        self.assertEqual([(f.camera_stamp, f.status) for f in frames],
                         [(200, "full")])
        self.assertEqual(asm.counts["late_input"], 1)

    def test_same_stamp_after_bag_loop_is_a_new_frame(self):
        asm = FrameAssembler(max_wait_s=0.5)
        lidar(asm, 100, 0.0)
        asm.add_detections(100, "d", 0.0)
        self.assertEqual(asm.poll(0.0)[0].status, "full")
        lidar(asm, 100, 3.0)                   # the bag starts again
        asm.add_detections(100, "d", 3.0)
        self.assertEqual([f.status for f in asm.poll(3.0)], ["full"])

    def test_timeout(self):
        asm = FrameAssembler(max_wait_s=0.5)
        asm.add_detections(100, "d", 0.0)
        self.assertEqual(asm.poll(0.4), [])
        (frame,) = asm.poll(0.6)
        self.assertEqual((frame.status, frame.reason), ("camera_only", "max_wait"))

    def test_eviction(self):
        asm = FrameAssembler(max_wait_s=100, max_frames=2)
        for k in range(3):
            asm.add_sync(k * 100, k * 100 + P, 0.0)   # LiDAR incomplete
        frames = asm.poll(0.0)
        self.assertEqual([(f.camera_stamp, f.reason) for f in frames],
                         [(0, "evicted")])
        self.assertEqual(asm.counts["timeout"], 1)

    def test_wall_times_reported(self):
        asm = FrameAssembler()
        asm.add_detections(100, "d", 1.0)
        lidar(asm, 100, 2.0)
        (frame,) = asm.poll(2.0)
        self.assertEqual(frame.walls["detections"], 1.0)
        self.assertEqual(frame.walls["objects"], 2.0)


if __name__ == "__main__":
    unittest.main()
