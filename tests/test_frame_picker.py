"""camera/frame_picker.py: LiDAR-paired camera images first, stamp order."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "camera"))

from frame_picker import FramePicker  # noqa: E402


class FramePickerTest(unittest.TestCase):

    def test_paired_image_waits_for_sync_then_is_detected(self):
        p = FramePicker(sync_wait_s=0.2)
        p.add_image(100, "a", now=0.0)
        item, dropped, wait = p.pick(now=0.01)
        self.assertIsNone(item)
        self.assertAlmostEqual(wait, 0.19)
        p.add_sync(100)
        self.assertEqual(p.pick(now=0.02), ("a", [], None))
        self.assertEqual(p.counts["paired"], 1)

    def test_sync_before_image(self):
        p = FramePicker()
        p.add_sync(100)
        p.add_image(100, "a", now=0.0)
        self.assertEqual(p.pick(now=0.0)[0], "a")

    def test_unpaired_images_skipped_while_busy_paired_kept(self):
        # 30 Hz camera, scan every third frame; worker was busy for 4 frames.
        p = FramePicker()
        for i, stamp in enumerate((100, 133, 166, 200)):
            p.add_image(stamp, stamp, now=0.033 * i)
        p.add_sync(100)
        p.add_sync(200)
        self.assertEqual(p.pick(now=0.2), (100, [], None))
        # 133 and 166 are unpaired (a later stamp, 200, is synced): skipped.
        self.assertEqual(p.pick(now=0.2), (200, [133, 166], None))
        self.assertEqual(p.counts["skipped_unpaired"], 2)

    def test_unpaired_detected_when_idle(self):
        # 133 is known unpaired (166 is synced) and is the only image.
        p = FramePicker()
        p.add_image(133, "b", now=0.0)
        p.add_sync(166)
        self.assertEqual(p.pick(now=0.0), ("b", [], None))
        self.assertEqual(p.counts["unpaired"], 1)

    def test_no_sync_times_out(self):
        # No merge_sync at all (e.g. LiDAR missing): images still detected,
        # at most sync_wait_s late, never a backlog.
        p = FramePicker(sync_wait_s=0.2)
        p.add_image(100, "a", now=0.0)
        p.add_image(133, "b", now=0.033)
        self.assertIsNone(p.pick(now=0.1)[0])
        self.assertEqual(p.pick(now=0.21), (None, [100], 0.2 - (0.21 - 0.033)))
        self.assertEqual(p.pick(now=0.3), ("b", [], None))
        self.assertEqual(p.counts["sync_timeout"], 1)

    def test_buffer_limit_and_stamp_going_back(self):
        p = FramePicker(buffer_size=2)
        self.assertEqual(p.add_image(1, "a", 0.0), [])
        p.add_image(2, "b", 0.0)
        self.assertEqual(p.add_image(3, "c", 0.0), [1])
        p.add_sync(3)
        # Bag loop: stamps restart; old images and syncs are forgotten.
        self.assertEqual(p.add_image(0, "z", 0.1), [2, 3])
        self.assertIsNone(p.latest_sync)
        p.add_sync(0)
        self.assertEqual(p.pick(now=0.1)[0], "z")


if __name__ == "__main__":
    unittest.main()
