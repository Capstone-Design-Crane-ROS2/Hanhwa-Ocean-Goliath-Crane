"""Unit tests for fusion/tf_lookup.py (TF at a stamp, LiDAR node rule)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))

import tf2_ros  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402

from tf_lookup import EXACT, LATEST, lookup_at, pose_parts  # noqa: E402

S = 1_000_000_000


def tf(stamp_ns, x, child="OS1_A"):
    msg = TransformStamped()
    msg.header.frame_id = "world"
    msg.header.stamp.sec = stamp_ns // S
    msg.header.stamp.nanosec = stamp_ns % S
    msg.child_frame_id = child
    msg.transform.translation.x = float(x)
    msg.transform.rotation.w = 1.0
    return msg


class LookupTest(unittest.TestCase):

    def setUp(self):
        self.buffer = tf2_ros.Buffer()
        for k in range(5):                     # 10 Hz, x = 154 + 0.045 k
            self.buffer.set_transform(tf(100 * S + k * S // 10,
                                         154.0 + 0.045 * k), "test")

    def test_exact_and_interpolated(self):
        stamped, kind = lookup_at(self.buffer, "world", "OS1_A",
                                  100 * S + S // 10)
        self.assertEqual(kind, EXACT)
        self.assertAlmostEqual(pose_parts(stamped)[1][0], 154.045)
        stamped, _ = lookup_at(self.buffer, "world", "OS1_A",
                               100 * S + S // 20)
        self.assertAlmostEqual(pose_parts(stamped)[1][0], 154.0225)

    def test_latest_within_age(self):
        stamped, kind = lookup_at(self.buffer, "world", "OS1_A",
                                  100 * S + 4 * S // 10 + S // 20, 0.1)
        self.assertEqual(kind, LATEST)
        self.assertAlmostEqual(pose_parts(stamped)[1][0], 154.18)

    def test_too_old_raises(self):
        with self.assertRaises(tf2_ros.TransformException):
            lookup_at(self.buffer, "world", "OS1_A", 101 * S, 0.1)

    def test_unknown_frame_raises(self):
        with self.assertRaises(tf2_ros.TransformException):
            lookup_at(self.buffer, "world", "camera_A", 100 * S)

    def test_static_answers_any_stamp(self):
        self.buffer.set_transform_static(tf(0, 396.88, "camera_A"), "test")
        for stamp in (5 * S, 19554 * S + 633333333):
            stamped, kind = lookup_at(self.buffer, "world", "camera_A", stamp)
            self.assertEqual(kind, EXACT)
            self.assertAlmostEqual(pose_parts(stamped)[1][0], 396.88)


if __name__ == "__main__":
    unittest.main()
