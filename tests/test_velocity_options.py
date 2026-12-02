"""Velocity options of the tracker / motion estimator.

C2 (TrackerParams.merge_return_restore_velocity, MotionParams.reset_size_on_
merge_return; default on): a track coming back from merge-aware coasting
does not keep the host's velocity it followed while hidden, and its size is
not compared with its pre-merge size.
A (TrackerParams / MotionParams size_change_noise_max_m; default 0 = off): a
box size change <= the limit is extra measurement noise instead of a
shape_jump velocity hold.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))

from object_motion import MotionEstimator, MotionParams  # noqa: E402
from object_tracker import ObjectTracker, TrackerParams  # noqa: E402

PERIOD_NS = 83_333_333


def obj(center, side, points=20):
    c = np.asarray(center, dtype=np.float64)
    size = np.array([side, side, 1.7])
    return SimpleNamespace(center_reference=c, size=size, point_count=points,
                           bbox_min=c - size / 2, bbox_max=c + size / 2)


def step(tracker, motion, k, objects):
    stamp = k * PERIOD_NS
    tracker.update(stamp, [o.center_reference for o in objects], "world",
                   boxes=[(o.bbox_min, o.bbox_max) for o in objects])
    return motion.update(tracker, stamp, objects) if motion else None


def merge_scenario(tracker_params=None, motion_params=None, return_side=0.5):
    """A and B stand 0.8 m apart; then for 1 s they form one cluster that is
    matched to B and moves +x at 0.6 m/s (B walks away while A, hidden in
    it, follows B); then A is measured again at its own, unchanged place. Returns (tracker, motion results of the return
    frame, A's track id, return frame index)."""
    tracker = ObjectTracker(tracker_params or TrackerParams())
    motion = MotionEstimator(motion_params or MotionParams())
    a = np.array([5.0, 0.0, 1.0])
    b = np.array([5.0, 0.8, 1.0])
    for k in range(15):                       # apart, both still
        step(tracker, motion, k, [obj(a, 0.5), obj(b, 0.5)])
    for k in range(15, 27):                   # one cluster at B, moving +x
        b = b + [0.05, 0.0, 0.0]
        merged = obj(b, 0.5)
        merged.bbox_min = np.minimum(a, b) - [0.4, 0.4, 0.85]
        merged.bbox_max = np.maximum(a, b) + [0.4, 0.4, 0.85]
        step(tracker, motion, k, [merged])
    a_id = next(iter(tracker.merged))         # A, hidden in B's cluster
    k = 27
    out = step(tracker, motion, k,
               [obj(a, return_side), obj(b + [0.05, 0.0, 0.0], 0.5)])
    return tracker, out, a_id, k


class RestoreOnReturnTest(unittest.TestCase):
    def test_return_restores_own_velocity(self):
        tracker, _, a_id, _ = merge_scenario()
        self.assertIn(a_id, tracker.returned)
        track = tracker.tracks[a_id]
        self.assertLess(np.linalg.norm(track.velocity[:2]), 0.2)
        # Re-estimated from its own measurements: large velocity sigma.
        self.assertGreater(track.velocity_covariance[0, 0], 1.0)

    def test_off_keeps_host_velocity(self):
        tracker, _, a_id, _ = merge_scenario(
            TrackerParams(merge_return_restore_velocity=False))
        self.assertGreater(np.linalg.norm(tracker.tracks[a_id].velocity[:2]),
                           0.3)

    def test_return_size_not_compared(self):
        # On return A's box is 0.6 m wider than before it was hidden.
        _, out, _, _ = merge_scenario(return_side=1.1)
        self.assertNotEqual(out[0].reason, "shape_jump")
        _, out, _, _ = merge_scenario(
            motion_params=MotionParams(reset_size_on_merge_return=False),
            return_side=1.1)
        self.assertEqual(out[0].reason, "shape_jump")


class SizeChangeNoiseTest(unittest.TestCase):
    def run_jump(self, limit, new_side, shift):
        tracker = ObjectTracker(TrackerParams(size_change_noise_max_m=limit))
        motion = MotionEstimator(MotionParams(size_change_noise_max_m=limit))
        for k in range(12):
            step(tracker, motion, k, [obj([5.0, 0.0, 1.0], 0.5)])
        out = step(tracker, motion, 12,
                   [obj([5.0 + shift, 0.0, 1.0], new_side)])
        tid = next(iter(tracker.tracks))
        return tracker.tracks[tid].position[0] - 5.0, out[0]

    def test_defaults_off(self):
        self.assertEqual(TrackerParams().size_change_noise_max_m, 0.0)
        self.assertEqual(MotionParams().size_change_noise_max_m, 0.0)
        self.assertTrue(TrackerParams().merge_return_restore_velocity)
        self.assertTrue(MotionParams().reset_size_on_merge_return)

    def test_small_change_is_noise_not_hold(self):
        # Side 0.5 -> 1.2 m (0.7 m), centre moved 0.35 m.
        moved_off, m_off = self.run_jump(0.0, 1.2, 0.35)
        moved_on, m_on = self.run_jump(1.0, 1.2, 0.35)
        self.assertEqual(m_off.reason, "shape_jump")
        self.assertNotEqual(m_on.reason, "shape_jump")
        self.assertLess(moved_on, moved_off)        # trusts the jump less

    def test_large_change_still_holds(self):
        # Side 0.5 -> 1.7 m (1.2 m > 1.0 m): a real split / merge.
        moved_off, m_off = self.run_jump(0.0, 1.7, 0.6)
        moved_on, m_on = self.run_jump(1.0, 1.7, 0.6)
        self.assertEqual(m_on.reason, "shape_jump")
        self.assertAlmostEqual(moved_on, moved_off)

    def test_params_validated(self):
        with self.assertRaises(ValueError):
            TrackerParams(size_change_noise_max_m=-1.0)
        with self.assertRaises(ValueError):
            MotionParams(size_change_noise_max_m=float("nan"))


if __name__ == "__main__":
    unittest.main()
