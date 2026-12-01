"""Optional velocity validity preset v4 (object_motion.validity_preset):
footprint trend instead of range, transient hold at start / stop."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))

from object_motion import (  # noqa: E402
    MotionEstimator,
    MotionParams,
    validity_preset,
)
from object_tracker import ObjectTracker  # noqa: E402
from test_object_motion import box, stamps  # noqa: E402


def walk(params, gait=0.0, stop_at=None, n=60, speed=1.2):
    """Person walking -x at speed; footprint edge oscillates by +-gait
    (step period 1 s); optional stop at frame stop_at."""
    times = stamps(n, [100.0])
    tracker, motion = ObjectTracker(), MotionEstimator(params)
    out, x = [], 20.0
    for k, t in enumerate(times):
        moving = stop_at is None or k < stop_at
        edge = 0.6 + gait * np.sin(2 * np.pi * k / 10)
        obj = box((x, 0.0, 0.9), (edge, 0.5, 1.8))
        tracker.update(t, [obj.center_reference], "world")
        out.append(motion.update(tracker, t, [obj])[0])
        if moving:
            x -= speed * 0.1
    return out


class PresetTest(unittest.TestCase):
    def test_v0_is_default(self):
        self.assertEqual(validity_preset("v0"), MotionParams())

    def test_v4_values(self):
        p = validity_preset("v4")
        self.assertTrue(p.shape_change_trend)
        self.assertEqual((p.transient_window_s, p.transient_mismatch,
                          p.transient_min_samples, p.size_jump_min_m),
                         (0.4, 0.3, 4, 0.8))
        with self.assertRaises(ValueError):
            validity_preset("v9")

    def test_trend_passes_gait_range_does_not(self):
        # edge varies 0.6 +- 0.3 m (range 0.6 > 0.5 m): v0 shape_changing
        v0 = walk(MotionParams(), gait=0.3)[20:]
        trend = walk(MotionParams(shape_change_trend=True), gait=0.3)[20:]
        self.assertTrue(all(m.reason == "shape_changing" for m in v0))
        self.assertTrue(all(m.state == "moving" for m in trend))

    def test_transient_holds_after_stop(self):
        v0 = walk(MotionParams(), stop_at=40)
        v4 = walk(validity_preset("v4"), stop_at=40)
        self.assertEqual(v0[38].state, "moving")
        self.assertEqual(v4[38].state, "moving")
        # stop at frame 40 (last move 39 -> 40): v0 keeps publishing the
        # decaying Kalman speed as "moving" up to frame 46 (1.02-0.48 m/s);
        # v4 holds it from the 2nd frame after the stop
        after = range(42, 47)
        self.assertTrue(all(v0[k].state == "moving" for k in after))
        self.assertTrue(all(v4[k].reason == "transient" for k in after))

    def test_rejects_long_transient_window(self):
        with self.assertRaises(ValueError):
            MotionParams(transient_window_s=2.0)


if __name__ == "__main__":
    unittest.main()
