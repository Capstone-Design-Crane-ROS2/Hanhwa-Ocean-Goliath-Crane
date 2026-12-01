"""Moving crane: boundary / exclusion zones carried with the crane pose,
crane velocity from successive poses, relative-velocity TTC.

Plane x = 0 at the reference pose (sensor at x = -2, yaw 180 deg as in the
2nd dataset), objects come from +x. The crane drives +x.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))

from crane_boundary import (  # noqa: E402
    CraneMotionEstimator,
    CraneMotionParams,
    CraneMount,
    CraneState,
    ExclusionZone,
    PlaneBoundary,
    Pose2D,
    yaw_of_quaternion,
)
from object_motion import (  # noqa: E402
    MotionEstimator,
    TtcParams,
    assess_boundary,
    model_info,
)
from object_tracker import ObjectTracker  # noqa: E402
from test_object_motion import box, stamps, trajectory  # noqa: E402

NS = 1_000_000_000
REF = Pose2D(-2.0, 0.0, math.pi)
PLANE = PlaneBoundary((0.0, 0.0), (1.0, 0.0))
ZONE = ExclusionZone((-20.0, -5.0, 4.5), (0.0, 5.0, 12.0))


def at_travel(travel, yaw=math.pi):
    return Pose2D(REF.x + travel, REF.y, yaw)


class MountTest(unittest.TestCase):
    def test_reference_pose_is_identity(self):
        mount = CraneMount(PLANE, REF, (ZONE,))
        plane, zones = mount.at(REF)
        np.testing.assert_allclose(plane.point, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(plane.normal(), [1.0, 0.0], atol=1e-12)
        self.assertEqual(zones[0].describe(), ZONE.describe())

    def test_translation_moves_plane_and_zone(self):
        mount = CraneMount(PLANE, REF, (ZONE,))
        plane, zones = mount.at(at_travel(5.0))
        np.testing.assert_allclose(plane.point, [5.0, 0.0], atol=1e-9)
        # object box 3..4 m: 3 m from the fixed face, -2 m (inside) now
        self.assertAlmostEqual(PLANE.distance((3, -1, 0), (4, 1, 1)), 3.0)
        self.assertAlmostEqual(plane.distance((3, -1, 0), (4, 1, 1)), -2.0)
        # crane structure 1 m behind the moved face is excluded, not before
        self.assertTrue(zones[0].contains((4.0, 0.0, 6.0)))
        self.assertFalse(ZONE.contains((4.0, 0.0, 6.0)))
        self.assertFalse(zones[0].contains((4.0, 0.0, 1.0)))   # ground obj
        self.assertEqual(zones[0].describe()["min"], [-15.0, -5.0, 4.5])

    def test_rotation_turns_normal(self):
        mount = CraneMount(PLANE, REF, (ZONE,))
        # crane turned +90 deg about its sensor at the reference position
        plane, zones = mount.at(Pose2D(REF.x, REF.y, math.pi * 1.5))
        np.testing.assert_allclose(plane.normal(), [0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(plane.point, [-2.0, 2.0], atol=1e-9)
        self.assertEqual(zones[0].describe()["yaw_deg"], 90.0)

    def test_yaw_of_quaternion(self):
        # 2nd dataset OS1_A: yaw 180, pitch -20 deg
        q = (0.17364817766693036, 0.0, 0.9848077530122081, 0.0)
        self.assertAlmostEqual(abs(yaw_of_quaternion(q)), math.pi, places=6)
        self.assertAlmostEqual(yaw_of_quaternion((0, 0, 0, 1)), 0.0)


class CraneMotionEstimatorTest(unittest.TestCase):
    def feed(self, est, times, speed=0.45):
        out = []
        for t in times:
            out.append(est.update(t, at_travel(speed * (t - times[0]) / NS)))
        return out

    def test_unknown_until_span_then_velocity(self):
        est = CraneMotionEstimator()
        times = [10 * NS + k * 100_000_000 for k in range(10)]
        states = self.feed(est, times)
        self.assertFalse(states[0].known)
        self.assertFalse(states[0].static)
        for state in states[1:]:
            self.assertTrue(state.known)
            np.testing.assert_allclose(state.velocity, [0.45, 0.0],
                                       atol=1e-6)

    def test_static_pose_is_exactly_static(self):
        est = CraneMotionEstimator()
        for k in range(5):
            state = est.update(10 * NS + k * 100_000_000, REF)
        self.assertTrue(state.static)
        self.assertEqual(state.velocity.tolist(), [0.0, 0.0])

    def test_jitter_below_still_speed_is_static(self):
        est = CraneMotionEstimator()
        rng = np.random.default_rng(0)
        for k in range(10):
            state = est.update(10 * NS + k * 100_000_000,
                               Pose2D(REF.x + rng.normal(0, 1e-4), 0.0,
                                      math.pi))
        self.assertTrue(state.static)

    def test_gap_backwards_and_jump_restart(self):
        est = CraneMotionEstimator(CraneMotionParams(max_gap_s=0.5))
        times = [10 * NS + k * 100_000_000 for k in range(5)]
        self.feed(est, times)
        # 2 s gap -> new window, unknown for one sample
        self.assertFalse(est.update(13 * NS, at_travel(5.0)).known)
        self.assertEqual(est.resets, 1)
        # stamp going back (bag restart)
        self.assertFalse(est.update(9 * NS, at_travel(0.0)).known)
        self.assertEqual(est.resets, 2)
        est.update(9 * NS + 100_000_000, at_travel(0.045))
        # 10 m jump in 0.1 s (bad TF): outlier, start over
        self.assertFalse(
            est.update(9 * NS + 200_000_000, at_travel(10.0)).known)
        self.assertEqual(est.outliers, 1)

    def test_window_drops_old_poses(self):
        est = CraneMotionEstimator(CraneMotionParams(window_s=0.3))
        t0 = 10 * NS
        for k in range(10):                      # 1 m/s, then stop
            est.update(t0 + k * 100_000_000, at_travel(0.1 * k))
        for k in range(10, 15):
            state = est.update(t0 + k * 100_000_000, at_travel(0.9))
        self.assertTrue(state.static)


class RelativeTtcTest(unittest.TestCase):
    def run_frames(self, start, velocity, crane_speed, count=40):
        """Tracked object + crane driving +x at crane_speed from REF."""
        times = stamps(count, [100.0])
        boxes = trajectory(start, velocity, times, size=(1.0, 1.0, 1.8))
        tracker, motion = ObjectTracker(), MotionEstimator()
        est = CraneMotionEstimator()
        mount = CraneMount(PLANE, REF, (ZONE,))
        out = []
        for t, obj in zip(times, boxes):
            travel = crane_speed * (t - times[0]) / NS
            pose = at_travel(travel)
            crane = est.update(t, pose)
            plane, zones = mount.at(pose)
            tracker.update(t, [obj.center_reference], "world")
            m = motion.update(tracker, t, [obj])[0]
            r = assess_boundary(m, obj.bbox_min, obj.bbox_max,
                                obj.center_reference, plane, TtcParams(),
                                crane, zones)
            out.append((m, r, travel, crane))
        return out

    def test_stationary_person_gets_ttc_from_crane(self):
        frames = self.run_frames((6.0, 0.0, 0.9), (0.0, 0.0, 0.0), 0.45)
        m, r, travel, crane = frames[-1]
        self.assertEqual(m.state, "stationary")
        self.assertEqual(r.status, "valid")
        self.assertAlmostEqual(r.closing_speed, 0.45, delta=0.05)
        distance = 5.5 - travel                  # box face 5.5 m at start
        self.assertAlmostEqual(r.distance, distance, delta=1e-6)
        self.assertAlmostEqual(r.ttc, distance / 0.45, delta=1.0)

    def test_uncertain_stationary_velocity_does_not_hide_crane(self):
        # standing person, Kalman sigma 0.5 m/s (S10 W_left: 0.45-0.6)
        from object_motion import ObjectMotion
        cov = np.eye(2) * 0.5 ** 2
        person = ObjectMotion(5, "stationary", None, True,
                              np.array([0.01, -0.05]), cov, 0.05, 0.5,
                              np.zeros(2), 10.0, 0.0)
        plane = PlaneBoundary((5.0, 0.0), (1.0, 0.0))
        r = assess_boundary(person, (9.0, -0.3, 0.0), (9.5, 0.3, 1.8),
                            (9.25, 0.0, 0.9), plane, TtcParams(),
                            CraneState((0.45, 0.0)))
        self.assertEqual(r.status, "valid")
        self.assertAlmostEqual(r.closing_speed, 0.45)
        self.assertAlmostEqual(r.ttc, 4.0 / 0.45, places=2)
        self.assertAlmostEqual(r.closing_speed_std, 0.5)
        self.assertIsNone(r.ttc_range[1])
        # crane slower than min_closing_speed: no TTC
        r = assess_boundary(person, (9.0, -0.3, 0.0), (9.5, 0.3, 1.8),
                            (9.25, 0.0, 0.9), plane, TtcParams(),
                            CraneState((0.2, 0.0)))
        self.assertEqual(r.status, "not_approaching")
        # crane driving away
        r = assess_boundary(person, (9.0, -0.3, 0.0), (9.5, 0.3, 1.8),
                            (9.25, 0.0, 0.9), plane, TtcParams(),
                            CraneState((-0.45, 0.0)))
        self.assertEqual(r.direction, "receding")
        self.assertEqual(r.status, "not_approaching")
        # moving object keeps the sigma test (sigma 0.5 > closing 0.45)
        walker = ObjectMotion(5, "moving", None, True, np.array([0.0, 1.0]),
                              cov, 1.0, 0.5, np.zeros(2), 10.0, 0.0)
        r = assess_boundary(walker, (9.0, -0.3, 0.0), (9.5, 0.3, 1.8),
                            (9.25, 0.0, 0.9), plane, TtcParams(),
                            CraneState((0.45, 0.0)))
        self.assertEqual(r.status, "not_approaching")

    def test_same_person_static_crane_has_no_ttc(self):
        m, r, _, crane = self.run_frames((6.0, 0.0, 0.9), (0, 0, 0), 0.0)[-1]
        self.assertTrue(crane.static)
        self.assertEqual(r.status, "not_approaching")

    def test_object_moving_with_crane_is_not_approaching(self):
        # walks +x at crane speed: constant distance, closing ~0
        m, r, _, _ = self.run_frames((8.0, 0.0, 0.9), (0.45, 0, 0), 0.45)[-1]
        self.assertEqual(r.status, "not_approaching")
        self.assertIn(r.direction, ("steady",))

    def test_receding_faster_than_crane_has_no_ttc(self):
        m, r, _, _ = self.run_frames((8.0, 0.0, 0.9), (1.2, 0, 0), 0.45)[-1]
        self.assertEqual(r.direction, "receding")
        self.assertIsNone(r.ttc)

    def test_approaching_object_adds_crane_speed(self):
        m, r, _, _ = self.run_frames((15.0, 0.0, 0.9), (-1.0, 0, 0),
                                     0.45)[-1]
        self.assertEqual(r.status, "valid")
        self.assertAlmostEqual(r.closing_speed, 1.45, delta=0.1)

    def test_unknown_crane_velocity_gives_velocity_unknown(self):
        times = stamps(30, [100.0])
        boxes = trajectory((6.0, 0.0, 0.9), (0, 0, 0), times)
        tracker, motion = ObjectTracker(), MotionEstimator()
        for t, obj in zip(times, boxes):
            tracker.update(t, [obj.center_reference], "world")
            m = motion.update(tracker, t, [obj])[0]
        self.assertTrue(m.valid)
        r = assess_boundary(m, obj.bbox_min, obj.bbox_max,
                            obj.center_reference, PLANE, TtcParams(),
                            CraneState(known=False))
        self.assertEqual(r.status, "velocity_unknown")
        self.assertIsNone(r.closing_speed)
        self.assertAlmostEqual(r.distance, 5.0)   # default 2 m box

    def test_crane_structure_moves_into_exclusion(self):
        # structure 3 m behind the face at 7 m height, carried by the crane
        frames = []
        tracker, motion = ObjectTracker(), MotionEstimator()
        est, mount = CraneMotionEstimator(), CraneMount(PLANE, REF, (ZONE,))
        for k, t in enumerate(stamps(30, [100.0])):
            travel = 0.45 * k * 0.1
            obj = box((-3.0 + travel, 0.0, 7.0), (2.0, 2.0, 1.0))
            pose = at_travel(travel)
            plane, zones = mount.at(pose)
            tracker.update(t, [obj.center_reference], "world")
            m = motion.update(tracker, t, [obj])[0]
            frames.append(assess_boundary(
                m, obj.bbox_min, obj.bbox_max, obj.center_reference, plane,
                TtcParams(), est.update(t, pose), zones).status)
        self.assertEqual(set(frames), {"excluded"})


class StaticCompatibilityTest(unittest.TestCase):
    def test_default_crane_output_unchanged(self):
        info = model_info(PLANE, MotionEstimator().params, TtcParams())
        self.assertEqual(info["crane_boundary_model"]["crane_motion"],
                         "static_assumed")
        self.assertIn("crane assumed static",
                      info["crane_boundary_model"]["note"])

    def test_tf_source_info(self):
        info = model_info(PLANE, MotionEstimator().params, TtcParams(),
                          CraneState((0.45, 0.0)),
                          crane_source={"source": "tf"})
        motion = info["crane_boundary_model"]["crane_motion"]
        self.assertEqual(motion["velocity_xy"], [0.45, 0.0])
        self.assertTrue(motion["known"])
        info = model_info(PLANE, MotionEstimator().params, TtcParams(),
                          CraneState(known=False),
                          crane_source={"source": "tf"})
        self.assertIsNone(
            info["crane_boundary_model"]["crane_motion"]["velocity_xy"])

    def test_static_crane_state_equals_default(self):
        # same frames, crane=None vs CraneState() vs estimator on a fixed
        # pose: identical TTC results
        times = stamps(50)
        boxes = trajectory((15.0, 1.0, 1.0), (-1.5, 0.0, 0.0), times)
        results = []
        for mode in ("none", "default", "estimator"):
            tracker, motion = ObjectTracker(), MotionEstimator()
            est = CraneMotionEstimator()
            rows = []
            for t, obj in zip(times, boxes):
                tracker.update(t, [obj.center_reference], "world")
                m = motion.update(tracker, t, [obj])[0]
                crane = {"none": None, "default": CraneState(),
                         "estimator": est.update(t, REF)}[mode]
                if mode == "estimator" and not crane.known:
                    crane = CraneState()   # first frame only
                r = assess_boundary(m, obj.bbox_min, obj.bbox_max,
                                    obj.center_reference, PLANE,
                                    TtcParams(), crane)
                rows.append((r.status, r.ttc, r.closing_speed))
            results.append(rows)
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])


if __name__ == "__main__":
    unittest.main()
