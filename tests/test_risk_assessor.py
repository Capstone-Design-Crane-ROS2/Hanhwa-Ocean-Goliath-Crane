"""Risk levels, exceptions and hysteresis on hand-made /lidar/objects frames.

Frames use the field layout of lidar/object_messages.py + object_motion.py
(motion, crane_boundary, predicted_tracks, crane_boundary_model). Default
thresholds (development values): WARNING TTC <= 3 s or distance <= 2 m;
CAUTION TTC <= 6 s, distance <= 5 m, or uncertain velocity and distance <=
8 m. WARNING is raised immediately, CAUTION after 2 consecutive frames.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "risk"))
sys.path.insert(0, str(ROOT / "lidar"))

from risk_assessor import (  # noqa: E402
    CAUTION,
    FAULT_CODE,
    LEVEL_CODES,
    InputWatchdog,
    NORMAL,
    TTC_STATUSES,
    WARNING,
    RiskAssessor,
    RiskParams,
    evaluate_object,
)

S = 1_000_000_000
DT = 100_000_000  # 0.1 s


def obj(distance, ttc=None, status=None, state="moving", track_id=1,
        oid=0, closing=1.0, ttc_range=None):
    """One /lidar/objects entry. status defaults from ttc / distance."""
    valid = state != "unknown"
    if status is None:
        if distance <= 0:
            status = "inside_boundary"
        elif ttc is not None:
            status = "valid"
        elif not valid:
            status = "velocity_unknown"
        else:
            status = "not_approaching"
    return {
        "id": oid,
        "track_id": track_id,
        "distance_m": 30.0,  # sensor distance: must never be used
        "center_reference": [0.0, 0.0, 0.0],
        "motion": {
            "state": state, "valid": valid,
            "reason": None if valid else "initializing",
            "measured": True,
            "velocity_mps": [-closing, 0.0] if valid else None,
            "speed_mps": closing if valid else None,
        },
        "crane_boundary": {
            "distance_m": distance,
            "closing_speed_mps": closing if valid else None,
            "direction": "approaching" if ttc is not None else "steady",
            "ttc_s": ttc if status == "valid" else None,
            "ttc_range_s": ttc_range,
            "ttc_status": status,
        },
    }


def predicted(distance, since, ttc=None, track_id=9):
    entry = obj(distance, ttc=ttc, track_id=track_id)
    entry.pop("id")
    entry["since_update_s"] = since
    entry["motion"]["measured"] = False
    return entry


def frame(stamp, objects=(), tracks=(), world=True):
    return {
        "schema": "lidar-objects-v1",
        "stamp_ns": stamp,
        "frame_id": "OS1_A",
        "reference_frame": "world" if world else "OS1_A",
        "gravity_aligned": world,
        "objects": list(objects),
        "motion_model": {},
        "crane_boundary_model": {"max_ttc_s": 10.0},
        "predicted_tracks": list(tracks),
    }


class ObjectLevelTest(unittest.TestCase):
    def level(self, entry, params=None):
        return evaluate_object(entry, params or RiskParams()).level

    def test_ttc_warning_and_caution(self):
        self.assertEqual(self.level(obj(20.0, ttc=2.9)), WARNING)
        self.assertEqual(self.level(obj(20.0, ttc=3.0)), WARNING)
        self.assertEqual(self.level(obj(20.0, ttc=3.1)), CAUTION)
        self.assertEqual(self.level(obj(20.0, ttc=6.0)), CAUTION)
        self.assertEqual(self.level(obj(20.0, ttc=6.1)), NORMAL)

    def test_distance_warning_and_caution(self):
        self.assertEqual(self.level(obj(1.5)), WARNING)
        self.assertEqual(self.level(obj(2.0)), WARNING)
        self.assertEqual(self.level(obj(4.9)), CAUTION)
        self.assertEqual(self.level(obj(5.1)), NORMAL)

    def test_uses_crane_distance_not_sensor_distance(self):
        entry = obj(20.0)
        entry["distance_m"] = 1.0   # sensor distance, ignored
        self.assertEqual(self.level(entry), NORMAL)

    def test_null_ttc_is_not_zero(self):
        for status in ("beyond_range", "not_approaching"):
            risk = evaluate_object(obj(20.0, status=status), RiskParams())
            self.assertEqual(risk.level, NORMAL, status)
            self.assertIsNone(risk.ttc_s)

    def test_ttc_ignored_unless_valid(self):
        entry = obj(20.0, ttc=1.0)
        entry["crane_boundary"]["ttc_status"] = "beyond_range"
        self.assertEqual(self.level(entry), NORMAL)

    def test_velocity_unknown(self):
        self.assertEqual(self.level(obj(7.5, state="unknown")), CAUTION)
        self.assertEqual(self.level(obj(8.5, state="unknown")), NORMAL)
        # Valid but slow velocity: no uncertain-velocity rule at 7.5 m.
        self.assertEqual(self.level(obj(7.5, state="stationary")), NORMAL)

    def test_track_id_null_uses_distance(self):
        entry = obj(1.0, state="unknown", track_id=None)
        risk = evaluate_object(entry, RiskParams())
        self.assertEqual(risk.level, WARNING)
        self.assertIsNone(risk.track_id)
        self.assertEqual(self.level(obj(6.0, state="unknown",
                                        track_id=None)), CAUTION)

    def test_inside_boundary_and_within_margin(self):
        self.assertEqual(self.level(obj(-0.5)), WARNING)
        self.assertEqual(self.level(obj(0.5, status="within_margin")),
                         WARNING)

    def test_excluded(self):
        risk = evaluate_object(obj(-3.0, status="excluded"), RiskParams())
        self.assertTrue(risk.excluded)
        self.assertIsNone(risk.level)

    def test_reasons(self):
        risk = evaluate_object(obj(1.0, ttc=0.5), RiskParams())
        self.assertEqual(risk.reasons,
                         ["ttc_le_t_warn", "distance_le_d_warn"])

    def test_status_set_matches_object_motion(self):
        from object_motion import TTC_STATUSES as MOTION_STATUSES
        self.assertEqual(set(TTC_STATUSES), set(MOTION_STATUSES))

    def test_params_validation(self):
        with self.assertRaises(ValueError):
            RiskParams(t_warn_s=7.0)
        with self.assertRaises(ValueError):
            RiskParams(d_warn_m=6.0)
        with self.assertRaises(ValueError):
            RiskParams(raise_frames_warning=0)
        with self.assertRaises(ValueError):
            RiskParams(clear_hold_s=-1.0)


class SystemLevelTest(unittest.TestCase):
    def test_highest_level_and_dominant(self):
        risk = RiskAssessor()
        state = risk.assess(frame(S, [
            obj(4.0, oid=0, track_id=1),             # CAUTION by distance
            obj(15.0, ttc=2.0, oid=1, track_id=2),   # WARNING by TTC
            obj(1.5, oid=2, track_id=3),             # WARNING by distance
        ]))
        self.assertEqual(state["level"], "WARNING")
        self.assertEqual(state["level_code"], WARNING)
        # Same level: the one with a (shorter) TTC wins.
        self.assertEqual(state["dominant"]["track_id"], 2)
        self.assertEqual(state["counts"]["warning"], 2)
        self.assertEqual(state["counts"]["caution"], 1)
        self.assertIn("ttc_le_t_warn", state["reasons"])

    def test_dominant_tie_shorter_ttc(self):
        state = RiskAssessor().assess(frame(S, [
            obj(15.0, ttc=2.5, oid=0, track_id=1),
            obj(15.0, ttc=1.5, oid=1, track_id=2),
        ]))
        self.assertEqual(state["dominant"]["track_id"], 2)

    def test_excluded_never_raises(self):
        state = RiskAssessor().assess(frame(S, [
            obj(-2.0, status="excluded", oid=0),
            obj(30.0, oid=1, track_id=2),
        ]))
        self.assertEqual(state["level"], "NORMAL")
        self.assertEqual(state["counts"]["excluded"], 1)
        self.assertEqual(state["dominant"]["track_id"], 2)

    def test_empty_frame(self):
        state = RiskAssessor().assess(frame(S))
        self.assertEqual(state["level"], "NORMAL")
        self.assertIsNone(state["dominant"])
        self.assertEqual(state["reasons"], ["no_condition_met"])

    def test_json_serializable(self):
        state = RiskAssessor().assess(frame(S, [obj(1.0)],
                                            [predicted(1.0, 0.2)]))
        json.dumps(state)
        for key in ("schema", "stamp_ns", "level", "level_code", "fault",
                    "dominant", "objects", "thresholds", "reasons",
                    "hysteresis", "predicted_tracks", "counts"):
            self.assertIn(key, state)
        self.assertEqual(state["schema"], "crane-risk-v1")


class FaultTest(unittest.TestCase):
    def test_not_world_frame(self):
        state = RiskAssessor().assess(frame(S, [obj(30.0)], world=False))
        self.assertEqual(state["level"], "FAULT")
        self.assertEqual(state["level_code"], FAULT_CODE)
        self.assertEqual(state["fault"]["reason"], "not_world_frame")

    def test_object_not_world_frame(self):
        state = RiskAssessor().assess(frame(S, [
            obj(30.0, status="not_world_frame")]))
        self.assertEqual(state["fault"]["reason"], "not_world_frame")

    def test_missing_motion_fields(self):
        f = frame(S, [obj(30.0)])
        del f["crane_boundary_model"]
        self.assertEqual(RiskAssessor().assess(f)["fault"]["reason"],
                         "missing_motion_fields")
        f = frame(S, [obj(30.0)])
        del f["objects"][0]["crane_boundary"]
        self.assertEqual(RiskAssessor().assess(f)["fault"]["reason"],
                         "missing_motion_fields")

    def test_stale_fault_message(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(1.0)]))
        state = risk.fault_state("stale_input", S, {"since_last_input_s": 0.7})
        self.assertEqual(state["level"], "FAULT")
        self.assertEqual(state["fault"]["reason"], "stale_input")
        # The held level is reported and kept.
        self.assertEqual(state["hysteresis"]["held_level"], "WARNING")
        json.dumps(state)

    def test_fault_keeps_hysteresis(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(1.0)]))
        risk.assess(frame(S + DT, [obj(30.0)], world=False))
        state = risk.assess(frame(S + 2 * DT, [obj(30.0)]))
        self.assertEqual(state["level"], "WARNING")   # still held


class HysteresisTest(unittest.TestCase):
    def run_levels(self, risk, distances, start=S, dt=DT):
        levels = []
        for k, d in enumerate(distances):
            objects = [] if d is None else [obj(d)]
            levels.append(risk.assess(frame(start + k * dt, objects))["level"])
        return levels

    def test_warning_immediate(self):
        levels = self.run_levels(RiskAssessor(), [30.0, 1.0])
        self.assertEqual(levels, ["NORMAL", "WARNING"])

    def test_caution_needs_two_frames(self):
        levels = self.run_levels(RiskAssessor(), [30.0, 4.0, 4.0])
        self.assertEqual(levels, ["NORMAL", "NORMAL", "CAUTION"])
        # A one-frame CAUTION blip never raises the level.
        levels = self.run_levels(RiskAssessor(), [30.0, 4.0, 30.0, 4.0, 30.0])
        self.assertTrue(all(lv == "NORMAL" for lv in levels))

    def test_raise_frames_parameter(self):
        risk = RiskAssessor(RiskParams(raise_frames_warning=2,
                                       raise_frames_caution=1))
        levels = self.run_levels(risk, [30.0, 1.0, 1.0])
        # First WARNING frame counts as CAUTION (raise_frames_caution=1).
        self.assertEqual(levels, ["NORMAL", "CAUTION", "WARNING"])
        risk = RiskAssessor(RiskParams(raise_frames_warning=2,
                                       raise_frames_caution=3))
        levels = self.run_levels(risk, [1.0, 30.0, 1.0, 1.0])
        self.assertEqual(levels, ["NORMAL", "NORMAL", "NORMAL", "WARNING"])

    def test_lowering_waits_clear_hold(self):
        risk = RiskAssessor()
        # WARNING at t=0, safe from t=0.1 s on.
        levels = self.run_levels(risk, [1.0] + [30.0] * 25)
        self.assertEqual(levels[0], "WARNING")
        # Clear since 0.1 s -> lowered at 2.1 s (frame 21), not before.
        self.assertTrue(all(lv == "WARNING" for lv in levels[:21]))
        self.assertEqual(levels[21], "NORMAL")

    def test_flicker_does_not_toggle(self):
        risk = RiskAssessor()
        distances = [1.0, 30.0] * 10
        levels = self.run_levels(risk, distances)
        self.assertTrue(all(lv == "WARNING" for lv in levels))

    def test_clear_margin(self):
        risk = RiskAssessor()
        # 2.5 m is above d_warn (2) but inside d_warn + margin (3): the
        # level does not drop to CAUTION however long it lasts.
        levels = self.run_levels(risk, [1.0] + [2.5] * 40)
        self.assertTrue(all(lv == "WARNING" for lv in levels))
        # 3.5 m: CAUTION after the hold.
        risk = RiskAssessor()
        levels = self.run_levels(risk, [1.0] + [3.5] * 30)
        self.assertEqual(levels[-1], "CAUTION")

    def test_ttc_clear_margin(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(20.0, ttc=2.0)]))
        for k in range(1, 40):   # TTC 3.5 s: within t_warn + 1 s
            state = risk.assess(frame(S + k * DT, [obj(20.0, ttc=3.5)]))
        self.assertEqual(state["level"], "WARNING")

    def test_lowering_steps_down(self):
        risk = RiskAssessor()
        levels = self.run_levels(risk, [1.0] + [4.0] * 25 + [30.0] * 25)
        self.assertEqual(levels[22], "CAUTION")
        self.assertEqual(levels[-1], "NORMAL")

    def test_uses_sensor_stamps(self):
        # Same frames, 10x slower stamps: the hold is in stamp time.
        risk = RiskAssessor()
        levels = self.run_levels(risk, [1.0] + [30.0] * 5, dt=S)
        self.assertEqual(levels[:3], ["WARNING", "WARNING", "WARNING"])
        self.assertEqual(levels[3], "NORMAL")   # 2 s after the first clear

    def test_reset_on_stamp_backwards(self):
        risk = RiskAssessor()
        risk.assess(frame(10 * S, [obj(1.0)]))
        state = risk.assess(frame(S, [obj(30.0)]))
        self.assertEqual(state["level"], "NORMAL")
        self.assertEqual(risk.resets, 1)

    def test_reset_on_gap(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(1.0)]))
        state = risk.assess(frame(S + 3 * S, [obj(30.0)]))
        self.assertEqual(state["level"], "NORMAL")


class DiagnosticsTest(unittest.TestCase):
    def test_ttc_range_kept_but_not_used(self):
        entry = obj(20.0, ttc=4.0, ttc_range=[2.0, 7.0])
        risk = evaluate_object(entry, RiskParams())
        self.assertEqual(risk.level, CAUTION)       # lower end 2.0 ignored
        self.assertEqual(risk.to_dict()["ttc_range_s"], [2.0, 7.0])

    def test_track_id_null_ignores_ttc(self):
        risk = evaluate_object(obj(20.0, ttc=1.0, track_id=None),
                               RiskParams())
        self.assertEqual(risk.level, NORMAL)
        self.assertIsNone(risk.ttc_s)

    def test_level_codes(self):
        self.assertEqual(LEVEL_CODES, {"NORMAL": 0, "CAUTION": 1,
                                       "WARNING": 2, "FAULT": 3})
        self.assertEqual(FAULT_CODE, 3)


class InputWatchdogTest(unittest.TestCase):
    def test_no_input_then_stale(self):
        dog = InputWatchdog(0.5, 0.5, start=100.0)
        self.assertIsNone(dog.check(100.4))
        self.assertEqual(dog.check(100.6), "no_input")
        self.assertIsNone(dog.check(100.8))           # rate limited
        self.assertEqual(dog.check(101.2), "no_input")
        dog.received(101.3)
        self.assertIsNone(dog.check(101.7))
        self.assertEqual(dog.check(101.9), "stale_input")
        self.assertAlmostEqual(dog.since_input(101.9), 0.6)

    def test_fresh_input_never_faults(self):
        dog = InputWatchdog(0.5, 0.5, start=0.0)
        for k in range(50):
            dog.received(k * 0.3)
            self.assertIsNone(dog.check(k * 0.3 + 0.2))


def approach_frames(start_d, speed, n, dt=DT, stop_at=None, unknown=(),
                    start=S):
    """Synthetic single-object approach: published-like crane_boundary.

    TTC is valid only when moving, approaching and <= 10 s (object node
    rules); stop_at: the object stops at that distance (not_approaching).
    unknown: frame indexes with motion state unknown.
    """
    frames, d = [], start_d
    for k in range(n):
        moving = stop_at is None or d > stop_at
        if k in unknown:
            entry = obj(d, state="unknown")
        elif moving and d / speed <= 10.0:
            entry = obj(d, ttc=round(d / speed, 2), closing=speed)
        elif moving:
            entry = obj(d, status="beyond_range", closing=speed)
        else:
            entry = obj(d, state="stationary", closing=0.0)
        frames.append(frame(start + k * dt, [entry]))
        if moving:
            d = round(d - speed * dt * 1e-9, 6)
            if stop_at is not None:
                d = max(d, stop_at)
    return frames


class ScenarioTest(unittest.TestCase):
    """Synthetic sequences (0.1 s frames); not real-data validation."""

    def levels(self, frames, risk=None):
        risk = risk or RiskAssessor()
        return [risk.assess(f)["level"] for f in frames]

    def first(self, levels, name):
        return levels.index(name) if name in levels else None

    def test_normal_approach(self):
        # 1 m/s from 15 m: TTC <= 6 s at d <= 6 m (frame 90), CAUTION one
        # frame later (2-frame rule); TTC <= 3 s at d <= 3 m (frame 120).
        levels = self.levels(approach_frames(15.0, 1.0, 140))
        self.assertTrue(all(lv == "NORMAL" for lv in levels[:90]))
        self.assertEqual(self.first(levels, "CAUTION"), 91)
        self.assertEqual(self.first(levels, "WARNING"), 120)
        self.assertTrue(all(lv == "WARNING" for lv in levels[120:]))

    def test_sudden_approach(self):
        # Appears at 7 m, unconfirmed for 3 frames, then 4 m/s (TTC < 2 s):
        # WARNING on the first valid frame.
        frames = []
        for k in range(8):
            d = 7.0 - 0.4 * k
            if k < 3:
                entry = obj(d, state="unknown", track_id=None)
            else:
                entry = obj(d, ttc=round(d / 4.0, 2), closing=4.0)
            frames.append(frame(S + k * DT, [entry]))
        levels = self.levels(frames)
        self.assertEqual(levels[:3], ["NORMAL", "CAUTION", "CAUTION"])
        self.assertEqual(levels[3], "WARNING")

    def test_approach_then_stop(self):
        # Stops at 4 m: TTC gone (not_approaching) but distance keeps
        # CAUTION; WARNING from the approach is held 2 s, then CAUTION.
        levels = self.levels(approach_frames(8.0, 2.0, 60, stop_at=4.0))
        self.assertEqual(self.first(levels, "WARNING"),
                         10)  # d = 6 m, TTC 3 s
        stop = 20  # d reaches 4 m
        self.assertTrue(all(lv == "WARNING" for lv in levels[10:stop + 20]))
        self.assertEqual(levels[stop + 20], "CAUTION")   # 2 s after the stop
        self.assertEqual(levels[-1], "CAUTION")
        self.assertNotIn("NORMAL", levels[12:])

    def test_velocity_unknown_during_approach(self):
        # Velocity unknown for 3 frames at 7 m: the uncertain-velocity rule
        # (<= 8 m) gives CAUTION after 2 frames; the valid TTC 6.9 s that
        # follows is inside the clear margin (6 + 1 s), so no drop to NORMAL
        # before the TTC itself reaches 6 s.
        levels = self.levels(approach_frames(12.0, 1.0, 70,
                                             unknown=range(50, 53)))
        self.assertTrue(all(lv == "NORMAL" for lv in levels[:51]))
        self.assertEqual(levels[51], "CAUTION")
        self.assertNotIn("NORMAL", levels[51:])

    def test_occlusion_keeps_warning(self):
        risk = RiskAssessor()
        stamps = [S + k * DT for k in range(12)]
        states = []
        for k, stamp in enumerate(stamps):
            if 3 <= k < 7:   # hidden 0.4 s, predicted track only
                f = frame(stamp, [], [predicted(1.5, 0.1 * (k - 2),
                                                track_id=1)])
            else:
                f = frame(stamp, [obj(1.5)])
            states.append(risk.assess(f))
        self.assertTrue(all(s["level"] == "WARNING" for s in states))
        self.assertTrue(all(s["hysteresis"]["transition"] != "lowered"
                            for s in states))

    def test_ttc_fluctuation_does_not_flicker(self):
        frames = [frame(S + k * DT,
                        [obj(10.0, ttc=2.9 if k % 2 else 3.2, closing=3.0)])
                  for k in range(30)]
        levels = self.levels(frames)
        self.assertEqual(levels[0], "NORMAL")   # 3.2 s: 1 CAUTION frame
        self.assertTrue(all(lv == "WARNING" for lv in levels[1:]))

    def test_input_failure_fault(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(4.0)]))
        risk.assess(frame(S + DT, [obj(4.0)]))
        dog = InputWatchdog(0.5, 0.5, start=0.0)
        dog.received(1.0)
        reason = dog.check(1.6)
        state = risk.fault_state(reason, S + DT, {"since_last_input_s": 0.6})
        self.assertEqual((state["level"], state["level_code"]),
                         ("FAULT", 3))
        self.assertEqual(state["hysteresis"]["held_level"], "CAUTION")


class PredictedTrackTest(unittest.TestCase):
    def test_predicted_never_raises(self):
        state = RiskAssessor().assess(frame(S, [], [predicted(0.5, 0.1)]))
        self.assertEqual(state["level"], "NORMAL")
        self.assertTrue(state["predicted_tracks"][0]["used"])

    def test_recent_predicted_holds_level(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(1.0, track_id=9)]))
        # Object hidden; its predicted track stays 1 m from the crane.
        for k in range(1, 5):
            state = risk.assess(frame(S + k * DT, [],
                                      [predicted(1.0, 0.1 * k)]))
            self.assertEqual(state["level"], "WARNING")
        self.assertIn("hold_predicted_track", state["reasons"])
        self.assertTrue(state["dominant"]["predicted"])

    def test_old_predicted_ignored(self):
        risk = RiskAssessor()
        risk.assess(frame(S, [obj(1.0, track_id=9)]))
        levels = []
        for k in range(1, 40):
            state = risk.assess(frame(S + k * DT, [],
                                      [predicted(1.0, 0.6)]))
            levels.append(state["level"])
            self.assertFalse(state["predicted_tracks"][0]["used"])
        # Only the normal clear hold keeps the level.
        self.assertEqual(levels[-1], "NORMAL")


if __name__ == "__main__":
    unittest.main()


class MovingCraneUncertainTest(unittest.TestCase):
    def test_unknown_crane_velocity_uses_uncertain_rule(self):
        # object velocity valid, crane velocity unknown (moving crane, first
        # scan / TF gap): no TTC, so the uncertain-velocity rule applies
        entry = obj(7.5, state="stationary", status="velocity_unknown")
        self.assertEqual(evaluate_object(entry, RiskParams()).level, CAUTION)
        entry = obj(8.5, state="stationary", status="velocity_unknown")
        self.assertEqual(evaluate_object(entry, RiskParams()).level, NORMAL)


def person_frames(valid_every, n=110, start_d=13.0, speed=1.2):
    """Person walking straight at the face at 1.2 m/s (S04-like), 0.1 s
    frames. valid_every: velocity published on frame k when k % 5 <
    valid_every (5: always, 2: 40 % like S04 approach, 0: never like S04
    recede 3 %); otherwise motion unknown (shape_changing)."""
    frames = []
    for k in range(n):
        d = round(start_d - speed * k * 0.1, 6)
        if d <= 0.5:
            break
        if k % 5 < valid_every:
            ttc = d / speed
            entry = (obj(d, ttc=round(ttc, 2), closing=speed)
                     if ttc <= 10.0 else
                     obj(d, status="beyond_range", closing=speed))
        else:
            entry = obj(d, state="unknown")
        frames.append((d, frame(S + k * DT, [entry])))
    return frames


class PersonApproachNullSpeedTest(unittest.TestCase):
    """Synthetic person approach with published speed often null.

    Ideal CAUTION (TTC <= 6 s at 1.2 m/s): d <= 7.2 m. Real data has no
    person approaching inside 7 m (S04 stops at 7.8 m), so these frames are
    the only check of the uncertain-velocity distance d_unknown_m.
    """

    def first_caution_d(self, valid_every, **params):
        risk = RiskAssessor(RiskParams(**params))
        for d, f in person_frames(valid_every):
            if risk.assess(f)["level"] != "NORMAL":
                return d
        return None

    def test_default_rule_alerts_before_ideal_point(self):
        # d_unknown 8 m: CAUTION no later than 0.2 s after the ideal 7.2 m
        # whatever the published-speed share (0 % / 40 % / 100 %)
        for valid_every in (0, 2, 5):
            self.assertGreaterEqual(self.first_caution_d(valid_every), 7.0,
                                    valid_every)
        self.assertAlmostEqual(self.first_caution_d(0), 7.84)
        self.assertAlmostEqual(self.first_caution_d(5), 7.0)

    def test_smaller_d_unknown_misses_null_speed_person(self):
        # speed never published: only the distance rules remain below
        # d_unknown -> CAUTION 1.2 s (6 m) / 2.0 s (5 m) after the ideal
        late = {du: self.first_caution_d(0, d_unknown_m=du)
                for du in (5.0, 6.0, 7.0, 8.0)}
        self.assertAlmostEqual(late[8.0], 7.84)
        self.assertAlmostEqual(late[7.0], 6.88)
        self.assertAlmostEqual(late[6.0], 5.8)
        self.assertAlmostEqual(late[5.0], 4.84)
        # speed published 40 %: the valid TTC frames cover it (6.88 m)
        for du in (5.0, 6.0):
            self.assertAlmostEqual(self.first_caution_d(2, d_unknown_m=du),
                                   6.88)

    def test_one_frame_raise_is_one_frame_earlier(self):
        d2 = self.first_caution_d(5)
        d1 = self.first_caution_d(5, raise_frames_caution=1)
        self.assertAlmostEqual(d1 - d2, 0.12, places=6)

    def test_clear_hold_flicker(self):
        # person standing at 7.6 m, speed null 1 s in every 2.5 s: the 2 s
        # hold bridges the 1.5 s valid gaps (one CAUTION episode), the 1 s
        # hold drops and re-raises every cycle (flicker)
        changes = {}
        for hold in (2.0, 1.0):
            risk = RiskAssessor(RiskParams(clear_hold_s=hold))
            levels = []
            for k in range(100):
                unknown = k % 25 < 10
                entry = (obj(7.6, state="unknown") if unknown
                         else obj(7.6, state="stationary", closing=0.0))
                levels.append(risk.assess(frame(S + k * DT, [entry]))
                              ["level"])
            changes[hold] = sum(a != b for a, b in zip(levels, levels[1:]))
        self.assertEqual(changes[2.0], 1)
        self.assertGreater(changes[1.0], changes[2.0])
