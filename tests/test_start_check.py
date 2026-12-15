"""demo/start_check.py: start-of-playback loss and TF notices."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))

from start_check import StartCheck  # noqa: E402

S = 1_000_000_000
FIRST = 1795072675_347236483      # real near-pass bag, first scan


def state(offset_s, level="NORMAL", fault=None):
    s = {"level": level, "stamp_ns": FIRST + int(offset_s * S)}
    if fault:
        s["level"] = "FAULT"
        s["fault"] = {"reason": fault}
    return s


class StartCheckTest(unittest.TestCase):

    def test_normal_start_no_notice(self):
        c = StartCheck(FIRST)
        self.assertEqual(c.feed({"level": "FAULT", "stamp_ns": None,
                                 "fault": {"reason": "no_input"}}), [])
        self.assertEqual(c.feed(state(0.367)), [])   # 1st dataset S7
        self.assertEqual(c.feed(state(0.467)), [])

    def test_lost_start_as_on_2026_12_06(self):
        # First output: scan 15 (1.5 s), a not_world_frame FAULT.
        c = StartCheck(FIRST)
        self.assertEqual(c.feed(state(1.5, fault="not_world_frame")),
                         ["시작 1.5초 누락, 다시 시작을 권함",
                          "시작 직후 좌표 변환(TF) 없음, 다시 시작을 권함"])
        self.assertEqual(c.feed(state(1.6, fault="not_world_frame")), [])
        self.assertAlmostEqual(c.gap_s_found, 1.5)

    def test_threshold_is_exclusive(self):
        self.assertEqual(StartCheck(FIRST).feed(state(0.5)), [])
        self.assertEqual(StartCheck(FIRST).feed(state(0.6)),
                         ["시작 0.6초 누락, 다시 시작을 권함"])

    def test_tf_fault_only_near_the_start(self):
        c = StartCheck(FIRST)
        c.feed(state(0.0))
        self.assertEqual(c.feed(state(1.9, fault="not_world_frame")),
                         ["시작 직후 좌표 변환(TF) 없음, 다시 시작을 권함"])
        late = StartCheck(FIRST)
        late.feed(state(0.0))
        self.assertEqual(late.feed(state(2.5, fault="not_world_frame")), [])

    def test_loop_restart_does_not_repeat(self):
        c = StartCheck(FIRST)
        c.feed(state(0.0))
        c.feed(state(4.0))
        # The bag starts again: stamps go back to the start.
        self.assertEqual(c.feed(state(0.0)), [])
        self.assertEqual(c.feed(state(0.1, fault="not_world_frame")), [])


if __name__ == "__main__":
    unittest.main()
