"""/risk/markers content built from crane-risk-v1 states."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "risk"))

try:
    from visualization_msgs.msg import Marker
    from risk_markers import COLORS, state_markers
except ImportError:  # pragma: no cover - ROS not sourced
    Marker = None

BOUNDARY = {"type": "plane", "point_xy": [156.0, 0.052],
            "normal_xy": [1.0, 0.0], "width": "unlimited"}


def entry(level, track, center, predicted=False, used=None):
    data = {"track_id": track, "level": level, "ttc_s": 2.4,
            "distance_m": 3.1, "center_reference": center,
            "predicted": predicted, "excluded": level is None}
    if used is not None:
        data["used"] = used
    return data


@unittest.skipIf(Marker is None, "ROS 2 message packages not available")
class RiskMarkersTest(unittest.TestCase):
    def test_markers(self):
        state = {
            "stamp_ns": 22601_000_000_000, "level": "WARNING", "fault": None,
            "dominant": entry("WARNING", 7, [160.0, 1.0, 1.0]),
            "objects": [entry("WARNING", 7, [160.0, 1.0, 1.0]),
                        entry("CAUTION", 8, [161.0, 5.0, 1.0]),
                        entry("NORMAL", 9, [180.0, 0.0, 1.0]),
                        entry(None, 0, [150.0, 0.0, 6.0])],
            "predicted_tracks": [entry("WARNING", 3, [158.0, 0.0, 1.0],
                                       True, used=True),
                                 entry("WARNING", 4, [158.0, 9.0, 1.0],
                                       True, used=False)],
        }
        markers = state_markers(state, BOUNDARY).markers
        self.assertEqual(markers[0].action, Marker.DELETEALL)
        by_ns = {}
        for m in markers[1:]:
            by_ns.setdefault(m.ns, []).append(m)
            self.assertEqual(m.header.frame_id, "world")
            self.assertEqual(m.header.stamp.sec, 22601)
        line = by_ns["risk_boundary"][0]
        self.assertEqual([(p.x, p.y) for p in line.points],
                         [(156.0, -29.948), (156.0, 30.052)])
        self.assertEqual((line.color.r, line.color.g, line.color.b),
                         tuple(float(c) for c in COLORS["WARNING"]))
        self.assertIn("WARNING T7 TTC 2.4s d 3.1m",
                      by_ns["risk_level"][0].text)
        # WARNING + CAUTION objects and the used predicted track only.
        self.assertEqual(len(by_ns["risk_object"]), 3)
        labels = [m.text for m in by_ns["risk_object_label"]]
        self.assertTrue(any(t.endswith("(pred)") for t in labels))

    def test_fault_without_boundary(self):
        state = {"stamp_ns": 5, "level": "FAULT",
                 "fault": {"reason": "stale_input"}, "dominant": None,
                 "objects": [], "predicted_tracks": []}
        markers = state_markers(state, None).markers
        self.assertEqual(len(markers), 1)         # DELETEALL only
        markers = state_markers(state, BOUNDARY).markers
        text = [m for m in markers if m.ns == "risk_level"][0]
        self.assertEqual(text.text, "FAULT (stale_input)")


if __name__ == "__main__":
    unittest.main()
