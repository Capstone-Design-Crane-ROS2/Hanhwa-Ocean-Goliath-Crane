"""Unit tests for fusion/risk_band.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion"))

import risk_band  # noqa: E402
from risk_band import caption, draw_risk_band  # noqa: E402

CAUTION = {"level": "CAUTION", "fault": None,
           "dominant": {"track_id": 5, "level": "CAUTION", "distance_m": 8.536,
                        "ttc_s": 5.44, "fusion": {"class": "forklift"}}}
WARNING = {"level": "WARNING", "fault": None,
           "dominant": {"track_id": 1, "distance_m": 0.875, "ttc_s": None,
                        "fusion": None}}


class CaptionTest(unittest.TestCase):

    def test_caution_with_class_distance_ttc(self):
        self.assertEqual(caption(CAUTION), (
            "CAUTION", "주의", "지게차 · 크레인 앞 8.5 m · 충돌까지 5.4초"))

    def test_warning_without_fusion_label_or_ttc(self):
        self.assertEqual(caption(WARNING),
                         ("WARNING", "경고", "물체 · 크레인 앞 0.9 m"))

    def test_unknown_class_is_object(self):
        state = {"level": "WARNING",
                 "dominant": {"distance_m": 0.9, "fusion": {"class": "unknown"}}}
        self.assertEqual(caption(state)[2], "물체 · 크레인 앞 0.9 m")

    def test_normal_has_no_detail(self):
        self.assertEqual(caption({"level": "NORMAL", "dominant": None}),
                         ("NORMAL", "정상", ""))

    def test_fault(self):
        state = {"level": "FAULT", "fault": {"reason": "no_input"}}
        self.assertEqual(caption(state)[:2], ("FAULT", "점검 필요"))
        self.assertIn("들어오지", caption(state)[2])

    def test_negative_distance_shown_as_zero(self):
        state = {"level": "WARNING", "dominant": {"distance_m": -0.3}}
        self.assertEqual(caption(state)[2], "물체 · 크레인 앞 0.0 m")

    def test_english(self):
        self.assertEqual(caption(CAUTION, korean=False)[1:], (
            "CAUTION", "forklift | front 8.5 m | TTC 5.4 s"))


class BandTest(unittest.TestCase):

    def test_band_colour_and_size(self):
        img = np.zeros((540, 960, 3), np.uint8)
        out = draw_risk_band(img, WARNING)
        band_h = int(540 * 0.12)
        # band background is the WARNING colour, rest untouched
        self.assertEqual(tuple(out[2, 2]), risk_band.LEVEL_BGR["WARNING"])
        self.assertEqual(int(out[band_h + 1:].sum()), 0)
        self.assertNotEqual(int(out[:band_h].std()), 0)   # text drawn

    def test_waiting_band(self):
        img = np.zeros((100, 400, 3), np.uint8)
        draw_risk_band(img, None, height_frac=1.0)
        self.assertEqual(tuple(img[1, 1]), (71, 63, 58))


if __name__ == "__main__":
    unittest.main()
