"""Unit tests for fusion/detections.py (standard library schema helpers)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fusion"))

from detections import (  # noqa: E402
    CACHE_SCHEMA,
    SCHEMA,
    Detection,
    decode_frame,
    encode_frame,
    filter_detections,
    load_cache,
)

PERSON = Detection(0, "person", 0.91234, (10.04, 20.0, 30.0, 80.06))
CAR = Detection(1, "car", 0.12, (100.0, 100.0, 300.0, 200.0))


class DetectionTest(unittest.TestCase):

    def test_round_trip(self):
        self.assertEqual(Detection.from_dict(PERSON.to_dict()),
                         Detection(0, "person", 0.9123, (10.0, 20.0, 30.0, 80.1)))

    def test_bad_box(self):
        with self.assertRaises(ValueError):
            Detection.from_dict({"class_id": 0, "class_name": "person",
                                 "score": 0.5, "box_xyxy": [1, 2, 3]})

    def test_filter(self):
        self.assertEqual(filter_detections([PERSON, CAR], 0.25), [PERSON])


class FrameTest(unittest.TestCase):

    def test_encode_decode(self):
        text = encode_frame(123456789012, [PERSON, CAR], model="m",
                            imgsz=960, conf_threshold=0.25,
                            timing={"infer_ms": 31.5})
        data = decode_frame(text)
        self.assertEqual(data["schema"], SCHEMA)
        self.assertEqual(data["stamp_ns"], 123456789012)
        self.assertEqual(data["frame_id"], "camera_A")
        self.assertEqual([d.class_name for d in data["detections"]],
                         ["person", "car"])
        self.assertEqual(data["timing"], {"infer_ms": 31.5})

    def test_large_stamp_is_exact(self):
        stamp = 1_791_446_280_472_198_729
        self.assertEqual(decode_frame(encode_frame(stamp, []))["stamp_ns"],
                         stamp)

    def test_wrong_schema(self):
        with self.assertRaises(ValueError):
            decode_frame(json.dumps({"schema": "other"}))


class CacheTest(unittest.TestCase):

    def test_load_cache_filters(self):
        cache = {
            "schema": CACHE_SCHEMA, "model": "m", "imgsz": 960,
            "frames": [{"stamp_ns": 5, "measurement_state": "MEASURING",
                        "timing": {}, "detections": [PERSON.to_dict(),
                                                     CAR.to_dict()]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bag.json")
            with open(path, "w", encoding="utf8") as handle:
                json.dump(cache, handle)
            header, frames = load_cache(path, conf_threshold=0.25)
        self.assertNotIn("frames", header)
        self.assertEqual(header["imgsz"], 960)
        self.assertEqual(frames[5]["measurement_state"], "MEASURING")
        self.assertEqual([d.class_name for d in frames[5]["detections"]],
                         ["person"])


if __name__ == "__main__":
    unittest.main()
