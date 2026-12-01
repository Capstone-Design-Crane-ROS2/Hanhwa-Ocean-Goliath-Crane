"""Fusion labels joined to LiDAR tracks by (lidar_stamp_ns, frame-local id)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "risk"))

from fusion_link import FusionLink  # noqa: E402

S = 1_000_000_000


def lidar(*pairs):
    return [{"id": i, "track_id": t} for i, t in pairs]


def fusion(lidar_stamp, objects, schema="fusion-objects-v1"):
    return {"schema": schema, "camera_stamp_ns": lidar_stamp - 33,
            "lidar_stamp_ns": lidar_stamp, "status": "full",
            "objects": objects}


def fobj(cls, ids, score=0.9, source="fused"):
    return {"class": cls, "score": score, "source": source,
            "lidar_ids": ids, "flags": []}


class FusionLinkTest(unittest.TestCase):
    def test_link_by_stamp_and_id(self):
        link = FusionLink()
        link.add_lidar_frame(S, lidar((0, 7), (1, 3)))
        status = link.add_fusion(fusion(S, [fobj("person", [1]),
                                            fobj("car", [0])]))
        self.assertEqual(status, "linked")
        self.assertEqual(link.label(3, S)["class"], "person")
        self.assertEqual(link.label(7, S)["class"], "car")

    def test_label_used_on_later_frame_of_same_track(self):
        link = FusionLink(max_age_s=2.0)
        link.add_lidar_frame(S, lidar((0, 5)))
        link.add_lidar_frame(S + 100, lidar((0, 6), (1, 5)))  # ids reorder
        link.add_fusion(fusion(S, [fobj("forklift", [0])]))
        self.assertEqual(link.label(5, S + 100)["class"], "forklift")
        self.assertIsNone(link.label(6, S + 100))
        self.assertIsNone(link.label(5, S + 3 * S))   # too old

    def test_unknown_stamp_not_linked(self):
        link = FusionLink()
        link.add_lidar_frame(S, lidar((0, 5)))
        self.assertEqual(link.add_fusion(fusion(S + 1, [fobj("car", [0])])),
                         "unknown_lidar_stamp")
        self.assertIsNone(link.label(5, S))
        data = fusion(S, [])
        data["lidar_stamp_ns"] = None
        self.assertEqual(link.add_fusion(data), "no_lidar_stamp")
        self.assertEqual(link.add_fusion(fusion(S, [], schema="x")),
                         "bad_schema")

    def test_camera_only_and_untracked(self):
        link = FusionLink()
        link.add_lidar_frame(S, lidar((0, None)))
        link.add_fusion(fusion(S, [fobj("car", [], source="camera_only"),
                                   fobj("person", [0])]))
        self.assertEqual(link.counts["untracked_or_unknown_id"], 1)
        self.assertEqual(link.labels, {})

    def test_fragment_merged_and_conflict(self):
        link = FusionLink()
        link.add_lidar_frame(S, lidar((0, 1), (1, 2)))
        link.add_fusion(fusion(S, [fobj("truck", [0, 1], score=0.8),
                                   fobj("person", [1], score=0.5)]))
        self.assertEqual(link.label(1, S)["class"], "truck")
        self.assertEqual(link.label(2, S)["class"], "truck")  # higher score
        self.assertEqual(link.counts["conflict"], 1)

    def test_reset_on_stamp_backwards(self):
        link = FusionLink()
        link.add_lidar_frame(10 * S, lidar((0, 1)))
        link.add_fusion(fusion(10 * S, [fobj("car", [0])]))
        link.add_lidar_frame(S, lidar((0, 1)))
        self.assertIsNone(link.label(1, S))
        self.assertEqual(link.counts["reset"], 1)

    def test_frame_cache_limit(self):
        link = FusionLink(max_frames=2)
        for k in range(3):
            link.add_lidar_frame(S + k, lidar((0, k)))
        self.assertEqual(link.add_fusion(fusion(S, [fobj("car", [0])])),
                         "unknown_lidar_stamp")


if __name__ == "__main__":
    unittest.main()
