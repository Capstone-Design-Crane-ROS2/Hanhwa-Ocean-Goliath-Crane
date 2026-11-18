"""Unit tests for fusion/association.py (synthetic pixels)."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fusion"))

from association import (  # noqa: E402
    AssociationParams,
    associate,
    count_in_boxes,
    enlarged_boxes,
    min_points_per_box,
    ratios,
)

NO_MARGIN = AssociationParams(box_margin_ratio=0.0, box_margin_min_px=0.0)


def blob(u, v, n=20, spread=5.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(u - spread, u + spread, n),
                            rng.uniform(v - spread, v + spread, n)])


def scene(*blobs):
    uv = np.concatenate(blobs)
    labels = np.concatenate([np.full(len(b), i) for i, b in enumerate(blobs)])
    return uv, np.ones(len(uv), dtype=bool), labels


def xy(*centers):
    return [np.array([[cx - 0.2, cy], [cx + 0.2, cy]]) for cx, cy in centers]


class SmallClassMinPointsTest(unittest.TestCase):

    SIZES = {"traffic_cone": (0.39, 0.39, 0.7), "car": (4.0, 2.53, 1.73)}

    def run_one(self, cls, params):
        uv, in_image, labels = scene(blob(50, 50, n=2, spread=1.0))
        return associate(uv, in_image, labels, 1,
                         np.array([[40.0, 40.0, 60.0, 60.0]]), [cls],
                         xy((10.0, 0.0)), self.SIZES, params)

    def test_two_points_need_small_class_minimum(self):
        # 2 points < min_points 3: no match unless the class is small and
        # min_points_small is on.
        off = replace(NO_MARGIN)
        on = replace(NO_MARGIN, min_points_small=1)
        self.assertEqual(self.run_one("traffic_cone", off).matches, [])
        self.assertEqual(len(self.run_one("traffic_cone", on).matches), 1)
        self.assertEqual(self.run_one("car", on).matches, [])

    def test_min_points_per_box(self):
        params = AssociationParams(min_points_small=1, small_max_footprint=1.0)
        out = min_points_per_box(["traffic_cone", "car", "unlisted"],
                                 self.SIZES, params)
        self.assertEqual(out.tolist(), [1, 3, 3])
        self.assertEqual(min_points_per_box(["traffic_cone"], self.SIZES,
                                            AssociationParams()).tolist(), [3])


class CountTest(unittest.TestCase):

    def test_counts_only_visible_points(self):
        uv = np.array([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]])
        in_image = np.array([True, True, False])
        n_in, n_visible = count_in_boxes(uv, in_image, [0, 0, 0], 1,
                                         np.array([[0.0, 0.0, 20.0, 20.0]]))
        self.assertEqual(n_visible[0], 2)
        self.assertEqual(n_in[0, 0], 2)

    def test_ratios(self):
        n_in = np.array([[8, 0], [2, 5]])
        r_obj, r_box = ratios(n_in, np.array([10, 5]))
        np.testing.assert_allclose(r_obj, [[0.8, 0.0], [0.4, 1.0]])
        np.testing.assert_allclose(r_box, [[0.8, 0.0], [0.2, 1.0]])

    def test_zero_visible_is_zero_ratio(self):
        r_obj, _ = ratios(np.zeros((1, 1), int), np.array([0]))
        self.assertEqual(r_obj[0, 0], 0.0)

    def test_enlarged_boxes_margin(self):
        params = AssociationParams(box_margin_ratio=0.1, box_margin_min_px=3)
        out = enlarged_boxes([[0, 0, 100, 20]], params)
        np.testing.assert_allclose(out, [[-3, -3, 103, 23]])


class AssociateTest(unittest.TestCase):

    def test_one_to_one(self):
        uv, vis, labels = scene(blob(50, 50), blob(200, 50, seed=1))
        boxes = [[190, 40, 210, 60], [40, 40, 60, 60]]
        result = associate(uv, vis, labels, 2, boxes, ["person", "person"],
                           xy((0, 0), (5, 0)), {}, NO_MARGIN)
        pairs = {m.det_index: m.object_indices for m in result.matches}
        self.assertEqual(pairs, {0: [1], 1: [0]})
        self.assertEqual(result.unmatched_objects, [])

    def test_background_behind_box_is_not_matched(self):
        # Object 0: person inside the box. Object 1: wide wall, few points
        # of it fall inside the box -> low r_obj.
        person = blob(50, 50, n=20)
        wall = np.column_stack([np.linspace(0, 400, 200), np.full(200, 50.0)])
        uv, vis, labels = scene(person, wall)
        result = associate(uv, vis, labels, 2, [[40, 40, 60, 60]], ["person"],
                           xy((0, 0), (10, 0)), {}, NO_MARGIN)
        self.assertEqual(result.matches[0].object_indices, [0])
        self.assertEqual(result.unmatched_objects, [1])

    def test_below_min_r_obj_unmatched(self):
        uv, vis, labels = scene(blob(50, 50, spread=20))
        result = associate(uv, vis, labels, 1, [[45, 45, 55, 55]], ["car"],
                           xy((0, 0)), {}, NO_MARGIN)
        self.assertEqual(result.matches, [])
        self.assertEqual(result.unmatched_dets, [0])

    def test_fragments_merged_within_class_size(self):
        # Truck cab and bed: two clusters in one box, 2 m apart.
        uv, vis, labels = scene(blob(40, 50), blob(60, 50, seed=1))
        sizes = {"truck_empty": (4.9, 2.45, 2.33)}
        world = [np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 2.0]]),
                 np.array([[3.0, 0.0], [4.2, 0.0], [3.5, 2.0]])]
        result = associate(uv, vis, labels, 2, [[30, 40, 70, 60]],
                           ["truck_empty"], world, sizes, NO_MARGIN)
        self.assertEqual(sorted(result.matches[0].object_indices), [0, 1])
        self.assertEqual(result.matches[0].fragments_merged, 1)

    def test_fragment_too_large_is_not_merged(self):
        uv, vis, labels = scene(blob(40, 50), blob(60, 50, seed=1))
        sizes = {"person": (0.4, 0.54, 1.8)}
        world = [np.array([[0.0, 0.0], [0.3, 0.2]]),
                 np.array([[0.3, 0.0], [5.0, 0.4]])]
        result = associate(uv, vis, labels, 2, [[30, 40, 70, 60]],
                           ["person"], world, sizes, NO_MARGIN)
        self.assertEqual(len(result.matches[0].object_indices), 1)
        self.assertEqual(len(result.unmatched_objects), 1)

    def test_no_objects_or_no_boxes(self):
        result = associate(np.empty((0, 2)), np.empty(0, bool),
                           np.empty(0, int), 0, [[0, 0, 1, 1]], ["car"],
                           [], {}, NO_MARGIN)
        self.assertEqual(result.unmatched_dets, [0])
        uv, vis, labels = scene(blob(50, 50))
        result = associate(uv, vis, labels, 1, np.empty((0, 4)), [],
                           xy((0, 0)), {}, NO_MARGIN)
        self.assertEqual(result.unmatched_objects, [0])


if __name__ == "__main__":
    unittest.main()
