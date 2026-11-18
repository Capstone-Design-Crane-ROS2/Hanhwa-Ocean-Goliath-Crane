"""Unit tests for fusion/background.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fusion"))

from background import CraneMask, Zone, load_crane_mask, load_zone  # noqa: E402


class ZoneTest(unittest.TestCase):

    def test_contains(self):
        zone = Zone((0.0, 10.0), (-5.0, 5.0))
        np.testing.assert_array_equal(
            zone.contains([[0.0, 0.0], [10.0, 5.0], [10.1, 0.0], [5.0, -6.0]]),
            [True, True, False, False])

    def test_config_matches_eval_definition(self):
        zone = load_zone()
        ox, oy = 398.88435030873717, 0.052
        self.assertAlmostEqual(zone.x[0] - ox, 0.0, places=2)
        self.assertAlmostEqual(zone.x[1] - ox, 55.0, places=2)
        self.assertAlmostEqual(zone.y[0] - oy, -15.0, places=2)
        self.assertAlmostEqual(zone.y[1] - oy, 15.0, places=2)


class CraneMaskTest(unittest.TestCase):

    def test_inside_ratio(self):
        mask = CraneMask([(np.zeros(3), np.ones(3))], 0.5)
        pts = np.array([[0.5, 0.5, 0.5], [0.2, 0.2, 0.2], [2, 2, 2]])
        self.assertAlmostEqual(mask.inside_ratio(pts), 2 / 3)
        self.assertTrue(mask.is_crane(pts))
        self.assertFalse(mask.is_crane(pts[2:]))

    def test_config_contains_measured_structure(self):
        mask = load_crane_mask()
        self.assertTrue(mask.is_crane([[394.0, 0.0, 6.0]]))
        # The crane front face (eval x = 0) is outside the mask.
        self.assertFalse(mask.is_crane([[399.0, 0.0, 1.0]]))


if __name__ == "__main__":
    unittest.main()
