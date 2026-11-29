"""T-3033: a row's outline gives up another row's unit where it holds enough of it for that row to fill, and keeps
a thin strip along the shared border, where OSM's line wins."""
import unittest

from shapely.geometry import box

import osm_units as ou

LAT = 50.0
MINE = box(-0.2, 0.0, 0.0, 0.1)      # the row's own unit; the plan line with the other row is x = 0
THEIRS = box(0.0, 0.0, 0.2, 0.1)     # the other row's unit


class Held(unittest.TestCase):
    def test_thin_border_strip_stays(self):
        whole = box(-0.2, 0.0, 0.01, 0.1)     # OSM's line 0.01 east of the plan line: 5% of their unit
        got, names = ou.held_land(whole, [("theirs", THEIRS)], MINE, LAT)
        self.assertEqual(names, [])
        self.assertAlmostEqual(got.bounds[2], 0.01, places=6)

    def test_land_their_row_fills_is_cut(self):
        whole = box(-0.2, 0.0, 0.05, 0.1)     # a quarter of their unit, which their build fills from the plan polygon
        got, names = ou.held_land(whole, [("theirs", THEIRS)], MINE, LAT)
        self.assertEqual([n for n, _ in names], ["theirs"])
        self.assertAlmostEqual(got.bounds[2], 0.0, places=6)
        self.assertAlmostEqual(got.area, MINE.area, places=9)

    def test_own_unit_under_theirs_stays(self):
        overlap = box(-0.05, 0.0, 0.2, 0.1)   # their polygon runs over the row's own unit
        whole = box(-0.2, 0.0, 0.0, 0.1)
        got, names = ou.held_land(whole, [("theirs", overlap)], MINE, LAT)
        self.assertEqual(names, [])
        self.assertAlmostEqual(got.area, whole.area, places=9)


if __name__ == "__main__":
    unittest.main()
