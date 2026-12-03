"""T-3033 & T-5060: a row's outline gives up another row's unit where it holds enough of it for that row to fill,
plus touching strips of the same row (which that row fills via fill_strips) and any piece stranded off its own units
by those cuts; an unrelated thin strip along a shared border stays, where OSM's line wins."""
import unittest

from shapely.geometry import box
from shapely.ops import unary_union

import osm_units as ou

LAT = 50.0
MINE = box(-0.2, 0.0, 0.0, 0.1)      # the row's own unit; the plan line with the other row is x = 0
THEIRS = box(0.0, 0.0, 0.2, 0.1)     # the other row's unit


class Held(unittest.TestCase):
    def test_thin_border_strip_stays(self):
        whole = box(-0.2, 0.0, 0.01, 0.1)     # OSM's line 0.01 east of the plan line: 5% of their unit
        got, names = ou.held_land(whole, [("theirs", THEIRS, ("b",))], MINE, LAT)
        self.assertEqual(names, [])
        self.assertAlmostEqual(got.bounds[2], 0.01, places=6)

    def test_land_their_row_fills_is_cut(self):
        whole = box(-0.2, 0.0, 0.05, 0.1)     # a quarter of their unit, which their build fills from the plan polygon
        got, names = ou.held_land(whole, [("theirs", THEIRS, ("b",))], MINE, LAT)
        self.assertEqual([n for n, _ in names], ["theirs"])
        self.assertAlmostEqual(got.bounds[2], 0.0, places=6)
        self.assertAlmostEqual(got.area, MINE.area, places=9)

    def test_own_unit_under_theirs_stays(self):
        overlap = box(-0.05, 0.0, 0.2, 0.1)   # their polygon runs over the row's own unit
        whole = box(-0.2, 0.0, 0.0, 0.1)
        got, names = ou.held_land(whole, [("theirs", overlap, ("b",))], MINE, LAT)
        self.assertEqual(names, [])
        self.assertAlmostEqual(got.area, whole.area, places=9)

    def test_same_row_touching_strip_is_cut(self):
        # T-5060: 25% of u1 (row b) and a 5% strip of u2 (also row b) beyond u1; cutting u1 would strand u2
        u1 = box(0.0, 0.0, 0.2, 0.1)
        u2 = box(0.2, 0.0, 0.4, 0.1)
        whole = box(-0.2, 0.0, 0.21, 0.1)     # holds all of u1 and 5% of u2
        got, names = ou.held_land(whole, [("u1", u1, ("b",)), ("u2", u2, ("b",))], MINE, LAT)
        self.assertEqual(sorted(n for n, _ in names), ["u1", "u2"])
        self.assertAlmostEqual(got.bounds[2], 0.0, places=6)
        self.assertAlmostEqual(got.area, MINE.area, places=9)

    def test_same_row_chain_of_strips_is_cut(self):
        u1 = box(0.0, 0.0, 0.2, 0.1)
        u2 = box(0.2, 0.0, 0.4, 0.1)
        u3 = box(0.2, 0.1, 0.4, 0.2)
        whole = unary_union([box(-0.2, 0.0, 0.21, 0.1), box(0.2, 0.1, 0.21, 0.2)])  # 100% u1, 5% u2, 5% u3
        got, names = ou.held_land(whole, [("u1", u1, ("b",)), ("u2", u2, ("b",)), ("u3", u3, ("b",))], MINE, LAT)
        self.assertEqual(sorted(n for n, _ in names), ["u1", "u2", "u3"])
        self.assertAlmostEqual(got.area, MINE.area, places=9)

    def test_same_row_unrelated_strip_stays(self):
        u1 = box(0.0, 0.0, 0.2, 0.1)          # east of MINE: 25% held -> cut
        u2 = box(-0.4, 0.0, -0.2, 0.1)        # west of MINE: 5% held, does not touch u1 -> stays
        whole = box(-0.21, 0.0, 0.05, 0.1)
        got, names = ou.held_land(whole, [("u1", u1, ("b",)), ("u2", u2, ("b",))], MINE, LAT)
        self.assertEqual([n for n, _ in names], ["u1"])
        self.assertAlmostEqual(got.bounds[0], -0.21, places=6)
        self.assertAlmostEqual(got.bounds[2], 0.0, places=6)

    def test_other_row_border_strip_stays(self):
        # row c shares a tri-point with row b's cut but its 5% strip sits along MINE (not stranded)
        u1 = box(0.0, 0.0, 0.2, 0.05)
        u2 = box(0.0, 0.05, 0.2, 0.1)
        whole = unary_union([box(-0.2, 0.0, 0.05, 0.05), box(-0.2, 0.05, 0.01, 0.1)])
        got, names = ou.held_land(whole, [("u1", u1, ("b",)), ("u2", u2, ("c",))], MINE, LAT)
        self.assertEqual([n for n, _ in names], ["u1"])
        self.assertAlmostEqual(got.area, MINE.area + 0.01 * 0.05, places=9)

    def test_other_row_stranded_strip_is_cut(self):
        # row c's 5% strip lies beyond row b's cut (disconnected from MINE once u1 is cut, like Reusa/biw by lkh)
        u1 = box(0.0, 0.0, 0.2, 0.1)
        u2 = box(0.2, 0.0, 0.4, 0.1)
        whole = box(-0.2, 0.0, 0.21, 0.1)
        got, names = ou.held_land(whole, [("u1", u1, ("b",)), ("u2", u2, ("c",))], MINE, LAT)
        self.assertEqual(sorted(n for n, _ in names), ["u1", "u2"])
        self.assertAlmostEqual(got.area, MINE.area, places=9)

    def test_large_unit_over_km2_floor_is_cut(self):
        # 5% of a ~10,000 km2 unit (~500 km2 >= REST_MIN_KM2): like kuw holding 491 km2 (7%) of Bar Jahra
        lat = 30.0
        mine = box(-1.0, 0.0, 0.0, 1.0)
        theirs = box(0.0, 0.0, 1.0, 1.0)      # ~10,660 km2 at lat 30
        whole = box(-1.0, 0.0, 0.05, 1.0)     # 5% of theirs (~533 km2 >= 200 km2)
        got, names = ou.held_land(whole, [("bar_jahra", theirs, ("brm",))], mine, lat)
        self.assertEqual([n for n, _ in names], ["bar_jahra"])
        self.assertAlmostEqual(got.bounds[2], 0.0, places=6)
        self.assertAlmostEqual(got.area, mine.area, places=9)

    def test_large_unit_below_km2_floor_stays(self):
        # 0.5% of a ~10,000 km2 unit (~53 km2 < REST_MIN_KM2 and < REST_MIN): ordinary border strip stays
        lat = 30.0
        mine = box(-1.0, 0.0, 0.0, 1.0)
        theirs = box(0.0, 0.0, 1.0, 1.0)
        whole = box(-1.0, 0.0, 0.005, 1.0)
        got, names = ou.held_land(whole, [("bar_jahra", theirs, ("brm",))], mine, lat)
        self.assertEqual(names, [])
        self.assertAlmostEqual(got.bounds[2], 0.005, places=6)

    def test_needs_fill_threshold_symmetry(self):
        # small/medium units (< 2,000 km2) use REST_MIN; huge units cap at REST_MIN_KM2
        self.assertFalse(ou._needs_fill(90.0, 1000.0))
        self.assertTrue(ou._needs_fill(100.0, 1000.0))
        self.assertFalse(ou._needs_fill(199.0, 10000.0))
        self.assertTrue(ou._needs_fill(200.0, 10000.0))
        self.assertFalse(ou._needs_fill(50.0, 0.0))


class FillStrips(unittest.TestCase):
    def test_fills_touching_part_and_chain_only(self):
        filled = box(0.0, 0.0, 0.1, 0.1)
        # u2 has a strip touching filled AND an unrelated sliver further away; u3 touches u2's strip
        u2_touch = box(0.1, 0.0, 0.11, 0.1)
        u2_far = box(0.5, 0.0, 0.51, 0.1)
        u3_chain = box(0.11, 0.0, 0.12, 0.1)
        got = dict(ou.fill_strips([("u2", unary_union([u2_touch, u2_far])), ("u3", u3_chain)], filled))
        self.assertEqual(sorted(got), ["u2", "u3"])
        self.assertAlmostEqual(got["u2"].area, u2_touch.area, places=9)
        self.assertAlmostEqual(got["u3"].area, u3_chain.area, places=9)


if __name__ == "__main__":
    unittest.main()
