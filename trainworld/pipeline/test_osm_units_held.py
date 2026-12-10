"""T-3033 & T-5060: a row's outline gives up another row's unit where it holds enough of it for that row to fill,
plus touching strips of the same row (which that row fills via fill_strips) and any piece stranded off its own units
by those cuts; an unrelated thin strip along a shared border stays, where OSM's line wins. A unit's small detached
part inside another row's land goes to that row."""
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


def _mbox(x0, y0, x1, y1):
    """A Mollweide box, in km from a point in Dagestan."""
    import world_plan as wp
    ox, oy = wp.to_moll(box(46.5, 42.8, 46.6, 42.9)).bounds[:2]
    return box(ox + x0 * 1e3, oy + y0 * 1e3, ox + x1 * 1e3, oy + y1 * 1e3)


class StrayParts(unittest.TestCase):
    MAIN = _mbox(0, 0, 20, 20)          # the unit's biggest part, 400 km2

    def test_small_parts_but_the_biggest(self):
        piece = _mbox(40, 0, 41, 1)
        got = ou.stray_parts(unary_union([self.MAIN, piece, _mbox(40, 10, 46, 15)]))  # the last is 30 km2
        self.assertEqual([round(p.area) for p in got], [round(piece.area)])
        self.assertEqual(ou.stray_parts(_mbox(0, 0, 1, 1)), [])           # a small unit's only part is its biggest

    def test_host_is_the_smallest_shell_around(self):
        # a row inside another's hole: a piece inside it is the inner row's, though both shells hold it
        piece = _mbox(46, 16, 47, 17)
        near = [("o", "", _mbox(45, 15, 48, 18), ("outer",)), ("i", "", _mbox(44, 14, 50, 20).difference(piece), ("inner",))]
        shells = {"outer": _mbox(30, -10, 60, 30), "inner": _mbox(44, 14, 50, 20)}
        self.assertEqual(ou.host_of(piece, near, (), shells.get), "inner")
        self.assertEqual(ou.host_of(piece, near, ("inner",), shells.get), "outer")
        self.assertIsNone(ou.host_of(_mbox(29.5, 0, 30.5, 1), near, (), shells.get))   # across the outer shell's edge


class Enclosed(unittest.TestCase):
    """T-3033 on a made-up plan, with only the data (units, plan rows, GHSL) stood in: the owner's and host's builds
    each find the pieces themselves, and what the owner leaves is all in a host's outline."""
    OWNER = sorted(ou.ENCLOSED_ROWS)[0]
    P1, P4 = _mbox(40, 0, 41, 1), _mbox(30.5, 0, 31.5, 1)     # the owner's pieces in h; P4 by h's west edge
    P2 = _mbox(46, 16, 47, 17)                                # the owner's piece in n, which lies in h's hole N
    P3 = _mbox(42, 0, 43, 1)                                  # an ungated row x's piece in h
    E, N = _mbox(50, 10, 52, 12), _mbox(44, 14, 50, 20)       # row c's whole unit, and row n's, in h's holes
    Q = _mbox(-10, 40, -9, 41)                                # the owner's piece inside its own other unit
    FAR = _mbox(100, 0, 101, 1)                               # the owner's piece in nobody's land

    @classmethod
    def setUpClass(cls):
        import plan_config
        h = _mbox(30, -10, 60, 30).difference(unary_union([cls.P1, cls.P4, cls.P3, cls.E, cls.N]))
        units = {"uO": unary_union([_mbox(0, 0, 20, 20), cls.P1, cls.P2, cls.P4, cls.Q, cls.FAR]),
                 "uO2": _mbox(-20, 30, 0, 50).difference(cls.Q), "uH": h, "uN": cls.N.difference(cls.P2),
                 "uE": cls.E, "uX": unary_union([_mbox(-50, -20, -30, 0), cls.P3])}
        bbox = [46, 42, 48, 43.5]
        cls.rows = [{"id": rid, "name": rid, "bbox": bbox, "units": {"RUS": us}} for rid, us in
                    ((cls.OWNER, ["uO", "uO2"]), ("h", ["uH"]), ("n", ["uN"]), ("c", ["uE"]), ("x", ["uX"]))]
        cls.by_id = {r["id"]: r for r in cls.rows}
        cls.sources = {"RUS": {"kind": "geoBoundaries"}}
        cls.saved = ou.gb_source, plan_config.load, ou._people_many
        ou.gb_source = lambda iso, sources: [(u, u, g) for u, g in units.items()]
        plan_config.load = lambda path=None: (cls.rows, cls.sources)
        ou._people_many = lambda parts, kind="pop": [0.0] * len(parts)

    @classmethod
    def tearDownClass(cls):
        import plan_config
        ou.gb_source, plan_config.load, ou._people_many = cls.saved

    def _areas(self, got):
        return {rid: sorted(round(p.area) for p in ps) for rid, (ps, _) in got.items()}

    def test_owner_finds_its_hosts(self):
        got = ou.enclosed_strays(self.by_id[self.OWNER], self.sources)
        self.assertEqual(self._areas(got), {"h": [round(self.P1.area), round(self.P4.area)], "n": [round(self.P2.area)]})

    def test_test_row_stands_for_its_owner_and_skips_it(self):
        # Q lies in the owner's own unit uO2: a test row of one unit must not hand it to the row it stands for
        zgu = {"id": "zgu", "test_of": self.OWNER, "bbox": [46, 42, 48, 43.5], "units": {"RUS": ["uO"]}}
        self.assertEqual(self._areas(ou.enclosed_strays(zgu, self.sources)),
                         self._areas(ou.enclosed_strays(self.by_id[self.OWNER], self.sources)))

    def test_ungated_owner_keeps_its_pieces(self):
        self.assertEqual(ou.enclosed_strays(self.by_id["x"], self.sources), {})

    def test_host_takes_only_its_own_strays(self):
        import world_plan as wp
        holes = unary_union([wp.to_ll(g) for g in (self.P1, self.P4, self.P3, self.E, self.N)])
        cut = ou.enclaves(self.by_id["h"], self.sources, holes)
        # P1 and P4 come in; row c's unit, x's ungated piece and n's land (with the piece n encloses) stay out. Shapes
        # cross the projection twice, which leaves slivers well under 1% of a 1 km2 piece
        tol = 0.01 * wp.to_ll(self.P1).area
        self.assertLess(cut.symmetric_difference(unary_union([wp.to_ll(g) for g in (self.P3, self.E, self.N)])).area, tol)
        self.assertLess(cut.intersection(wp.to_ll(unary_union([self.P1, self.P4]))).area, tol)
        self.assertLess(ou.enclaves(self.by_id["n"], self.sources, wp.to_ll(self.P2)).area, tol)

    def test_owner_leaves_only_what_a_host_takes(self):
        import world_plan as wp
        # the owner's OSM outline: P1 drawn 20 m wider, P2 as is, and a part over P4 that runs out of h (a sliver of
        # it on P4), FAR as is
        osm = [_mbox(0, 0, 20, 20), _mbox(39.98, -0.02, 41.02, 1.02), self.P2, _mbox(25, 0, 30.55, 1), self.FAR]
        whole = unary_union([wp.to_ll(g) for g in osm])
        strays = ou.enclosed_strays(self.by_id[self.OWNER], self.sources)
        left = whole.difference(ou.leave_enclosed(self.OWNER, whole, strays, 42.8))
        tol = 0.01 * wp.to_ll(self.P1).area
        self.assertLess(abs(left.area - wp.to_ll(osm[1]).area - wp.to_ll(self.P2).area), tol)
        # each host's outline as its build makes it: OSM's (here geoBoundaries') land, holes filled, less its enclaves
        hosts = []
        for rid, shell in (("h", _mbox(30, -10, 60, 30)), ("n", self.N)):
            filled = wp.to_ll(shell)
            land = unary_union([g for u, _, g in ou.gb_source("RUS", {}) if u in self.by_id[rid]["units"]["RUS"]])
            hosts.append(filled.difference(ou.enclaves(self.by_id[rid], self.sources, filled.difference(wp.to_ll(land)))))
        self.assertLess(left.difference(unary_union(hosts)).area, tol)


if __name__ == "__main__":
    unittest.main()
