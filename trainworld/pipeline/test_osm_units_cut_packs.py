"""T-5606: cut_packs cuts neighbouring packs out of a row's land even when the land or a pack's shape is invalid.
T-5609: another row's invalid unit is held as valid land."""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import shapely
from shapely import wkt
from shapely.geometry import box, mapping

import osm_units as ou

# two parts overlapping without a node where their edges cross: plain GEOS overlay refuses it
LAND = wkt.loads("MULTIPOLYGON (((0 0, 2 0, 2 2, 0 2, 0 0)), ((1 1, 3 1, 3 3, 1 3, 1 1)))")
BOWTIE = wkt.loads("POLYGON ((2.5 1.5, 3.5 2.5, 3.5 1.5, 2.5 2.5, 2.5 1.5))")   # self-crossing at (3, 2)


class CutPacks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        for p in (mock.patch.object(ou, "PACKS", tmp.name), mock.patch.object(ou, "BOXES", os.path.join(tmp.name, "boxes.json"))):
            p.start()
            self.addCleanup(p.stop)

    def pack(self, cid, *geoms):
        with open(os.path.join(self.dir, f"{cid}.boundary.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {}, "geometry": mapping(g)} for g in geoms]}, f)

    def test_invalid_land_and_pack_are_cut(self):
        self.pack("east", box(1.5, -1, 4, 0.5))
        self.pack("west", BOWTIE, box(2.5, 2.8, 4, 4))
        with self.assertRaises(shapely.errors.GEOSException):
            LAND.difference(box(1.5, -1, 4, 0.5))
        got = ou.cut_packs(ou.polygonal(LAND), {"own"})  # land is valid from where build reads it (T-5609)
        self.assertTrue(got.is_valid)
        want = shapely.union_all([box(0, 0, 2, 2), box(1, 1, 3, 3)])
        for q in (box(1.5, -1, 4, 0.5), box(2.5, 2.8, 4, 4)):
            want = want.difference(q)
        want = want.difference(shapely.make_valid(BOWTIE))
        self.assertAlmostEqual(got.area, want.area, places=9)
        self.assertAlmostEqual(got.symmetric_difference(want).area, 0, places=9)

    def test_skipped_and_far_packs_leave_land_alone(self):
        self.pack("own", box(0, 0, 1, 1))
        self.pack("far", box(10, 10, 11, 11))
        land = box(0, 0, 2, 2)
        self.assertEqual(ou.cut_packs(land, {"own"}), land)


class HeldInvalid(unittest.TestCase):
    """T-5609: another row's unit with overlapping parts (invalid, as Al-Kut's neighbours could be) is made valid where
    gb_source reads it, keeping the overlap's land, so other_units' and held_land's predicates meet a valid shape."""

    def test_invalid_unit_from_gb_source_is_held(self):
        theirs = wkt.loads("MULTIPOLYGON (((1 0, 3 0, 3 1, 1 1, 1 0)), ((2 0.5, 4 0.5, 4 1.5, 2 1.5, 2 0.5)))")
        self.assertFalse(theirs.is_valid)
        wp = types.SimpleNamespace(ZONE_RULES={"XXX": {"plan_units": True}}, state_units=lambda iso: [("b1", "B", theirs)])
        cfg = types.SimpleNamespace(load=lambda: ([{"id": "b", "units": {"XXX": ["b1"]}}],))
        with mock.patch.dict(sys.modules, {"world_plan": wp, "plan_config": cfg}):
            got = ou.other_units({"id": "a", "units": {"XXX": ["a1"]}}, {"XXX": {"kind": "geoBoundaries"}}, box(0, 0, 5, 2))
        [(uid, _, g, rids)] = got
        self.assertEqual((uid, rids), ("b1", ["b"]))
        self.assertTrue(g.is_valid)
        self.assertAlmostEqual(g.area, 3.5, places=9)  # make_valid of the whole gives 3.0, a hole where the parts overlap
        land, names = ou.held_land(box(0, 0, 3, 1), [("B", g, tuple(rids))], box(0, 0, 1, 1), 0.0)
        self.assertEqual([n for n, _ in names], ["B"])
        self.assertAlmostEqual(land.symmetric_difference(box(0, 0, 1, 1)).area, 0, places=9)


class RowExtents(unittest.TestCase):
    """T-5725: row_extents computes extents from plan units once per country and loads state.pkl once."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        for p in (mock.patch.object(ou, "PACKS", tmp.name), mock.patch.object(ou, "BOXES", os.path.join(tmp.name, "boxes.json"))):
            p.start()
            self.addCleanup(p.stop)

    def pack(self, cid, g):
        with open(os.path.join(self.dir, f"{cid}.boundary.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": mapping(g)}]}, f)

    def test_single_state_load_skip_and_missing_unit(self):
        self.pack("old_a", box(0, 0, 1, 1))
        self.pack("keep_b", box(1, 0, 2, 1))
        loads, calls = [], []
        units_map = {
            "AAA": [("a1", "A1", box(0, 0, 2, 1)), ("a2", "A2", box(0, 1, 1, 2))],
            "BBB": [("b1", "B1", box(1, 0, 3, 1))],
        }
        wp = types.SimpleNamespace(
            ZONE_RULES={"AAA": {"plan_units": True}, "BBB": {"plan_units": True}},
            load_state=lambda: loads.append(1) or "STATE",
            units_of_state=lambda st, iso: calls.append((st, iso)) or units_map[iso],
            to_ll=lambda g: g,
        )
        sources = {"AAA": {"kind": "geoBoundaries"}, "BBB": {"kind": "geoBoundaries"}}
        rows = [
            {"id": "new_a", "units": {"AAA": ["a1"]}},
            {"id": "new_a2", "units": {"AAA": ["a2"]}},
            {"id": "keep_b", "units": {"BBB": ["b1"]}},
            {"id": "legacy", "status": "built"},
        ]
        with mock.patch.dict(sys.modules, {"world_plan": wp}):
            got = ou.row_extents(rows, sources, skip={"old_a"})
        self.assertEqual(len(loads), 1)
        self.assertEqual(sorted(calls), [("STATE", "AAA"), ("STATE", "BBB")])
        self.assertEqual(set(got), {"new_a", "new_a2", "keep_b"})
        # new_a skipped old_a, cut by keep_b -> [0, 1] x [0, 1]
        self.assertAlmostEqual(got["new_a"].symmetric_difference(box(0, 0, 1, 1)).area, 0, places=9)
        self.assertAlmostEqual(got["new_a2"].symmetric_difference(box(0, 1, 1, 2)).area, 0, places=9)
        # keep_b skipped its own pack and old_a -> full [1, 3] x [0, 1]
        self.assertAlmostEqual(got["keep_b"].symmetric_difference(box(1, 0, 3, 1)).area, 0, places=9)
        with mock.patch.dict(sys.modules, {"world_plan": wp}), self.assertRaises(SystemExit):
            ou.row_extents([{"id": "bad", "units": {"AAA": ["nope"]}}], sources)

    def test_replan_skip_includes_unregistered_parked_row(self):
        checks_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checks")
        if checks_dir not in sys.path:
            sys.path.insert(0, checks_dir)
        import country_preflight as cp
        # scd is a parked GTM row not in registry.json, renamed to scd_new in a dry --replan
        live = {"metros": [
            {"id": "scd", "status": "parked", "units": {"GTM": ["g1"]}},
            {"id": "gua", "status": "shipped", "units": {"GTM": ["g2"]}},
            {"id": "mex", "status": "shipped", "units": {"MEX": ["m1"]}},
        ]}
        dry = {"metros": [
            {"id": "scd_new", "status": "planned", "units": {"GTM": ["g1"]}},
            {"id": "gua", "status": "shipped", "units": {"GTM": ["g2"]}},
            {"id": "mex", "status": "shipped", "units": {"MEX": ["m1"]}},
        ]}
        skip = cp.replan_skip(live, dry, "GTM")
        self.assertEqual(skip, {"scd"})
        self.pack("scd", box(0, 0, 1, 1))
        wp = types.SimpleNamespace(
            ZONE_RULES={"GTM": {"plan_units": True}},
            load_state=lambda: "STATE",
            units_of_state=lambda st, iso: [("g1", "G1", box(0, 0, 1, 1))],
            to_ll=lambda g: g,
        )
        with mock.patch.dict(sys.modules, {"world_plan": wp}):
            got = ou.row_extents([{"id": "scd_new", "units": {"GTM": ["g1"]}}], {"GTM": {"kind": "geoBoundaries"}}, skip=skip)
        self.assertAlmostEqual(got["scd_new"].symmetric_difference(box(0, 0, 1, 1)).area, 0, places=9)


class LostCover(unittest.TestCase):
    """T-4743 / T-5725: lost_cover refuses a regroup that leaves a shipped unit uncovered, passes when all stay covered."""

    def test_lost_cover_refuses_dropped_box_and_passes_full_cover(self):
        import numpy as np
        import plan_zones as pz
        b1, b2 = box(0, 0, 0.1, 0.1), box(0.1, 0, 0.2, 0.1)
        both = shapely.union_all([b1, b2])
        pop = types.SimpleNamespace(inside=lambda g: (np.array([]), np.array([]), np.array([], float)))
        base = {"iso": "XXX", "old": {"shp": ["u1", "u2"]}, "shipped": ["shp"], "before": {"shp": both}}
        pz._REFUSED.clear()
        self.assertEqual(pz.check_cover({}, [{**base, "cover": [b1, b2]}], pop), [])
        lost = pz.lost_cover({}, [{**base, "cover": [b1]}], pop)
        self.assertEqual(len(lost), 1)
        self.assertGreater(lost[0][2], pz.LOST_KM2)
        self.assertTrue(pz.check_cover({}, [{**base, "cover": [b1]}], pop))

    def test_sliver_empty_only_after_projection_counts_as_zero(self):
        import plan_zones as pz
        sliver = box(0, 0, 0.1, 0.1)
        pop = types.SimpleNamespace(inside=lambda g: self.fail("pop.inside called for an empty projection"))
        changes = [{"iso": "XXX", "old": {"shp": ["u1"]}, "shipped": ["shp"], "before": {"shp": sliver}, "cover": []}]
        with mock.patch.object(pz, "to_moll", lambda g: shapely.Polygon()):
            self.assertEqual(pz.lost_cover({}, changes, pop), [("XXX", "shp", 0.0, 0)])


if __name__ == "__main__":
    unittest.main()
