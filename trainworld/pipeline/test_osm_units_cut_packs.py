"""T-5606: cut_packs cuts neighbouring packs out of a row's land even when the land or a pack's shape is invalid.
T-5609: osm_units' two-shape GEOS calls answer for valid shapes GEOS refuses."""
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



class NearlyCoincident(unittest.TestCase):
    """T-5609: Al-Kut's outline and its neighbour Ali Al-Gharbi (row akl), both valid, clipped to 0.003 degree around
    where GEOS 3.11 raised "side location conflict" on `g.intersects(whole)` in build."""
    AKL = wkt.loads("POLYGON ((46.55116458871945 32.79077533709955, 46.553652114000045 32.79396247900007, "
                    "46.553652114000045 32.79677533709955, 46.55650605203508 32.79677533709955, "
                    "46.55650605203508 32.79077533709955, 46.55116458871945 32.79077533709955))")
    AKX = wkt.loads("MULTIPOLYGON (((46.55050605203508 32.79077533709955, 46.55050605203508 32.79677533709955, "
                    "46.55398191917566 32.79677533709955, 46.553030184894496 32.79077533709955, "
                    "46.55050605203508 32.79077533709955)), ((46.55350605203508 32.79377533709955, "
                    "46.553652114000045 32.79469615271703, 46.553652114000045 32.79396247900007, "
                    "46.55350605203508 32.79377533709955)))")

    def test_valid_shapes_geos_refuses_are_answered(self):
        a, b = self.AKL, self.AKX
        self.assertTrue(a.is_valid and b.is_valid)
        with self.assertRaises(shapely.errors.GEOSException):
            a.intersects(b)
        self.assertTrue(ou._geos(a, "intersects", b))
        self.assertAlmostEqual(ou._meet(a, b).area, a.intersection(b).area, places=9)
        # an STRtree predicate query prepares its query shape, and the prepared intersects does not raise (so needs no retry)
        self.assertEqual(shapely.STRtree([box(0, 0, 1, 1), b]).query(a, predicate="intersects").tolist(), [1])


if __name__ == "__main__":
    unittest.main()
