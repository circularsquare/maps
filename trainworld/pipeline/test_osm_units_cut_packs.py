"""T-5606: cut_packs cuts neighbouring packs out of a row's land even when the land or a pack's shape is invalid."""
import json
import os
import tempfile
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
        got = ou.cut_packs(LAND, {"own"})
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


if __name__ == "__main__":
    unittest.main()
