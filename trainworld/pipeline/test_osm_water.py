"""T-3568: OSM water masks cut `man_made=pier` areas from sea and inland water before rasterising,
keeping wide slips wet, detached piers dry, and 50 m opening behaviour intact."""
import os
import sys
import unittest
from unittest.mock import patch

from shapely.geometry import box

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osm_water
import water

LON0, LAT0 = -74.00, 40.70  # New York harbour latitude


def rect_ll(x0, y0, x1, y1):
    w, s = water.to_lonlat(x0, y0, LON0, LAT0)
    e, n = water.to_lonlat(x1, y1, LON0, LAT0)
    return box(float(w), float(s), float(e), float(n))


def build_test_mask(sea_polys, inland_polys, pier_polys, opening=2):
    w, s = water.to_lonlat(0.0, 0.0, LON0, LAT0)
    e, n = water.to_lonlat(1000.0, 1000.0, LON0, LAT0)
    bbox = (float(w), float(s), float(e), float(n))
    with patch.object(osm_water, "sea", return_value=list(sea_polys)), \
         patch.object(osm_water, "inland", return_value=list(inland_polys)), \
         patch.object(osm_water, "piers", return_value=list(pier_polys)):
        mask, info = water.build_mask(
            LON0, LAT0, bbox, 25.0, None, None, pad_m=0.0, source=osm_water.source(["us/new-york"])
        )
    if opening > 1:
        mask = mask.without_narrow(opening)
    return mask, info


class PierCutting(unittest.TestCase):
    def test_pier_cut_from_sea_and_slips_stay_wet(self):
        harbour = rect_ll(0, 0, 1000, 1000)
        pier1 = rect_ll(0, 200, 300, 300)  # 100 m wide
        pier2 = rect_ll(0, 400, 300, 500)  # 100 m wide; 100 m slip between them
        mask, info = build_test_mask([harbour], [], [pier1, pier2], opening=2)
        self.assertEqual(info["pier_polygons"], 2)
        self.assertFalse(bool(mask.is_water(150.0, 250.0)[0]))
        self.assertFalse(bool(mask.is_water(150.0, 450.0)[0]))
        self.assertTrue(bool(mask.is_water(150.0, 350.0)[0]))
        self.assertTrue(bool(mask.is_water(500.0, 350.0)[0]))

    def test_pier_cut_from_overlapping_sea_and_inland(self):
        sea_poly = rect_ll(0, 0, 600, 1000)
        river_poly = rect_ll(400, 0, 1000, 1000)  # overlaps sea on x in [400, 600]
        pier = rect_ll(350, 400, 650, 500)
        mask, _ = build_test_mask([sea_poly], [river_poly], [pier], opening=2)
        self.assertFalse(bool(mask.is_water(375.0, 450.0)[0]))
        self.assertFalse(bool(mask.is_water(500.0, 450.0)[0]))
        self.assertFalse(bool(mask.is_water(625.0, 450.0)[0]))
        self.assertTrue(bool(mask.is_water(500.0, 200.0)[0]))
        self.assertTrue(bool(mask.is_water(500.0, 700.0)[0]))

    def test_detached_pier_cuts_interior_hole(self):
        harbour = rect_ll(0, 0, 1000, 1000)
        detached = rect_ll(400, 400, 500, 500)
        mask, _ = build_test_mask([harbour], [], [detached], opening=2)
        self.assertFalse(bool(mask.is_water(450.0, 450.0)[0]))
        for x, y in ((300.0, 450.0), (600.0, 450.0), (450.0, 300.0), (450.0, 600.0)):
            self.assertTrue(bool(mask.is_water(x, y)[0]))

    def test_duplicate_piers_from_adjacent_extracts(self):
        harbour = rect_ll(0, 0, 1000, 1000)
        pier_ny = rect_ll(0, 300, 300, 400)
        pier_nj = rect_ll(0, 300, 300, 400)
        mask, info = build_test_mask([harbour], [], [pier_ny, pier_nj], opening=2)
        self.assertEqual(info["pier_polygons"], 2)
        self.assertFalse(bool(mask.is_water(150.0, 350.0)[0]))
        self.assertTrue(bool(mask.is_water(500.0, 350.0)[0]))

    def test_narrow_slip_dropped_by_opening_pier_stays_land(self):
        harbour = rect_ll(0, 0, 1000, 1000)
        pier1 = rect_ll(0, 200, 300, 300)
        pier2 = rect_ll(0, 325, 300, 425)  # 25 m (1-cell) slip between 300 and 325
        raw, _ = build_test_mask([harbour], [], [pier1, pier2], opening=1)
        self.assertFalse(bool(raw.is_water(150.0, 250.0)[0]))
        self.assertTrue(bool(raw.is_water(150.0, 312.5)[0]))
        self.assertFalse(bool(raw.is_water(150.0, 375.0)[0]))
        opened = raw.without_narrow(2)
        self.assertFalse(bool(opened.is_water(150.0, 250.0)[0]))
        self.assertFalse(bool(opened.is_water(150.0, 312.5)[0]))
        self.assertFalse(bool(opened.is_water(150.0, 375.0)[0]))
        self.assertTrue(bool(opened.is_water(500.0, 312.5)[0]))

    def test_cut_piers_untouched_and_fully_covered(self):
        far_lake = box(0.0, 0.0, 0.1, 0.1)
        small_pond = box(1.0, 1.0, 1.01, 1.01)
        big_pier = box(0.99, 0.99, 1.02, 1.02)
        got = osm_water.cut_piers([far_lake, small_pond], [big_pier])
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0].area, far_lake.area, places=9)
        self.assertEqual(len(osm_water.cut_piers([far_lake], [])), 1)

    def test_patch_osmconf_enables_closed_pier_ways(self):
        sample = (
            "[general]\n"
            "closed_ways_are_polygons=aeroway,building\n"
            "[multipolygons]\n"
            "attributes=name,type,man_made\n"
        )
        patched = osm_water._patch_osmconf(sample)
        self.assertIn("closed_ways_are_polygons=waterway,man_made=pier,aeroway,", patched)
        self.assertIn("attributes=name,type,waterway,water,man_made", patched)


if __name__ == "__main__":
    unittest.main()
