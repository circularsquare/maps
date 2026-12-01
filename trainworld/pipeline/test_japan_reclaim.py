"""T-3530: Japan's hand builders take in reclaimed coastal land via osm_units.reclaimed."""
import json
import os
import tempfile
import unittest

import numpy as np
from shapely.geometry import Polygon, box

import japan


class JapanReclaim(unittest.TestCase):
    def test_reclaimed_strip_joins_longest_border_pref(self):
        a = box(139.70, 35.50, 139.80, 35.52)
        b = box(139.70, 35.48, 139.74, 35.50)
        strip = box(139.74, 35.48, 139.80, 35.50)
        sea = box(139.20, 35.00, 140.20, 35.50).difference(strip).difference(b)
        got = japan.reclaim_coastal("tyo", ["13", "14"], [a, b], sea=sea, foreign=Polygon(), cut_existing=False)
        self.assertGreater(got[0].area, a.area + 0.9 * strip.area)
        self.assertAlmostEqual(got[1].area, b.area, places=6)

    def test_foreign_or_neighbour_island_stays_out(self):
        a = box(139.70, 35.50, 139.80, 35.52)
        isle = box(139.803, 35.505, 139.809, 35.515)
        sea = box(139.20, 35.00, 140.40, 36.00).difference(a).difference(isle)
        kept = japan.reclaim_coastal("tyo", ["13"], [a], sea=sea, foreign=Polygon(), cut_existing=False)
        self.assertGreater(kept[0].area, a.area + 0.9 * isle.area)
        dropped = japan.reclaim_coastal("tyo", ["13"], [a], sea=sea, foreign=isle.buffer(0.001), cut_existing=False)
        self.assertAlmostEqual(dropped[0].area, a.area, places=6)

    def test_empty_sea_is_noop(self):
        a = box(138.00, 36.00, 138.20, 36.20)
        got = japan.reclaim_coastal("ngn", ["20"], [a], sea=Polygon(), foreign=Polygon(), cut_existing=False)
        self.assertAlmostEqual(got[0].area, a.area, places=6)

    def test_mesh_inside_share_on_reclaimed_coast(self):
        code = int(japan.mesh_of(35.55, 139.78))
        lat, lon = japan.mesh_sw(code)
        # Reclaimed strip on the west 32% of the mesh; mesh centre is in the sea
        boundary = box(lon, lat, lon + 0.002, lat + 1 / 240)
        n03_elsewhere = box(lon - 0.01, lat, lon - 0.005, lat + 1 / 240)
        s = japan.mesh_inside_share(np.array([code]), boundary, n03_elsewhere)
        self.assertAlmostEqual(float(s[0]), 1.0, places=6)
        # With a neighbouring prefecture covering the east 36% of the mesh, share splits evenly
        neighbour = box(lon + 0.004, lat, lon + 1 / 160, lat + 1 / 240)
        s2 = japan.mesh_inside_share(np.array([code]), boundary, neighbour)
        self.assertAlmostEqual(float(s2[0]), 0.5, places=6)

    def test_has_reclaimed_cache_marker(self):
        with tempfile.TemporaryDirectory() as td:
            old = os.path.join(td, "old.geojson")
            new = os.path.join(td, "new.geojson")
            with open(old, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "features": []}, f)
            with open(new, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "reclaimed": True, "features": []}, f)
            self.assertFalse(japan._has_reclaimed(old))
            self.assertTrue(japan._has_reclaimed(new))
            self.assertFalse(japan._has_reclaimed(os.path.join(td, "missing.geojson")))


if __name__ == "__main__":
    unittest.main()
