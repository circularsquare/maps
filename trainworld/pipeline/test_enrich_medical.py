"""T-203: medical facilities and hospital buildings mapped as OSM multipolygon relations keep
their members in Overpass queries (`out geom;`, not `out geom tags;`), build valid polygons with
holes/multi-parcels, merge contained duplicates, and pick up building floor area."""
import os
import sys
import unittest
from unittest.mock import patch

from shapely.geometry import Point, box

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enrich_medical as med
import overpass


def ring(w, s, e, n):
    return [
        {"lat": s, "lon": w},
        {"lat": s, "lon": e},
        {"lat": n, "lon": e},
        {"lat": n, "lon": w},
        {"lat": s, "lon": w},
    ]


class MedicalMultipolygons(unittest.TestCase):
    def test_queries_use_out_geom_for_relation_members(self):
        q = med.facilities_query(40.5, -74.2, 41.0, -73.7)
        self.assertIn('nwr["amenity"~"^(hospital|clinic|doctors|dentist)$"](40.5,-74.2,41.0,-73.7);', q)
        self.assertIn('nwr["healthcare"~"^(hospital|clinic|doctor|dentist)$"](40.5,-74.2,41.0,-73.7);', q)
        self.assertTrue(q.endswith("out geom;"))
        self.assertNotIn("out geom tags", q)

        bq = med.buildings_query([{"poly": box(-74.02, 40.70, -74.00, 40.72)}])
        self.assertIn('wr["building"](40.70000,-74.02000,40.72000,-74.00000);', bq)
        self.assertTrue(bq.endswith("out geom;"))
        self.assertNotIn("out geom tags", bq)

    def test_multipolygon_hospital_with_split_outer_and_hole(self):
        boundary = box(-74.1, 40.6, -73.9, 40.8)
        # Outer ring split across two open ways, plus an inner hole (1/4 of outer area) and a node member
        campus = {
            "type": "relation",
            "id": 101,
            "tags": {"type": "multipolygon", "amenity": "hospital", "name": "City Medical Center"},
            "members": [
                {"type": "way", "ref": 1, "role": "outer", "geometry": [
                    {"lat": 40.70, "lon": -74.02}, {"lat": 40.70, "lon": -74.00}, {"lat": 40.72, "lon": -74.00},
                ]},
                {"type": "way", "ref": 2, "role": "outer", "geometry": [
                    {"lat": 40.72, "lon": -74.00}, {"lat": 40.72, "lon": -74.02}, {"lat": 40.70, "lon": -74.02},
                ]},
                {"type": "way", "ref": 3, "role": "inner", "geometry": ring(-74.015, 40.705, -74.005, 40.715)},
                {"type": "node", "ref": 4, "role": "label"},
            ],
        }
        courtyard_bldg = {
            "type": "relation",
            "id": 201,
            "tags": {"type": "multipolygon", "building": "hospital", "building:levels": "4"},
            "members": [
                {"type": "way", "ref": 10, "role": "outer", "geometry": ring(-74.019, 40.701, -74.016, 40.704)},
                {"type": "way", "ref": 11, "role": "inner", "geometry": ring(-74.018, 40.702, -74.017, 40.703)},
            ],
        }
        hole_bldg = {
            "type": "way",
            "id": 202,
            "tags": {"building": "yes", "building:levels": "10"},
            "geometry": ring(-74.012, 40.708, -74.008, 40.712),
        }
        queries = {}

        def fake_fetch(name, q):
            queries[name] = q
            if "osm_medical_" in name:
                return {"elements": [campus]}
            return {"elements": [courtyard_bldg, hole_bldg]}

        with patch.object(overpass, "fetch", side_effect=fake_fetch):
            kept, merged = med.facilities("nyc", boundary)

        self.assertEqual(merged, 0)
        self.assertEqual(len(kept), 1)
        h = kept[0]
        self.assertEqual(h["osm"], "r101")
        self.assertEqual(h["kind"], "hospital")
        self.assertTrue(h["poly"].covers(Point(h["lon"], h["lat"])))
        expected_ha = overpass.area_m2(box(-74.02, 40.70, -74.00, 40.72)) * 0.75 / 1e4
        self.assertAlmostEqual(h["ha"], expected_ha, places=3)

        bldg_m2 = overpass.area_m2(overpass.polygon(courtyard_bldg))
        self.assertAlmostEqual(h["footprint_tagged_m2"], bldg_m2, places=1)
        self.assertAlmostEqual(h["floor_tagged_m2"], bldg_m2 * 4.0, places=1)
        self.assertEqual(h.get("footprint_bare_m2", 0.0), 0.0)
        for q in queries.values():
            self.assertTrue(q.endswith("out geom;"))
            self.assertNotIn("out geom tags", q)

    def test_multi_parcel_hospital_merges_inner_features_and_keeps_max_beds(self):
        boundary = box(-74.1, 40.6, -73.9, 40.8)
        campus = {
            "type": "relation",
            "id": 200,
            "tags": {"type": "multipolygon", "healthcare": "hospital", "name": "Two-Parcel Hospital"},
            "members": [
                {"type": "way", "ref": 20, "role": "outer", "geometry": ring(-74.04, 40.70, -74.03, 40.71)},
                {"type": "way", "ref": 21, "role": "", "geometry": ring(-74.02, 40.70, -74.01, 40.71)},
            ],
        }
        node_in_west = {
            "type": "node",
            "id": 301,
            "lat": 40.705,
            "lon": -74.035,
            "tags": {"amenity": "hospital", "beds": "450"},
        }
        way_in_east = {
            "type": "way",
            "id": 302,
            "tags": {"amenity": "hospital", "beds": "300"},
            "geometry": ring(-74.018, 40.702, -74.012, 40.708),
        }
        bldg_west = {
            "type": "way",
            "id": 401,
            "tags": {"building": "hospital"},
            "geometry": ring(-74.038, 40.702, -74.032, 40.708),
        }
        bldg_east = {
            "type": "way",
            "id": 402,
            "tags": {"building": "hospital", "building:levels": "5"},
            "geometry": ring(-74.018, 40.702, -74.012, 40.708),
        }
        bldg_gap = {
            "type": "way",
            "id": 403,
            "tags": {"building": "commercial", "building:levels": "20"},
            "geometry": ring(-74.028, 40.702, -74.022, 40.708),
        }

        def fake_fetch(name, q):
            if "osm_medical_" in name:
                return {"elements": [campus, node_in_west, way_in_east]}
            return {"elements": [bldg_west, bldg_east, bldg_gap]}

        with patch.object(overpass, "fetch", side_effect=fake_fetch):
            kept, merged = med.facilities("nyc", boundary)

        self.assertEqual(merged, 2)
        self.assertEqual(len(kept), 1)
        h = kept[0]
        self.assertEqual(h["osm"], "r200")
        self.assertEqual(h["beds"], 450.0)
        west_m2 = overpass.area_m2(overpass.polygon(bldg_west))
        east_m2 = overpass.area_m2(overpass.polygon(bldg_east))
        self.assertAlmostEqual(h["footprint_bare_m2"], west_m2, places=1)
        self.assertAlmostEqual(h["footprint_tagged_m2"], east_m2, places=1)
        self.assertAlmostEqual(h["floor_tagged_m2"], east_m2 * 5.0, places=1)

    def test_legacy_relation_without_members_skipped_cleanly(self):
        boundary = box(-74.1, 40.6, -73.9, 40.8)
        stale_rel = {"type": "relation", "id": 500, "tags": {"amenity": "hospital", "name": "Stale"}}
        clinic_node = {"type": "node", "id": 501, "lat": 40.71, "lon": -74.01, "tags": {"amenity": "clinic"}}

        with patch.object(overpass, "fetch", return_value={"elements": [stale_rel, clinic_node]}):
            kept, merged = med.facilities("nyc", boundary)

        self.assertEqual(merged, 0)
        self.assertEqual([r["osm"] for r in kept], ["n501"])

    def test_keep_mode_reads_multipolygon_from_cache(self):
        campus = {
            "type": "relation",
            "id": 600,
            "tags": {"type": "multipolygon", "amenity": "hospital", "beds": "600"},
            "members": [
                {"type": "way", "ref": 60, "role": "outer", "geometry": ring(-74.02, 40.70, -74.01, 40.71)},
            ],
        }
        seen_q = {}

        def fake_fetch(name, q):
            seen_q[name] = q
            if "osm_medical_" in name:
                return {"elements": [campus]}
            return {"elements": []}

        with patch.object(overpass, "fetch", side_effect=fake_fetch):
            kept, merged = med.facilities("nyc", keep={"r600"})

        self.assertEqual(merged, 0)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["osm"], "r600")
        self.assertEqual(kept[0]["beds"], 600.0)
        self.assertGreater(kept[0]["ha"], 0.0)
        self.assertEqual(seen_q[f"{med.SUB}osm_medical_nyc"], "")


if __name__ == "__main__":
    unittest.main()
