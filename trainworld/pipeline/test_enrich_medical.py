"""Medical multipolygons preserve holes and separate parcels, merge contained
duplicates, and include building floor area."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point, box

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enrich_medical as med
import hospital_beds
import osm_elements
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
    def test_shipped_outline(self):
        """docs/world-run.md, The light pass."""
        import outlines
        with tempfile.TemporaryDirectory() as tmp, patch.object(outlines, "PACKS", Path(tmp)):
            path = Path(tmp, "test.boundary.geojson")
            data = json.dumps(box(1, 2, 3, 4).__geo_interface__).encode()
            path.write_bytes(data)
            with (patch.object(med.b, "build_boundary", side_effect=AssertionError),
                  patch.object(med, "require_caches", side_effect=FileNotFoundError) as require,
                  self.assertRaises(FileNotFoundError)):
                med.update_pack("test")
            self.assertTrue(require.call_args.args[1].equals(box(1, 2, 3, 4)))
            self.assertEqual(path.read_bytes(), data)

    def test_missing_hospital_buildings(self):
        with (patch.object(overpass, "cache_path", side_effect=["medical", None]),
              patch.object(med, "facility_sites", return_value=([dict(kind="hospital", poly=box(0, 0, 1, 1))], 0)),
              self.assertRaisesRegex(FileNotFoundError, "hospital_buildings")):
            med.require_caches("test", box(0, 0, 2, 2))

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
        with patch.object(osm_elements, "medical", return_value=[campus]), \
                patch.object(osm_elements, "hospital_buildings", return_value=[courtyard_bldg, hole_bldg]):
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

        with patch.object(osm_elements, "medical", return_value=[campus, node_in_west, way_in_east]), \
                patch.object(osm_elements, "hospital_buildings", return_value=[bldg_west, bldg_east, bldg_gap]):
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

        with patch.object(osm_elements, "medical", return_value=[stale_rel, clinic_node]):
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
        with patch.object(osm_elements, "medical", return_value=[campus]) as medical, \
                patch.object(osm_elements, "hospital_buildings", return_value=[]):
            kept, merged = med.facilities("nyc", keep={"r600"})

        self.assertEqual(merged, 0)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["osm"], "r600")
        self.assertEqual(kept[0]["beds"], 600.0)
        self.assertGreater(kept[0]["ha"], 0.0)
        medical.assert_called_once_with("nyc", None)


# docs/demand-rules.md M30.
class MedicalDraw(unittest.TestCase):
    def setUp(self):
        self.table = med.load_table()
        self.table["beds_per_1000"]["US"] = ["test", 1.0]
        self.allowance = self.table["cap_max_beds"]
        self.cap = self.table["cap_min_beds"]

    def enrich(self, target, kinds, cells, repeat=False):
        nodes = [dict(type="node", id=i, lat=40.71, lon=-74.01, tags=dict(amenity=k))
                 for i, k in enumerate(kinds)]
        with tempfile.TemporaryDirectory() as folder, \
                patch.multiple(med.b, PACKS=folder, WORK=folder, CITIES={"nyc": {"iso2": "US"}}), \
                patch.object(med.b, "build_boundary", return_value=box(-74.1, 40.6, -73.9, 40.8)), \
                patch.object(med, "load_table", return_value=self.table), \
                patch.object(osm_elements, "medical", return_value=nodes), \
                patch.object(osm_elements, "source", return_value="fixture"), \
                patch.object(med.air, "cell_of", side_effect=[(c, 0) for c in cells] * 2), \
                patch("builtins.print"):
            stem = Path(folder) / "nyc"
            header = {"arrays": [dict(name="h3", count=3, offset=0, dtype="u64")]}
            buf = med.packio.replace_cell_arrays(header, np.arange(3, dtype="<u8").tobytes(),
                                                {"pop": [target * 250, target * 750, 0], "jobs": [0, 0, 7]})
            med.packio.write(str(stem), header, buf)
            med.main()
            data = stem.with_suffix(".bin").read_bytes()
            if repeat:
                med.main()
                self.assertEqual(data, stem.with_suffix(".bin").read_bytes())
            header = json.loads(stem.with_suffix(".json").read_text())
            a = next(a for a in header["arrays"] if a["name"] == "medical_visits")
            return np.frombuffer(data, "<f4", a["count"], a["offset"]), header["medical"]

    def test_capped_hospital_and_only_excess_by_population(self):
        visits, audit = self.enrich(self.cap + self.allowance + 100, ["hospital"], [2], repeat=True)
        np.testing.assert_array_equal(visits, [25000, 75000, self.cap * med.VISITS_PER_BED])
        self.assertEqual(audit["beds"]["beds"], self.cap)
        self.assertEqual(audit["size_total"], (self.cap + 100) * med.VISITS_PER_BED)
        self.assertEqual(audit["facilities"], 1)

    def test_no_hospitals(self):
        for kinds in ([], ["clinic"]):
            visits, audit = self.enrich(self.allowance + 100, kinds, [2] * len(kinds))
            np.testing.assert_array_equal(visits, [25000, 75000, 10000 if kinds else 0])
            self.assertEqual(audit["located_share"], 1)
            self.assertEqual(audit["beds"]["national_beds"], self.allowance + 100)
            for key in ("beds", "raw_beds", "scale", "capped_sites"):
                self.assertEqual(audit["beds"][key], 0)

    def test_at_allowance_preserves_jobs_or_mapped_draw(self):
        for kinds, expected in (([], 7), (["clinic"], 10000)):
            visits, _ = self.enrich(self.allowance, kinds, [2] * len(kinds))
            np.testing.assert_array_equal(visits, [0, 0, expected])

    def test_sufficient_capacity(self):
        visits, _ = self.enrich(500, ["hospital", "dentist"], [0, 1])
        np.testing.assert_array_equal(visits, [500000, 3000, 0])

    def test_omitted_hospital_consumes_beds_without_improving_coverage(self):
        visits, audit = self.enrich(self.cap + self.allowance + 100, ["hospital"], [None])
        np.testing.assert_array_equal(visits, [25000, 75000, 0])
        self.assertEqual(audit["located_share"], 0)
        self.assertEqual(audit["omitted"], 1)
        visits, _ = self.enrich(500, ["hospital"], [None])
        np.testing.assert_array_equal(visits, [0, 0, 0])

    def test_spread_cannot_mask_failed_lookup(self):
        with self.assertRaisesRegex(ValueError, "medical location coverage"):
            self.enrich(self.allowance + 100, ["clinic", "dentist"], [None, None])

    def test_survey_skips_empty_hospitals(self):
        with patch.object(hospital_beds, "packs", return_value=["nyc"]), \
                patch.object(hospital_beds, "hospitals", return_value=[]), \
                patch("builtins.print") as output:
            hospital_beds.survey()
        output.assert_called_once()


if __name__ == "__main__":
    unittest.main()
