import csv
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import hotel_rooms as H


class Hotels(unittest.TestCase):
    def test_overlapping_extracts_count_a_node_and_way_once_each(self):
        with TemporaryDirectory() as tmp, patch.object(H.osm, "HOTELS", Path(tmp)):
            for name in ("a", "b"):
                with gzip.open(H.osm.hotels_path(name), "wt") as f:
                    json.dump([[7, 1, 2, 0, 80], [-7, 1, 2, 1, 8]], f)
            points, sources = H.hotels(set(Path(tmp).iterdir()))
        self.assertEqual(sources, ["a.json.gz"] * 2)
        self.assertEqual(points[:, 3].tolist(), [80, 8])

    def test_coverage_needs_one_complete_place(self):
        places = [{"iso2": "A", "extracts": ["north", "east"]},
                  {"iso2": "B", "extracts": ["north"]}, {"iso2": "B", "extracts": ["south"]}]
        with patch.object(H.osm, "shipped", return_value=places):
            self.assertEqual(H.coverage({H.osm.hotels_path("north")}), {"B"})

    def test_fill_by_kind_country_and_neighbours(self):
        points = np.array([[0, 0, 0, 100], [5, 0, 0, 25], [0, 0, 0, 0],
                           [0, 0, 1, 10], [0, 0, 1, 301], [0, 0, 0, 3003]], float)
        rooms = H.fill(points, np.array(["A", "B", "A", "A", "A", "A"]))
        base = (math.log(100) + 20 * math.log(50)) / 21
        local = math.exp(base + (math.log(100) - base) / 9)
        np.testing.assert_allclose(rooms, [100, 25, local, 10, 10, local])

    def test_cell_uses_mean_hotel_point_and_sums_rooms(self):
        self.assertEqual(H.cells([139.048, 139.0482], [35.239, 35.239], [10, 90]),
                         [[139.0481, 35.239, 100]])

    def test_usual_uses_mapped_people_and_visits_use_origin_population(self):
        rows = {"a": {"country": "A", "pop": 2e6}, "b": {"country": "B", "pop": 300},
                "c": {"country": "B", "pop": 700}}
        rates = H.rates(rows, [5, 10, 40], {"A>B": 1}, {"B"})
        self.assertNotIn("A", rates)
        self.assertEqual(rates["B"]["usual"], .05)
        self.assertAlmostEqual(rates["B"]["home"], 1900 / (1900 + 365))


class Holidays(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name("holiday_places.csv").open(encoding="utf-8", newline="") as f:
            self.rows = list(csv.DictReader(f))

    def test_one_whole_place_row_per_id_and_cited_counts(self):
        ids = set()
        for r in self.rows:
            self.assertTrue(r["source"].strip(), r["name"])
            self.assertGreater(int(r["people"]), 0)
            if r["km"]:
                self.assertGreater(float(r["km"]), 0)
                self.assertGreaterEqual(int(r["visits"]), 0)
                self.assertGreaterEqual(float(r["nearby"]), 0)
            else:
                self.assertNotIn(r["id"], ids)
                ids.add(r["id"])
                self.assertTrue(r["faraway"] or r["nearby"] or r["full_share"])
                if r["full_share"]:
                    self.assertTrue(0 < float(r["full_share"]) <= 1)

    def test_resort_points_keep_each_towns_visits_and_nearby_total(self):
        cfg = json.loads(Path(__file__).with_name("market_tourism.json").read_bytes())
        groups = {}
        for r in self.rows:
            if r["km"]:
                groups.setdefault(r["name"], []).append(r)
        self.assertEqual(set(groups), {t["name"] for t in cfg["towns"]})
        for town in cfg["towns"]:
            with self.subTest(town=town["name"]):
                rows = groups[town["name"]]
                if "spots" in town:
                    points = [[float(r["lon"]), float(r["lat"])] for r in rows]
                    self.assertCountEqual(points, town["spots"])
                else:
                    self.assertEqual(len(rows), 1)
                self.assertEqual(sum(int(r["visits"]) for r in rows), town["visitors"])
                nearby = sum(round(float(r["nearby"]) * 1e6) for r in rows)
                self.assertEqual(nearby, round(cfg["beta"] * town["visitors"] / 365 * 1e6))

