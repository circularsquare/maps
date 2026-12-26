import csv
import gzip
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import h3
import holiday_places
import hotel_rooms as H
import market_zones as MZ
import world_field as W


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


def listed(place, **given):
    return {"name": place, "id": place, "lon": 0.0, "lat": 0.0, "people": 1000.0, "km": None, "faraway": None, "nearby": None,
            "full_share": None, "visits": None, "source": "a count", **given}


def places(rooms, rows=(), people=1000, **more):
    """`Holidays` for place "a" west of longitude 1 and "b" east of it, both in AA (a usual 0.01 rooms a person, half of
    the guests from home), and `more`; nothing lies north of latitude 10."""
    def locate(ids, lon, lat):
        return np.where(np.asarray(lat) > 10, -1, np.where(np.asarray(lon) < 1, 0, 1))
    return holiday_places.Holidays({"a": (people, "AA"), "b": (people, "AA"), **more},
                             {"countries": {"AA": {"usual": .01, "home": .5}}, "cells": rooms}, list(rows), locate)


class Extras(unittest.TestCase):
    """The rule, notes/T-7600-holidays.md."""

    def test_only_rooms_over_the_usual_number_count(self):
        h = places([[0, 0, 60], [.5, 0, 50], [2, 0, 10]])
        np.testing.assert_allclose(h.totals("a"), [100 * 100 * .5, 50 * 100 * .5, 0])
        np.testing.assert_allclose(h.totals("b"), 0)
        np.testing.assert_allclose(h.extras("a")[0].share, [60 / 110, 50 / 110])
        self.assertEqual(h.extras("a", 1000, "ZZ"), [])      # a country with no rate

    def test_a_listed_place_goes_70_percent_faraway_and_the_whole_way_nearby(self):
        h = places([[0, 0, 110]], [listed("a", faraway=15000.0, nearby=9000.0), listed("b", faraway=1000.0, lon=2.5)])
        np.testing.assert_allclose(h.totals("a"), [5000 + .7 * 10000, 9000, 0])
        # below the usual number the way starts at 0; with no hotels the row's own point takes it
        part, = h.extras("b")
        self.assertEqual((part.lon.tolist(), part.share.tolist()), ([2.5], [1]))
        self.assertAlmostEqual(part.faraway, 700)

    def test_a_towns_hotels_leave_only_the_nearby_count(self):
        town = listed("a", km=5.0, nearby=700.0, visits=365.0)
        overlapping = listed("a", km=5.0, nearby=300.0, visits=0.0, lon=.01)
        h = places([[0, 0, 60], [.5, 0, 50]], [town, overlapping])
        np.testing.assert_allclose(h.totals("a"), [5000, 50 * 40 * .5 + 1000, 365])
        self.assertEqual([p.lon.tolist() for p in h.extras("a")], [[0, .5], [.5], [0], [0]])

    def test_a_row_goes_to_the_place_of_its_point_or_is_left_out(self):
        h = places([[0, 0, 60]], [listed("b", faraway=1.0), listed("a", faraway=2.0), listed("sea", lat=20.0, faraway=3.0),
                                  listed("b", lon=2.0, source=" ", faraway=4.0)], people=1300)
        self.assertEqual(h.whole["a"]["faraway"], 1)
        self.assertEqual(h.misplaced(), ["a (a): a has a whole-place row already", "sea (sea): its point is in no place",
                                         "b (b): no source", "b: its point is in a, its id says b"])
        self.assertEqual(places([[0, 0, 60]], [listed("a", faraway=1.0)], people=1300).misplaced(),
                         ["a: a has 1,300 people, 1,000 when its number was set"])

    def test_only_what_moves_a_near_sum_changes_the_key(self):
        key = lambda rooms=60, **r: places([[0, 0, rooms]], [listed("a", nearby=5.0, **r)]).key
        self.assertEqual(key(), key(faraway=9.0))
        self.assertNotEqual(key(), key(rooms=61))
        self.assertNotEqual(key(), key(lon=.1))

    def test_a_file_shares_them_over_zones_and_squares(self):
        """Two zones side by side, the hotels in the west one and in a square of no zone nearest the east one."""
        lon = lambda km: float(np.degrees(km * 1000 / MZ.R_EARTH))
        h = places([[lon(1), 0, 30], [lon(13), 0, 80]])
        z = {"frame": {"lon": 0.0, "lat": 0.0}, "zones": [[0, 0], [1, 0]],
             "sites": [[1100., 0., 400., 0., 0], [4000., 0., 100., 0., 0], [11000., 0., 500., 0., 1]]}
        f = MZ.holiday_fields("a", h, z, [0, 0, 1], "AA")
        self.assertEqual(f["hol"], [[0, round(5000 * 3 / 11, 3), round(2500 * 3 / 11, 3), 0], [1, round(5000 * 8 / 11, 3), round(2500 * 8 / 11, 3), 0]])
        self.assertEqual(f["hol_sq"], [[0, 30], [2, 80]])

        sys.path.append(str(Path(__file__).resolve().parents[1] / "checks"))
        import market_check
        m = {**z, **f, "zone_nh": [1.0, 1.0], "hol_key": h.key}
        faults = lambda **change: market_check.holiday_faults({**m, **change}, h, "a", 1, 2)
        self.assertEqual(faults(), [])
        self.assertIn("another rooms file", *faults(hol_key="old"))
        self.assertIn("hol faraway adds up", *faults(hol=[[0, 9000, 2500, 0]]))
        self.assertIn("not one", *faults(hol=[[2, 5000, 2500, 0]]))
        self.assertIn("hol_sq", *faults(hol_sq=[[3, 110]]))
        for k in ("hol", "hol_sq", "zone_nh"):
            self.assertIn(f"hol_key without {k} ", *market_check.holiday_faults({n: v for n, v in m.items() if n != k}, h, "a", 1, 2))
        self.assertIn("no holiday fields", *market_check.holiday_faults(z, h, "a", 1, 2))

    def test_the_field_takes_them_in_the_places_own_country(self):
        """b's hotels stand nearest a cell of BB; their people go to AA's nearest cell. No tail weight moves."""
        cells = [h3.latlng_to_cell(0, x, 5) for x in (0, 2, 2.2)]
        at = np.array([h3.cell_to_latlng(c) for c in cells])
        order = np.argsort([h3.str_to_int(c) for c in cells])
        r5 = W.Level(5, np.array([h3.str_to_int(c) for c in cells], np.uint64)[order], at[order, 1], at[order, 0],
                     np.full(3, 1e4), np.full(3, MZ.RULE["y_us"]), np.array([0, 0, 1])[order], np.zeros(3, np.int64))
        r4 = W._coarsen(r5, 4)
        wf = SimpleNamespace(r5=r5, r4=r4, r3=W._coarsen(r4, 3), countries=[{"iso2": "AA"}, {"iso2": "BB"}])
        F = MZ.Field(wf=wf, ex=np.zeros(3))
        h = places([[2.2, 0, 110]])
        G = F.with_holidays(h)
        self.assertAlmostEqual(G.a[0][np.argmin(abs(r5.lon - 2))], 1e4 + 2500)
        self.assertAlmostEqual(G.a[2].sum(), 3e4 + 2500)
        self.assertIs(G.tb, F.tb)
        ground = MZ.ground(W.km(0, 0, r5.lon, r5.lat), MZ.RULE)
        self.assertAlmostEqual(G.ground_sum(0, 0, 0, 1.0), float((np.where(r5.country == 0, 1, MZ.RULE["border"]) * G.a[0] * ground).sum()))
        self.assertEqual(F.ground_sum(0, 0, 0, 1.0), F.normalisers(0, 0, 0, 1.0)[0])
