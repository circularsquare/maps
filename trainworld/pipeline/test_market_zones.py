"""docs/regional.md "Sites, pairs and what is solved": the field sets domestic faraway trips."""
import csv
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import market_zones as MZ  # noqa: E402
from test_holidays import listed, places  # noqa: E402
from test_border_fit import shared_cell_field  # noqa: E402


class DomesticRates(unittest.TestCase):
    def test_income_floor_before_aggregation(self):
        countries = [dict(iso2="AA", gdp=1), dict(iso2="US", gdp=1001), dict(iso2="BB", gdp=21)]
        MZ.W.floor_income(countries)
        self.assertEqual([c["gdp"] for c in countries], [20.02, 1001, 21])

    def test_income_scales_only_the_far_rate(self):
        field = shared_cell_field()
        row = dict(zone="home", lon=0.0, lat=0.0, country="BB", inc=0.5)
        base = row.copy()
        with patch.object(MZ, "g7", lambda x: x):
            MZ.domestic_rates(field, [base], table={})
        self.assertGreater(base["fh"], 0)
        MZ.domestic_rates(field, iter([row]), table={"home": {"makes": 1.5}})
        self.assertEqual(row, dict(base, fh=MZ.g7(base["fh"] * 1.5)))

    def test_unlisted_places_use_the_nearest_listed_neighbour_at_home(self):
        places = [("new", "AA", 1, 0), ("alone", "CC", 1, 0), ("across", "BB", 1.1, 0),
                  ("far", "AA", 9, 0), ("near", "AA", 3, 0)]
        table = {"across": {"makes": 2}, "far": {"makes": 0.8}, "near": {"makes": 1.2}}
        self.assertEqual(MZ.income_factors(iter(places), "makes", table), [1.2, 1, 2, 0.8, 1.2])

    def test_income_table(self):
        countries = {c["id"]: c["country"] for c in json.loads(MZ.REG.read_text(encoding="utf-8"))["cities"]}
        seen = set()
        groups = {}
        with MZ.PLACE_INCOME.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = r["id"]
                self.assertNotIn(cid, seen)
                seen.add(cid)
                income, makes = float(r["income"]), float(r["makes"])
                self.assertTrue(0.5 <= income <= 2.2, cid)
                self.assertGreater(makes, 0, cid)
                if cid in countries:
                    groups.setdefault(countries[cid], []).append((income, makes))
        self.assertTrue(groups)
        for country, rows in groups.items():
            if all(income == 1 for income, _ in rows):
                self.assertTrue(all(makes == 1 for _, makes in rows), country)

    def test_rate_uses_own_fine_cells_independently_of_built_places(self):
        field = shared_cell_field()
        row = dict(lon=0.0, lat=0.0, country="BB", inc=0.5)
        other = dict(row, lon=20.5)
        MZ.domestic_rates(field, [row])
        before = row.pop("fh")
        self.assertGreater(before, 0)
        MZ.domestic_rates(field, [row, other])
        self.assertEqual(row["fh"], before)
        self.assertGreater(other["fh"], 0)

    def test_holidays_redistribute_only_domestic_faraway_trips(self):
        field = shared_cell_field()
        rows = [dict(lon=x, lat=0.0, country="BB", inc=0.5) for x in (0.0, 3.0, 10.0)]
        abroad = dict(rows[0], country="AA")
        MZ.domestic_rates(field, [*rows, abroad], table={})
        before = [r["fh"] for r in rows]
        foreign = abroad["fh"]
        holiday = field.tb[0][0]
        rows[1].update(hh=0.5, ta=2 * holiday)
        MZ.domestic_rates(field, [*rows, abroad], table={})
        self.assertEqual(abroad["fh"], foreign)
        cells = field.wf.r5
        own = cells.country == field.country("BB")
        for row, old in zip(rows, before):
            km = MZ.W.km(row["lon"], 0, cells.lon[own], cells.lat[own])
            base = (field.tb[0][own] * MZ.far_curve(km, field.rule)).sum()
            to_holiday = MZ.far_curve(MZ.W.km(row["lon"], 0, rows[1]["lon"], 0), field.rule)
            total = row["fh"] * (base + holiday * to_holiday)
            self.assertAlmostEqual(total / (old * base), 1, delta=1e-6)
            if row is not rows[1]:
                self.assertGreater(row["fh"] * rows[1]["ta"] * to_holiday, old * holiday * to_holiday)

    def test_income_draw_preserves_departures_and_total_draw(self):
        field = shared_cell_field()
        rows = [dict(zone=z, lon=x, lat=0., country="BB", inc=0.5, ta=ta, hh=hh)
                for z, x, ta, hh in [("a", 0., 1e5, 0.), ("b", 8., 2e5, 0.5), ("c", 16., 1e5, 0.)]]
        table = {r["zone"]: dict(makes=1., income=v) for r, v in zip(rows, [0.5, 2., 1.])}
        MZ.domestic_rates(field, rows, table)
        base = [r.copy() for r in rows]

        def trips(r):
            return r["fh"] * sum(q["ta"] * q.get("th", 1.) * MZ.far_curve(
                MZ.W.km(r["lon"], 0., q["lon"], 0.), MZ.RULE) for q in rows)

        before = list(map(trips, rows))
        with patch.dict(MZ.RULE, rich_draw=["BB"]):
            MZ.domestic_rates(field, rows, table={})
            self.assertEqual([r["th"] for r in rows], [1.] * 3)
            MZ.domestic_rates(field, rows, table)
            self.assertLess(rows[0]["th"], 1.)
            self.assertGreater(rows[1]["th"], 1.)
            self.assertAlmostEqual(sum(r["ta"] * r["th"] for r in rows) / sum(r["ta"] for r in rows), 1., delta=1e-6)
            for r, old in zip(rows, before):
                self.assertAlmostEqual(trips(r) / old, 1., delta=1e-6)
            once = [r.copy() for r in rows]
            MZ.domestic_rates(field, rows, table)
            self.assertEqual(rows, once)
        MZ.domestic_rates(field, rows, table)
        self.assertEqual(rows, base)
        self.assertTrue(all("th" not in r for r in rows))

    def test_no_faraway_people_at_home(self):
        row = dict(lon=20.0, lat=0.0, country="AA", inc=0.5)
        MZ.domestic_rates(shared_cell_field(), [row])
        self.assertEqual(row["fh"], 0)

    def test_abroad_draw_is_redistributed_and_missing_income_uses_nearest(self):
        field = shared_cell_field()
        rows = [dict(zone=z, country="AA", lon=0., lat=0., ta=1000., pop=1000., inc=1.) for z in "ab"]
        income = {"a": {"makes_abroad": 1.5}}
        MZ.abroad_rates(field, rows, places([]), income)
        total = lambda: sum(r["ta"] * r["tx"] for r in rows)
        base = total()
        self.assertGreater(rows[0]["fx"], 0)
        self.assertEqual(rows[0]["fx"], rows[1]["fx"])
        rows[0].update(ta=2000., hh=0.5)
        MZ.abroad_rates(field, rows, places([[0, 0, 30]], [listed("a", full_share=.9)]), income)
        self.assertAlmostEqual(total() / base, 1, delta=1e-6)
        share = 2 / 3 + .7 * (.9 - 2 / 3)
        self.assertAlmostEqual(rows[0]["ta"] * rows[0]["tx"] / total(), share, delta=1e-6)
        self.assertAlmostEqual(rows[0]["hx"], 1 - .5 / share, delta=1e-6)
        self.assertNotIn("hx", rows[1])

    def test_empty_places_do_not_change_other_departures(self):
        field = shared_cell_field()
        hotels = places([], [listed("a", full_share=.5)], c=(0, "BB"), d=(1000, "BB"), e=(1000, "BB"))
        income = {z: {"makes_abroad": 1.} for z in "abcde"}
        rows = [dict(zone=z, country="BB", lon=lon, lat=0., ta=1000., pop=1000., inc=1.)
                for z, lon in (("d", 0.), ("e", 3.))]
        MZ.abroad_rates(field, rows, hotels, income)
        before = [row["fx"] for row in rows]
        self.assertTrue(all(math.isfinite(x) and x > 0 for x in before))
        rows.extend(dict(zone=z, country=country, lon=20., lat=0., ta=0., pop=0., inc=0., hx=.5)
                    for z, country in (("a", "AA"), ("b", "AA"), ("c", "BB")))
        with np.errstate(divide="raise", invalid="raise"):
            MZ.abroad_rates(field, rows, hotels, income)
        self.assertEqual([row["fx"] for row in rows[:2]], before)
        for row in rows[2:]:
            self.assertEqual((row["fx"], row["tx"]), (0., 0.))
            self.assertNotIn("hx", row)

    def test_nonfinite_departure_stops_before_updating_the_row(self):
        row = dict(zone="a", country="AA", lon=0., lat=0., ta=1000., pop=1000., inc=1.)
        with self.assertRaisesRegex(SystemExit, "Alpha .*non-finite fx"):
            MZ.abroad_rates(shared_cell_field(), [row], places([]), {"a": {"makes_abroad": math.inf}},
                            names={"a": "Alpha"})
        self.assertNotIn("fx", row)

    def test_domestic_multiplier_is_on_domestic_trips_only(self):
        field = shared_cell_field()

        def built():
            rows = [dict(zone=z, country="BB", lon=x, lat=0., ta=1000., pop=1000., inc=1.)
                    for z, x in (("a", 0.), ("b", 8.))]
            MZ.domestic_rates(field, rows, table={"a": {"makes": 1., "income": .5}, "b": {"makes": 1., "income": 2.}})
            MZ.abroad_rates(field, rows, places([]), {z: {"makes_abroad": 1.} for z in "ab"})
            return MZ.registry_rule(), rows, MZ.near_open(field, 0., 0., field.country("BB"), .5)

        # outside rich_draw too: income_draw only rewrites the rows of the countries in it
        for rich in (["BB"], []):
            with patch.dict(MZ.RULE, rich_draw=rich), patch.object(MZ, "g7", lambda x: x):
                rule, rows, near = built()
                with patch.dict(MZ.RULE, domestic_multiplier=2 * MZ.RULE["domestic_multiplier"]):
                    rule2, rows2, near2 = built()
            self.assertNotIn("domestic_multiplier", rule2)
            self.assertEqual(rule2["domestic"], 2 * rule["domestic"])
            self.assertEqual(rule2["border_table"], rule["border_table"])
            self.assertEqual(near2, near)
            for row, doubled in zip(rows, rows2):
                self.assertGreater(row["fh"], 0)
                self.assertGreater(row["fx"], 0)
                self.assertAlmostEqual(doubled["fh"] / row["fh"], 2., delta=1e-12)
                self.assertEqual((doubled["fx"], doubled["tx"]), (row["fx"], row["tx"]))

    def test_only_packer_inputs_enter_the_registry_hash(self):
        def key(**changes):
            with patch.dict(MZ.RULE, changes):
                return MZ.rule_hash({"market": {"rule": MZ.registry_rule()}})

        self.assertEqual(key(), key(list_strength=0))
        self.assertNotEqual(key(), key(near_abroad=0))
        with patch.object(MZ, "BORDER_FACTORS") as source:
            source.read_text.return_value = '{"factors":{"BB>AA":2,"AA>BB":5}}'
            first = key()
            self.assertEqual(MZ.registry_rule()["border_table"], {"AA": "0 5", "BB": "2 0"})
            source.read_text.return_value = '{"factors":{"BB>AA":2,"AA>BB":3}}'
            self.assertNotEqual(first, key())
        self.assertEqual(key(), key(far_w=2 * MZ.FAR_W))
        self.assertEqual(key(), key(rich_draw=[]))
        self.assertNotEqual(key(), key(domestic=2 * MZ.RULE["domestic"]))
        self.assertNotEqual(key(), key(domestic_fall=2 * MZ.FAR_FALL))


if __name__ == "__main__":
    unittest.main()
