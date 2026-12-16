"""T-5976: survey_targets refuses a row that counts something else than its caller, every row cites a
card, compare prints each row with its elsewhere lines (T-5998: by scope, over-counted and no country apart),
and longhaul_fit reads its abroad figures from it; T-5960's pair rows are floors that never anchor a fit unless they
count all modes."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import survey_targets as ST  # noqa: E402

GAME_EDGES = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0, None]
FIELDS = ("unit", "who", "where", "purposes", "modes", "time_base", "distance", "thresholds", "per_person_base",
          "year", "known_gaps", "evidence")


def view(total, elsewhere, **more):
    return {"per_resident": {"total": total}, "totals_per_resident": {"total": sum(total), "elsewhere": elsewhere, **more}}


# shaped like `trip_bands --json --day average --country-parts DIR` on one pack
FIXTURE = {"day": "average", "bands": ["0-2", "2-5", "5-10", "10-20", "20-50", "50-100", "100-300", "300+"],
           "packs": [{"id": "tyo", "country": "JP", "pop": 1000,
                      "domestic": view([0.7, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.009], 0.0004),
                      "international": view([0, 0, 0, 0, 0, 0, 0, 0.0009], 0.0003),
                      "both": view([0.7, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.0099], 0.0007,
                                   elsewhere_short=-0.0001, elsewhere_unknown=0.00005),
                      "elsewhere_by_country": {"JP": 0.0004, "KR": 0.0002, "US": 0.0001},
                      "elsewhere_short_by_country": {"CN": -0.00002, "KR": -0.00008}}]}


class Refusals(unittest.TestCase):
    def test_scope(self):
        with self.assertRaisesRegex(ST.Mismatch, r"scope: .*fr-emp-300-up .* is both"):
            ST.rows("FR", "domestic", edges=GAME_EDGES)

    def test_modes_on_a_non_floor(self):
        with self.assertRaisesRegex(ST.Mismatch, r"modes: jp-pt-0-2"):
            ST.rows("JP", "domestic", edges=GAME_EDGES, modes=["rail"])

    def test_a_floor_of_fewer_modes_than_the_caller(self):
        data = {"targets": [r for r in ST.load()["targets"] if r["source"] == "mlit_ir_fy2015"]}
        self.assertEqual(len(ST.rows("JP", "domestic", edges=GAME_EDGES, data=data)), 2)
        with self.assertRaisesRegex(ST.Mismatch, r"modes: jp-ir-100-300"):
            ST.rows("JP", "domestic", edges=GAME_EDGES, modes=["rail"], data=data)
        with self.assertRaisesRegex(ST.Mismatch, r"modes: fr-emp-300-up"):
            ST.rows("FR", "both", edges=GAME_EDGES, modes=["rail"])

    def test_dest(self):
        with self.assertRaisesRegex(ST.Mismatch, r"dest: us-ntto-canada-mexico"):
            ST.rows("US", "international", edges=GAME_EDGES)
        self.assertEqual(len(ST.rows("US", "international", edges=GAME_EDGES, by_dest=True)), 4)

    def test_day(self):
        with self.assertRaisesRegex(ST.Mismatch, r"day: .* weekday"):
            ST.rows("JP", "domestic", edges=GAME_EDGES, day="weekday")

    def test_off_edge_band(self):
        with self.assertRaisesRegex(ST.Mismatch, r"band: jp-pt-2-5"):
            ST.rows("JP", "domestic", edges=[0.0, 2.0, 10.0, 20.0, 100.0, 300.0, None])


class File(unittest.TestCase):
    def test_every_row_cites_a_full_card(self):
        data = ST.load()
        for card in data["sources"].values():
            self.assertEqual([f for f in FIELDS if f not in card], [])
        ids = [r["id"] for r in data["targets"]]
        self.assertEqual(len(ids), len(set(ids)))
        for r in data["targets"]:
            self.assertIn(r["source"], data["sources"], r["id"])
            self.assertIn(r["scope"], ST.SCOPES, r["id"])
            self.assertIn(r["bound"], ("floor", "within"), r["id"])
            self.assertTrue(set(r["band"]) <= set(GAME_EDGES), r["id"])
            if r["band"][0] >= 100 or r["modes"] != "all" or r["purposes"] != "all":
                self.assertEqual(r["bound"], "floor", r["id"])


class Purposes(unittest.TestCase):
    """T-6742: purpose rows and shares cite full cards and name purposes; rows() keeps them apart from the all-purpose
    rows unless a purpose is asked for."""

    US = [0.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0, None]

    def test_ids_are_unique_across_every_list(self):
        data = ST.load()
        ids = [r["id"] for r in data["targets"] + data["by_purpose"] + data["purpose_shares"] + ST.every_pair(data)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_purpose_row_is_a_cited_count_of_named_purposes(self):
        data = ST.load()
        for r in data["by_purpose"]:
            self.assertIn(r["source"], data["sources"], r["id"])
            self.assertIn(r["scope"], ST.SCOPES, r["id"])
            ST.purpose_key(r["purpose"])
            lo, hi = r["band"]
            self.assertTrue(hi is None or lo < hi, r["id"])
            self.assertGreater(r["value"], 0, r["id"])
            self.assertTrue(r["steps"], r["id"])
            self.assertIn(r["bound"], ("floor", "within"), r["id"])
            if lo >= 100 or r["modes"] != "all":
                self.assertEqual(r["bound"], "floor", r["id"])

    def test_every_share_row_is_a_cited_split_summing_to_one(self):
        data = ST.load()
        for r in data["purpose_shares"]:
            self.assertIn(r["source"], data["sources"], r["id"])
            self.assertIn(r["scope"], ST.SCOPES, r["id"])
            self.assertTrue(r["steps"], r["id"])
            for k, v in r["shares"].items():
                ST.purpose_key(k, extra=("other",))
                self.assertGreater(v, 0, (r["id"], k))
            self.assertAlmostEqual(sum(r["shares"].values()), 1, delta=0.005, msg=r["id"])

    def test_without_a_purpose_rows_reads_only_the_all_purpose_rows(self):
        data = ST.load()
        for cc, scope in sorted({(r["country"], r["scope"]) for r in data["targets"] if not r.get("region")}):
            for r in ST.rows(cc, scope, edges=GAME_EDGES, by_dest=True, data=data):
                self.assertNotIn("purpose", r, r["id"])

    def test_a_purpose_reads_its_own_rows(self):
        social = ST.rows("US", "domestic", edges=self.US, purpose="social")
        self.assertEqual([r["band"][0] for r in social], [25, 50, 100, 150, 200, 300, 500, 1000])
        self.assertEqual({r["purpose"] for r in social}, {"social"})
        self.assertEqual(len(ST.rows("GB", "domestic", edges=GAME_EDGES, purpose="social+tourism")), 2)
        with self.assertRaisesRegex(ST.Mismatch, "scope: no JP social rows"):
            ST.rows("JP", "domestic", edges=GAME_EDGES, purpose="social")

    def test_a_bad_purpose_key_is_refused_before_any_row_is_read(self):
        for bad in ("visits", "tourism+social", "social+social", ""):
            with self.assertRaises(ValueError, msg=bad):
                ST.purpose_key(bad)
        with self.assertRaisesRegex(ValueError, "purpose 'visits'"):
            ST.rows("US", "domestic", edges=self.US, purpose="visits", data={"targets": [], "by_purpose": []})

    def test_shares_are_read_by_scope(self):
        (jp,) = ST.shares("JP", "domestic")
        self.assertEqual(sorted(jp["shares"]), ["business", "social+outings", "tourism"])
        with self.assertRaisesRegex(ST.Mismatch, r"scope: no BR share rows in scope domestic \(br-pnad-shares is both\)"):
            ST.shares("BR", "domestic")
        with self.assertRaisesRegex(ST.Mismatch, "scope: no XX share rows"):
            ST.shares("XX", "both")
        with self.assertRaisesRegex(ValueError, "scope 'abroad'"):
            ST.shares("JP", "abroad")


class Pairs(unittest.TestCase):
    """T-5960: a pair row of fewer modes is a floor and never an anchor; every pair row cites full cards and names
    game places in the countries it says."""

    def test_a_partial_mode_row_is_refused_as_an_anchor_and_read_as_a_floor(self):
        rid = "es-cnmc-madrid-barcelona-collective"
        with self.assertRaisesRegex(ST.Mismatch, rf"anchor: {rid} .*\['rail', 'air', 'bus'\]"):
            ST.pairs("domestic", anchor=True, ids=[rid])
        (r,) = ST.pairs("domestic", ids=[rid])
        self.assertEqual(r["bound"], "floor")
        self.assertEqual([r["id"] for r in ST.pairs("domestic", anchor=True, ids=["es-cnmc-madrid-barcelona"])], ["es-cnmc-madrid-barcelona"])

    def test_refusals(self):
        with self.assertRaisesRegex(ST.Mismatch, "day: .* weekday"):
            ST.pairs("domestic", day="weekday")
        with self.assertRaisesRegex(ST.Mismatch, "scope: .*eu-london-paris .* is international"):
            ST.pairs("domestic", ids=["eu-london-paris"])
        with self.assertRaisesRegex(ST.Mismatch, "modes: es-cnmc-madrid-barcelona .* counts all, the caller"):
            ST.pairs("domestic", modes=["rail"], ids=["es-cnmc-madrid-barcelona"])
        with self.assertRaisesRegex(ValueError, "no pair rows"):
            ST.pairs("domestic", ids=["no-such-row"])

    def test_every_pair_row_cites_full_cards_and_names_its_places(self):
        import json
        data = ST.load()
        places = json.loads((Path(__file__).parents[1] / "app/src/game/market-rows.json").read_text(encoding="utf-8"))
        every = ST.every_pair(data)
        ids = [r["id"] for r in every] + [r["id"] for r in data["targets"]]
        self.assertEqual(len(ids), len(set(ids)))
        for r in every:
            for s in r["source"]:
                self.assertIn(s, data["sources"], r["id"])
                self.assertEqual([f for f in FIELDS if f not in data["sources"][s]], [], s)
            self.assertEqual(r["bound"], "floor", r["id"])
            self.assertEqual(r["scope"], "domestic" if r["countries"][0] == r["countries"][1] else "international", r["id"])
            for end, country in zip(r["places"], r["countries"]):
                for z in end:
                    self.assertEqual(places[z]["country"], country, (r["id"], z))
            self.assertGreater(r["value"], 0, r["id"])
            self.assertTrue(r["steps"], r["id"])

    def test_a_set_row_cites_its_sets_card_and_anchors(self):
        data = ST.load()
        for s in data["pair_sets"]:
            rows = [r for r in ST.every_pair(data) if r.get("set") == s["id"]]
            self.assertTrue(rows, s["id"])
            self.assertEqual({tuple(r["source"]) for r in rows}, {(s["source"],)})
        (r,) = ST.pairs("domestic", anchor=True, ids=["jp-mlit-osa-tyo"])
        self.assertEqual(r["modes"], "all")


class PairCounts(unittest.TestCase):
    """T-5960: the JP converter on MLIT's raw prefecture file gives the research note's Kanto 4 - Kinki 4."""

    def test_kanto_kinki(self):
        import pair_counts as PC
        raw = PC.SETS["jp"][2]
        if not raw.exists():
            self.skipTest(f"the raw MLIT file is not in {raw.parent}")
        t = PC.jp_pair(PC.jp_flows(raw), [11, 12, 13, 14], [26, 27, 28, 29])
        self.assertEqual(round(t[5] * 1000 / 365), 135400)

    def test_a_us_zone_joins_the_place_holding_over_half_its_people(self):
        import numpy as np
        import pair_counts as PC
        # zone Z1: 60 people in place a, 40 in b; zone Z2: 40 in a, 30 in b, 30 in no place; Z3 empty
        zone_of = np.array([0, 0, 1, 1, 1])
        place_of = np.array([0, 1, 0, 1, -1])
        pop = np.array([60.0, 40.0, 40.0, 30.0, 30.0])
        unit, people, left = PC.join_zones(zone_of, place_of, pop, ["Z1", "Z2", "Z3"], ["a", "b"])
        self.assertEqual(unit, {"Z1": "a"})
        self.assertEqual(people, {"Z1": (100.0, 60.0)})
        self.assertEqual(left, [["Z2", 100, 0.4]])

    def test_a_us_row_counts_only_trips_over_150_miles(self):
        import pair_counts as PC
        cols = {"annual_total_trips": "1000", "distance_150_300": "30", "distance_gt300": "20"}
        for m, (mid, far) in zip(PC.US_MODES, ((5, 15), (10, 0), (15, 5), ("", ""))):
            cols[f"{m}_150_300mi"], cols[f"{m}_gt300mi"] = str(mid), str(far)
        self.assertEqual(PC.us_flow(cols), [1000.0, 50.0, 20.0, 10.0, 20.0, 0.0])

    def test_every_mlit_zone_in_one_pack(self):
        import pair_counts as PC
        zones = PC.jp_zones()
        self.assertEqual(zones["tyo"], [8, 11, 12, 13, 14])
        self.assertEqual(sum(len(v) for v in zones.values()), 50)


class Tiling(unittest.TestCase):
    def test_distance_classes(self):
        for cc, scope, edges in [("JP", "domestic", [0, 2, 5, 10, None]),
                                 ("FR", "both", [0, 10, 100, None]),
                                 ("GB", "domestic", GAME_EDGES[:-2] + [None]),
                                 ("IT", "both", [0, 10, None]),
                                 ("US", "domestic", GAME_EDGES)]:
            tiles = ST.tiling(ST.rows(cc, scope, edges=GAME_EDGES))
            self.assertEqual([r["band"] for r in tiles], [list(pair) for pair in zip(edges, edges[1:])])

    def test_gap(self):
        with self.assertRaisesRegex(ST.Mismatch, "10 km"):
            ST.tiling(ST.rows("IT", "both", edges=GAME_EDGES)[:1])


class Compare(unittest.TestCase):
    def test_prints_each_row_and_its_elsewhere_lines(self):
        lines = []
        ok = ST.compare(FIXTURE, "JP", "domestic", out=lines.append)
        self.assertEqual(len(lines), 28)
        self.assertRegex(lines[0], r"^jp-pt-0-2 .* game 0\.70000 .* survey 0\.68090")
        self.assertRegex(lines[1], r"no band 0\.00040 elsewhere, 0\.1% of the game figure")
        self.assertRegex(lines[2], r"over-counted 0\.00010 elsewhere, 0\.0% of the game figure \(KR 0\.00008, CN 0\.00002\)$")
        self.assertRegex(lines[3], r"no country 0\.00005 elsewhere, 0\.0% of the game figure$")
        self.assertRegex(lines[16], r"^jp-pt-10-up .* game 0\.36900 .* survey 0\.45400")
        self.assertRegex(lines[20], r"^jp-ir-100-300 .* game 0\.01000 .* floor FAIL")
        self.assertRegex(lines[24], r"^jp-ir-300-up .* game 0\.00900 .* floor pass")
        self.assertFalse(ok)

    def test_an_abroad_row_counts_international_elsewhere(self):
        lines = []
        ST.compare(FIXTURE, "JP", "international", out=lines.append)
        self.assertEqual(len(lines), 3)
        self.assertRegex(lines[0], r"^jp-jnto-abroad .* game 0\.00120 ")
        self.assertRegex(lines[1], r"over-counted 0\.00010 elsewhere, 8\.3% of the game figure")
        self.assertRegex(lines[2], r"no country 0\.00005 elsewhere, 4\.2% of the game figure")

    def test_a_banded_both_row_leaves_short_and_unknown_out_of_no_band(self):
        fr = {**FIXTURE, "packs": [{**FIXTURE["packs"][0], "id": "par", "country": "FR"}]}
        data = {"targets": [r for r in ST.load()["targets"] if r["id"] == "fr-emp-300-up"]}
        lines = []
        ST.compare(fr, "FR", "both", data=data, out=lines.append)
        self.assertEqual(len(lines), 4)
        self.assertRegex(lines[0], r"^fr-emp-300-up .* game 0\.00990 ")
        self.assertRegex(lines[1], r"no band 0\.00070 elsewhere")

    def test_no_over_count_prints_a_plain_zero(self):
        pk = FIXTURE["packs"][0]
        both = {**pk["both"], "totals_per_resident": {**pk["both"]["totals_per_resident"], "elsewhere_short": 0.0}}
        lines = []
        ST.compare({**FIXTURE, "packs": [{**pk, "both": both, "elsewhere_short_by_country": {}}]}, "JP", "domestic", out=lines.append)
        self.assertRegex(lines[2], r"over-counted 0\.00000 elsewhere, 0\.0% of the game figure$")

    def test_refuses_another_countrys_packs(self):
        with self.assertRaisesRegex(ST.Mismatch, r"country: .*\['JP'\]"):
            ST.compare(FIXTURE, "FR", "both", out=lambda s: None)


class LonghaulFit(unittest.TestCase):
    """longhaul_fit's model is a weekday's, so it is refused until T-5960 moves it to the average day."""

    @classmethod
    def setUpClass(cls):
        import longhaul_fit
        cls.LF = longhaul_fit

    def test_abroad_lookup(self):
        us, other = self.LF.abroad(day="average")
        want_us = {c: v * 2 / 365 / 328e6 for c, v in {1: 54.5e6, 2: 18.4e6, 3: 8.2e6, 4: 18.6e6}.items()}
        want = {"jp": 0.16 * 2 / 365, "gb": 1.39 * 2 / 365, "in": 0.02 * 2 / 365}
        self.assertEqual(sorted(us), sorted(want_us))
        for c in want_us:
            self.assertAlmostEqual(us[c] / want_us[c], 1, places=4)
        for iso in want:
            self.assertAlmostEqual(other[iso] / want[iso], 1, places=4)

    def test_refused_until_t5960(self):
        with self.assertRaisesRegex(ST.Mismatch, "day: "):
            self.LF.abroad()
        with self.assertRaisesRegex(ST.Mismatch, "scope: no US rows in scope both"):
            self.LF.nhts(None, day="average")
        with self.assertRaisesRegex(ST.Mismatch, "scope: no US region northeast rows"):
            self.LF.nhts("northeast", day="average")


if __name__ == "__main__":
    unittest.main()
