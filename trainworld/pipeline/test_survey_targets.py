"""T-5976: survey_targets refuses a row that counts something else than its caller, every row cites a
card, compare prints each row with its unknown line, and longhaul_fit reads its abroad figures from it."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import survey_targets as ST  # noqa: E402

GAME_EDGES = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0, None]
FIELDS = ("unit", "who", "where", "purposes", "modes", "time_base", "distance", "thresholds", "per_person_base",
          "year", "known_gaps", "evidence")


def view(total, elsewhere=None):
    v = {"per_resident": {"total": total}, "totals_per_resident": {"total": sum(total)}}
    if elsewhere is not None:
        v["totals_per_resident"]["elsewhere"] = elsewhere
    return v


# shaped like `trip_bands --json --day average` on one pack
FIXTURE = {"day": "average", "bands": ["0-2", "2-5", "5-10", "10-20", "20-50", "50-100", "100-300", "300+"],
           "packs": [{"id": "tyo", "country": "JP", "pop": 1000,
                      "domestic": view([0.7, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.009]),
                      "international": view([0, 0, 0, 0, 0, 0, 0, 0.0009]),
                      "both": view([0.7, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.0099], elsewhere=0.0005)}]}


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
            if r["band"][0] >= 100 or r["modes"] != "all" or r["purposes"] != "all":
                self.assertEqual(r["bound"], "floor", r["id"])


class Compare(unittest.TestCase):
    def test_prints_each_row_and_its_unknown_line(self):
        lines = []
        ok = ST.compare(FIXTURE, "JP", "domestic", out=lines.append)
        self.assertEqual(len(lines), 12)
        self.assertRegex(lines[0], r"^jp-pt-0-2 .* game 0\.70000 .* survey 0\.68090")
        self.assertRegex(lines[1], r"unknown 0\.00050 elsewhere, 0\.1% of the game figure")
        self.assertRegex(lines[8], r"^jp-ir-100-300 .* game 0\.01000 .* floor FAIL")
        self.assertRegex(lines[10], r"^jp-ir-300-up .* game 0\.00900 .* floor pass")
        self.assertFalse(ok)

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
