"""T-5884: the browser check's sample (about a tenth, special rows first, the rest seeded) and the every-purpose test
as a figure check.

    venv\\Scripts\\python.exe -m unittest trainworld/checks/test_pack_gate_sample.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_gate as G  # noqa: E402


class Sample(unittest.TestCase):
    def sample(self, heads, reg, seed="b1", failed=()):
        with tempfile.TemporaryDirectory() as tmp:
            for i, h in heads.items():
                (Path(tmp) / f"{i}.json").write_text(json.dumps(h), encoding="utf-8")
            with mock.patch.object(G, "PACKS", tmp), mock.patch.object(G, "browser_before", lambda i: i in failed):
                return G.browser_sample(list(heads), reg, seed)

    def rows(self, n, country="RU"):
        heads = {f"r{k:02}": {"totals": {"pop": 1000 + k}, "country": country} for k in range(n)}
        return heads, {i: {"country": country} for i in heads} | {"old": {"country": country}}

    def test_ten_rows_take_one_or_two_the_most_people_first(self):
        heads, reg = self.rows(10)
        got = self.sample(heads, reg)
        self.assertEqual(list(got.items())[0], ("r09", "the most people"))
        self.assertEqual(len(got), 1)
        heads["r03"]["parts"] = {"people": [900, 103]}  # 10% off the first part
        got = self.sample(heads, reg)
        self.assertEqual(got, {"r09": "the most people", "r03": "land parts the network cannot cross"})  # at most 1 + 10%
        # a row whose check failed before is checked past the cap, which limits the rest (8 rows: 1)
        got = self.sample(heads, reg, failed={"r05", "r09"})
        self.assertEqual(got, {"r05": "its browser check failed before", "r09": "its browser check failed before",
                               "r08": "the most people"})

    def test_new_country_then_seeded_random_the_same_each_rerun(self):
        heads, reg = self.rows(30)
        heads["r00"]["country"] = reg["r00"]["country"] = "MN"
        got = self.sample(heads, reg)
        self.assertEqual(list(got.items())[:2], [("r29", "the most people"), ("r00", "a country new to the registry")])
        self.assertEqual(len(got), 3)
        self.assertEqual(got, self.sample(heads, reg))
        self.assertTrue(any(self.sample(heads, reg, seed=s) != got for s in ("b2", "b3", "b4")))
        self.assertEqual(len(self.sample(*self.rows(126))), 13)

    def test_one_row_is_checked(self):
        self.assertEqual(self.sample(*self.rows(1)), {"r00": "the most people"})


class Replaced(unittest.TestCase):
    def test_a_sampled_row_whose_figures_fail_gives_its_place_to_the_next(self):
        bad = {"city": "r0", "verdict": "park", "checks": []}
        with mock.patch.object(G, "browser_sample", return_value={"r0": "the most people"}), \
                mock.patch.object(G, "prepare", side_effect=lambda c, *_: bad if c == "r0" else ({}, {}, {})), \
                mock.patch.object(G, "browser_row", side_effect=lambda c, *_: ({"id": c}, {})), \
                mock.patch.object(G, "browser_run", side_effect=lambda rows, _: {r["id"]: {"pass": True} for r in rows}) as run, \
                mock.patch.object(G, "control_fault", return_value=None), \
                mock.patch.object(G, "verdict_of", side_effect=lambda c, _r, _f, _h, _ra, br, _o: br):
            got = dict(G.run_many(["r0", "r1", "r2"], {i: {} for i in ("r0", "r1", "r2")}, {}, None, {"out": "o"}))
        self.assertEqual([r["id"] for r in run.call_args.args[0]], ["r1"])
        self.assertEqual(got["r0"], bad)
        self.assertEqual(got["r1"]["sampled"], "in place of r0, whose figures failed")
        self.assertEqual(got["r2"], {})


class EveryPurpose(unittest.TestCase):
    RATES = {"errands": 0.5, "social": 0.3, "school": 0.2, "university": 0.01, "medical": 0.04, "purposes": 6}

    def test_a_purpose_with_sites_and_no_outings_fails(self):
        f = {"sites": {"shopping": 10.0, "school": 5.0, "medical": 0.0}, "university_enrollment": 1.0}
        ok = {c["name"]: c for c in G.rate_checks("x", f, {"x": self.RATES})}["every_purpose_trips"]
        self.assertEqual((ok["status"], ok["value"]), ("PASS", 3))
        bad = {c["name"]: c for c in G.rate_checks("x", f, {"x": dict(self.RATES, school=0.0)})}["every_purpose_trips"]
        self.assertEqual(bad["status"], "FAIL")
        self.assertIn("school", bad["detail"])
        # no medical sites: no medical outings is no fault
        self.assertEqual(G.every_purpose_trips(f, dict(self.RATES, medical=0.0))["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
