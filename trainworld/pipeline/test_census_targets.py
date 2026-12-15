"""Checks against the original between-pack totals, including BA's full German matrix."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import census_targets as census  # noqa: E402


class CensusTargets(unittest.TestCase):
    def test_downloads(self):
        for cc, raw in {"JP": 835185, "FR": 2113180.74311, "DE": 6151914,
                        "IT": 1138512.25, "NL": 1928300, "GB": 3115672, "US": 10850074}.items():
            with self.subTest(cc=cc):
                target = census.load(cc)
                self.assertIs(target["counts_home_workers"], cc not in {"IT", "GB", "US"})
                self.assertAlmostEqual(sum(target["pairs"].values()), raw, places=4)
                packs = set(target["packs"])
                for key in target["pairs"]:
                    home, work = key.split(">")
                    self.assertNotEqual(home, work)
                    self.assertTrue({home, work} <= packs)

    def test_only_destinations_inside_the_area_discount_home_workers(self):
        target = dict(packs=["a", "b", "c"], counts_home_workers=True,
                      pairs={"a>b": 100, "b>a": 40, "c>a": 10, "b>c": 90})
        with patch.object(census, "load", return_value=target):
            with patch.object(census, "away_share", side_effect={"a": .5, "b": .8}.__getitem__):
                self.assertEqual(census.between("FR", ["a", "b"]), 100)
            target["counts_home_workers"] = False
            self.assertEqual(census.between("GB", ["a", "b"]), 140)

    def test_japan_takes_only_telework_off(self):
        import build_city
        self.assertEqual(census.away_share("tyo"), 1 - build_city.CITIES["tyo"]["telework"])

    def test_solved_share_wins_even_when_zero(self):
        with patch.object(census, "read", return_value={"commute": {"region_share": 0}}):
            self.assertEqual(census.away_share("ams"), 1)

    def test_stale_country_even_if_the_requested_subset_is_unchanged(self):
        with patch.object(census, "registered", return_value=["lon"]):
            with self.assertRaisesRegex(ValueError, "write.py gb again"):
                census.between("GB", ["lon"])
