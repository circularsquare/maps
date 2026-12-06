"""Unit tests for border-commuter slice helpers in pipeline/borders.py and pipeline/seam_record.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import borders
import seam_record


class TestBorderSlicePipeline(unittest.TestCase):
    def setUp(self):
        borders.clear_cache()

    def test_empty_net_commuting_leaves_named_pairs_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            base = {"jer|ram": 0.2}
            net = {"max_feeder_share": 0.5, "rows": []}
            got = borders.named_pairs_with_slices(work, base, net_data=net)
            self.assertEqual(got, base)

    def test_slice_named_pairs_merges_newest_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            old_f = work / "lum-lu-old.joint_commutes.json"
            new_f = work / "lum-lu-new.joint_commutes.json"
            old_f.write_text(json.dumps({
                "packs": ["lum", "mol"],
                "solved": ["lum"],
                "solved_at": 100.0,
                "home_pack": [1],
                "work_pack": [0],
                "trips": [120000.0],
                "slice_named": {"mol|lum": 0.90},
            }), encoding="utf-8")
            new_f.write_text(json.dumps({
                "packs": ["lum", "mol"],
                "solved": ["lum"],
                "solved_at": 200.0,
                "home_pack": [1],
                "work_pack": [0],
                "trips": [120000.0],
                "slice_named": {"mol|lum": 0.97},
            }), encoding="utf-8")
            net = {"max_feeder_share": 0.5, "rows": [
                {"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 120000},
            ]}
            got = borders.named_pairs_with_slices(work, {"jer|ram": 0.2}, net_data=net)
            self.assertAlmostEqual(got["lum|mol"], 0.97)
            self.assertAlmostEqual(got["jer|ram"], 0.2)

            # A newer file solving feeder "mol" without hub "lum" loaded prunes the old lum|mol override.
            (work / "mol-fr-newer.joint_commutes.json").write_text(json.dumps({
                "packs": ["mol", "nan"],
                "solved": ["mol"],
                "solved_at": 300.0,
                "home_pack": [0],
                "work_pack": [1],
                "trips": [1000.0],
            }), encoding="utf-8")
            got2 = borders.named_pairs_with_slices(work, {"jer|ram": 0.2}, net_data=net)
            self.assertNotIn("lum|mol", got2)
            self.assertAlmostEqual(got2["jer|ram"], 0.2)

    def test_seam_record_net_commuting_staleness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "packs"
            packs.mkdir()
            bpath = root / "borders.json"
            bpath.write_text(json.dumps({"seamless": [], "domestic_taper_km": 0.0}), encoding="utf-8")
            npath = root / "net_commuting.json"
            npath.write_text(json.dumps({"max_feeder_share": 0.5, "rows": []}), encoding="utf-8")
            (packs / "lum.json").write_text(json.dumps({
                "country": "LU",
                "gravity": {"joint": {"packs": ["lum", "mol"], "seamless": {}, "taper_km": 0.0}},
            }), encoding="utf-8")
            (packs / "mol.json").write_text(json.dumps({
                "country": "FR",
                "gravity": {"joint": {"packs": ["lum", "mol"], "seamless": {}, "taper_km": 0.0}},
            }), encoding="utf-8")
            (packs / "par.json").write_text(json.dumps({
                "country": "FR",
                "gravity": {"joint": {"packs": ["par", "lyo"], "seamless": {}, "taper_km": 0.0}},
            }), encoding="utf-8")
            (packs / "nyc.json").write_text(json.dumps({
                "country": "US",
                "gravity": {"joint": {"packs": ["nyc"], "seamless": {}, "taper_km": 0.0}},
            }), encoding="utf-8")

            # Empty table -> zero stale packs.
            res0 = seam_record.check(packs, bpath, net_commuting=npath)
            self.assertEqual(res0["stale"], {})

            # Adding a row for lum flags both hub lum and FR feeder mol (which loaded lum),
            # while leaving FR pack par (did not load lum) and US pack nyc untouched.
            borders.clear_cache()
            npath.write_text(json.dumps({
                "max_feeder_share": 0.5,
                "rows": [{"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 120000}],
            }), encoding="utf-8")
            res1 = seam_record.check(packs, bpath, net_commuting=npath)
            self.assertIn("lum", res1["stale"])
            self.assertIn("mol", res1["stale"])
            self.assertNotIn("par", res1["stale"])
            self.assertNotIn("nyc", res1["stale"])

            # Recording the matching row in lum clears lum, leaving feeder mol still stale.
            (packs / "lum.json").write_text(json.dumps({
                "country": "LU",
                "gravity": {"joint": {
                    "packs": ["lum", "mol"],
                    "seamless": {},
                    "taper_km": 0.0,
                    "net_commuting": {"FR->lum": 120000.0},
                }},
            }), encoding="utf-8")
            res2 = seam_record.check(packs, bpath, net_commuting=npath)
            self.assertNotIn("lum", res2["stale"])
            self.assertIn("mol", res2["stale"])

            # Recording the matching row in feeder mol clears all staleness.
            (packs / "mol.json").write_text(json.dumps({
                "country": "FR",
                "gravity": {"joint": {
                    "packs": ["lum", "mol"],
                    "seamless": {},
                    "taper_km": 0.0,
                    "net_commuting": {"FR->lum": 120000.0},
                }},
            }), encoding="utf-8")
            res3 = seam_record.check(packs, bpath, net_commuting=npath)
            self.assertEqual(res3["stale"], {})


if __name__ == "__main__":
    unittest.main()
