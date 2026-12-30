"""Each country's rules (rules/<cc>.py) as build_model.country_rules reads them.

    python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_model as bm

FLAGS = ("SERVICE_IF_ALL_ROUTES_ARE", "METRO_DUP", "ROUTE_SHARE_BY_LENGTH")


def countries():
    return sorted(p.stem for p in (ROOT / "rules").glob("*.py")
                  if p.stem not in ("__init__", "shared"))


class TestCountryRules(unittest.TestCase):
    def test_every_file_loads_with_hooks_of_the_right_type(self):
        for cc in countries():
            with self.subTest(cc=cc):
                r = bm.country_rules(cc)
                self.assertIsNotNone(r)
                if hasattr(r, "looks_like_service"):
                    self.assertIsInstance(
                        r.looks_like_service({"name": "x"}, "x", ""), bool)
                for f in FLAGS:
                    if hasattr(r, f):
                        self.assertIsInstance(getattr(r, f), bool, f)
                if hasattr(r, "PLATFORM_SUFFIX"):
                    self.assertTrue(hasattr(r.PLATFORM_SUFFIX, "sub"))

    def test_no_file_means_defaults(self):
        self.assertIsNone(bm.country_rules("zz"))
        self.assertIsNone(bm.country_rules(None))
        self.assertFalse(bm.looks_like_service({"name": "EC 112"}, "train", "zz"))
        self.assertEqual(bm.plain_name({"name": "Box Hill 3"}, "zz"), "Box Hill 3")

    def test_named_trains(self):
        svc = lambda cc, name, **t: bm.looks_like_service({"name": name, **t}, "train", cc)
        self.assertTrue(svc("jp", "のぞみ"))
        self.assertFalse(svc("jp", "東海道本線"))
        self.assertFalse(svc("jp", "上野東京ライン"))
        self.assertTrue(svc("at", "EC 112"))           # rules.shared.EU_TRAIN
        self.assertFalse(svc("at", "ICE 43"))          # a DB interval line
        self.assertFalse(svc("de", "ICE 10"))
        self.assertTrue(svc("de", "ICE 1001"))
        self.assertTrue(svc("se", "Juna PYO 276"))     # rules.shared.FI_TRAIN
        self.assertTrue(svc("ca", "Maple Leaf"))       # rules.shared.US_TRAIN
        self.assertFalse(svc("ca", "Corridor", network="VIA Rail"))
        self.assertTrue(svc("us", "Coast Starlight"))
        self.assertFalse(svc("us", "Northeast Regional"))
        self.assertTrue(svc("cn", "G1"))
        self.assertTrue(svc("cn", "N85：西安 -> 喀什"))
        self.assertTrue(svc("cn", "V4161：延安 -> 西安"))
        self.assertTrue(svc("cn", "V7549/V7550：西安 -> 长武"))
        self.assertFalse(svc("cn", "西户线"))
        # never for anything but route=train
        self.assertFalse(bm.looks_like_service({"name": "EC 112"}, "subway", "at"))

    def test_track_roles(self):
        for ok in ("", "forward", "backward", "forward:left", "route"):
            self.assertTrue(bm.is_track_role(ok), ok)
        for bad in ("platform", "platform_entry_only", "stop", "inactive"):
            self.assertFalse(bm.is_track_role(bad), bad)

    def test_stop_members(self):
        # Normal PTv2 route (equal stops & platforms): keeps stop nodes only.
        ptv2 = [("n", 1, "stop"), ("n", 2, "stop"), ("n", 11, "platform"), ("n", 12, "platform")]
        self.assertEqual(bm.stop_members(ptv2), [1, 2])
        # Half-PTv2 route (Songjiang Tram: few stops, many platforms): includes platform nodes.
        mixed = [("n", 1, "stop"), ("n", 2, "stop"), ("n", 11, "platform"),
                 ("n", 12, "platform"), ("n", 13, "platform"), ("n", 14, "platform")]
        self.assertEqual(bm.stop_members(mixed), [1, 2, 11, 12, 13, 14])
        # Terminal role (Istanbul F2 Tünel).
        term = [("n", 31, "terminal"), ("n", 32, "terminal")]
        self.assertEqual(bm.stop_members(term), [31, 32])

    def test_service_if_all_routes_are(self):
        routes = {1: ({"name": "Juna PYO 273"}, []), 2: ({"name": "Juna PYO 276"}, [])}
        self.assertTrue(bm.is_service({"name": "Juna 7"}, "train", [1, 2], routes, "fi"))
        routes = {1: ({"name": "のぞみ"}, []), 2: ({"name": "ひかり"}, [])}
        self.assertFalse(bm.is_service({"name": "東海道新幹線"}, "train", [1, 2], routes, "jp"))

    def test_platform_names(self):
        self.assertEqual(bm.plain_name({"name": "Box Hill 3"}, "au"), "Box Hill")
        self.assertEqual(bm.plain_name({"name": "Central, Platform 23"}, "au"), "Central")
        self.assertEqual(bm.plain_name({"name": "Stop 35: X", "railway": "tram_stop"}, "au"),
                         "Stop 35: X")

    def test_strip_direction(self):
        self.assertEqual(bm.strip_direction("八达岭地面缆车（上行）"), "八达岭地面缆车")
        self.assertEqual(bm.strip_direction("八达岭地面缆车（下行）"), "八达岭地面缆车")
        self.assertEqual(bm.strip_direction("光谷空轨旅游线 九峰山->龙泉山"), "光谷空轨旅游线")
        self.assertEqual(bm.strip_direction("新城快线 大冶北->武汉东"), "新城快线")
        self.assertEqual(bm.strip_direction("A->B"), "A->B")

    def test_carry_junction_and_line_station_aliases(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            prev_st = {
                "cj1": {"n": "near A", "e": "near A", "x": 100.0, "y": 30.0, "l": ["L1"], "j": 1},
                "s1": {"n": "Sabarmati", "e": "", "x": 72.58, "y": 23.08, "l": ["L2", "L3"]},
                "s2": {"n": "Vadapalani", "e": "", "x": 80.212, "y": 13.050, "l": ["L4", "L5"]},
                "s_other": {"n": "Other", "e": "", "x": 100.01, "y": 30.0, "l": ["L1"]},
            }
            prev_lines = [
                {"id": "L1", "name": "L1", "km": 10.0, "sections": [["cj1", "s_other", 10.0]]},
                {"id": "L2", "name": "L2", "km": 10.0, "sections": [["s1", "s_other", 10.0]]},
                {"id": "L4", "name": "L4", "km": 10.0, "sections": [["s2", "s_other", 10.0]]},
            ]
            (d / "stations.json").write_text(json.dumps({"stations": prev_st}), encoding="utf-8")
            (d / "lines.json").write_text(json.dumps({"lines": prev_lines}), encoding="utf-8")
            (d / "aliases.json").write_text(json.dumps({"stations": {}, "lines": {}}), encoding="utf-8")

            # New build: junction cj1 moved 40m -> cj2; s1 stayed on L3 while L2 switched 600m to s1b
            # (Sabarmati Junction); s2 stayed on L5 while L4 switched 150m to s2b (Vadapalani Yellow).
            new_st = {
                "cj2": {"n": "near A", "e": "near A", "x": 100.0004, "y": 30.0, "l": ["L1"], "j": 1},
                "s1": {"n": "Sabarmati", "e": "", "x": 72.58, "y": 23.08, "l": ["L3"]},
                "s1b": {"n": "Sabarmati Junction", "e": "", "x": 72.585, "y": 23.082, "l": ["L2"]},
                "s2": {"n": "Vadapalani", "e": "", "x": 80.212, "y": 13.050, "l": ["L5"]},
                "s2b": {"n": "Vadapalani (Yellow Line)", "e": "", "x": 80.213, "y": 13.0505, "l": ["L4"]},
                "s_other": {"n": "Other", "e": "", "x": 100.01, "y": 30.0, "l": ["L1", "L2", "L4"]},
            }
            new_lines = [
                {"id": "L1", "name": "L1", "km": 10.0, "sections": [["cj2", "s_other", 10.0]]},
                {"id": "L2", "name": "L2", "km": 10.0, "sections": [["s1b", "s_other", 10.0]]},
                {"id": "L4", "name": "L4", "km": 10.0, "sections": [["s2b", "s_other", 10.0]]},
            ]
            sal = bm.carry_aliases(d, new_st, {}, lambda *_: None)
            self.assertEqual(sal.get("cj1"), "cj2")
            ls = bm.carry_line_station_aliases(d, new_lines, new_st, sal, {}, lambda *_: None)
            self.assertEqual(ls.get("L2", {}).get("s1"), "s1b")
            self.assertEqual(ls.get("L4", {}).get("s2"), "s2b")
            self.assertNotIn("L1", ls)


if __name__ == "__main__":
    unittest.main()
