"""Station and line identity through shipping and resaving (architecture.md, Real networks)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_names as names
import freeze


class RealNamesTest(unittest.TestCase):
    def test_taiwan_register_directions_and_branch_ends(self):
        def label(name, lang):
            return names.line_names({"name": name, "stops": [0, 1]}, [{"name": "Hsinchu"}, {"name": "Liujia"}],
                                    {}, [{}, {}], "tw", [lang])[lang]

        self.assertEqual(label("Western Trunk Line (north)", "zh-TW"), "縱貫線（北段）")
        self.assertEqual(label("Western Trunk Line (south)", "zh-TW"), "縱貫線（南段）")
        self.assertEqual(label("Nei Wan Liu Jia Xian Hsinchu - Liujia", "en"), "Neiwan and Liujia Line Hsinchu - Liujia")

    def setUp(self):
        self.save = {"nodes": [{"name": "Shoji", "x": 0.001, "y": -0.002},
                               {"name": "Shoji", "x": 1112, "y": 0},
                               {"name": "大阪", "x": 2224, "y": 0}],
                     "lines": [{"name": "Main Line", "stops": [0, 2]},
                               {"name": "Main Line", "stops": [1, 2]}]}
        self.stops = {
            10: ({"name": "小路", "name:en": "Shōji"}, 0, 0),
            11: ({"name": "少路", "name:en": "Shoji"}, .01, 0),
            12: ({"name": "大阪", "name:ja": "大阪駅", "name:en": "Osaka"}, .02, 0),
            13: ({"name": "小路駅", "name:en": "Shoji (East)", "name:ko": "쇼지"}, .001, 0),
        }
        self.rels = {
            1: ({"type": "route", "name": "本線", "name:en": "Main Line"}, [("n", 10, "stop")]),
            2: ({"type": "route", "name": "幹線", "name:en": "Other Main Line"}, [("n", 11, "stop")]),
        }

    def build(self):
        return names.build(self.save, self.stops, self.rels, "jp")

    def test_nearest_per_language_and_keeps_existing_script(self):
        nodes = self.save["nodes"]
        stations, _ = names.match_stations(nodes, self.stops, "jp", ["en", "ja", "ko"])
        self.assertEqual(names.station_rows(nodes, stations), [
            ["Shoji", 1, -2, {"ja": "小路", "ko": "쇼지"}],
            ["Shoji", 1112000, 0, {"ja": "少路"}],
            ["大阪", 2224000, 0, {"en": "Osaka"}],
        ])

    def test_city_coverage_applies_to_stations_and_lines(self):
        nodes = [{"name": "駅", "x": i * 1112, "y": 0} for i in range(5)]
        save = {"nodes": [*nodes, {}], "lines": [{"name": "Line 1", "stops": [0, 1]}]}
        stops = {i: ({"name": "駅", "name:ko": "역"}, i * .01, 0) for i in range(4)}
        stops[0][0].update({"name:en": "Station", "name:ru": "Станция"})
        data = names.build(save, stops, {}, "ru")
        self.assertEqual(data["stations"][0][3], {"en": "Station", "ru": "Станция", "ko": "역"})
        self.assertIn("ko", data["lines"][0][2])
        del stops[3]
        data = names.build(save, stops, {}, "ru")
        self.assertEqual(data["stations"], [["駅", 0, 0, {"en": "Station", "ru": "Станция"}]])
        self.assertNotIn("ko", data["lines"][0][2])

    def test_station_spelling_needs_place_and_prefers_exact(self):
        for a, b in (("阿佐ヶ谷", "阿佐ケ谷"), ("三ヵ月", "三カ月"), ("押上", "押上〈スカイツリー前〉"),
                     ("仙台駅", "仙台"), ("町屋前", "町屋駅前"), ("元田中駅鞍馬方面のりば", "元田中")):
            self.assertEqual(names.key(a), names.key(b))
        nodes = [{"name": "押上", "x": x, "y": 0} for x in (0, 5000)]
        stops = {1: ({"name": "押上〈スカイツリー前〉", "name:en": "Oshiage Skytree"}, 0, 0),
                 2: ({"name": "押上", "name:en": "Oshiage"}, .001, 0)}
        self.assertEqual(names.match_stations(nodes, stops, "jp", ["en"])[0], {0: {"en": "Oshiage"}})

    def test_settings_precedence_and_country(self):
        override = {"jp": {"大阪": {"en": "Wrong"}, "小路": {"en": "Shoji"},
                           "Main Line": {"ja": "設定線"}, "Main Line Shoji": {"ja": "設定線 小路"}}}
        self.save["nodes"].append({"name": "小路", "x": 9000, "y": 0})
        self.save["lines"].append({"name": "Main Line Shoji", "stops": [0, 2]})
        with patch.object(names, "NAMES", override):
            data = self.build()
            self.assertEqual([x[-1]["en"] for x in data["stations"][-2:]], ["Osaka", "Shoji"])
            self.assertEqual(data["lines"][0][-1]["ja"], "設定線")
            self.assertEqual(data["lines"][-1][-1]["ja"], "設定線 小路")
            self.assertEqual(names.build(self.save, {}, {}, "kr")["stations"], [])

    def test_route_without_roles_and_local_operator_initials(self):
        self.rels[1] = ({"type": "route", "name": "JR篠栗線", "name:en": "Sasaguri Line"}, [("n", 10, "")])
        self.save["lines"][0]["name"] = "Sasaguri Line"
        self.assertEqual(self.build()["lines"][0][-1]["ja"], "JR篠栗線")

    def test_clipped_line_still_has_both_stops_on_map_service(self):
        self.save["nodes"][0]["name"] = "Kubinka II"
        self.stops[10] = ({"name": "Кубинка II", "name:en": "Kubinka II"}, 0, 0)
        self.stops[14] = ({"name": "Апрелевка", "name:en": "Aprelevka"}, 1, 0)
        self.rels[1][1].append(("n", 14, ""))
        self.save["lines"] = [{"name": "Aprelevka - Kubinka II", "stops": [0, 2]}]
        data = names.build(self.save, self.stops, self.rels, "ru")
        self.assertEqual(data["lines"][0][-1]["ru"], "Апрелевка - Кубинка II")

    def test_direction_only_brackets_keep_route_and_number(self):
        self.rels[1][0].update({"name": "上野東京ライン", "name:en": "Ueno-Tokyo Line (down)"})
        self.save["lines"][0]["name"] = "上野東京ライン（1）"
        self.assertEqual(self.build()["lines"][0][-1]["en"], "Ueno-Tokyo Line（1）")
        for direction in ("(Northbound)", "（下り）", "(상행)", "(上行)", "(на север)", "(شرقاً)"):
            self.assertEqual(names.DIRECTION.sub("", "Line (Local) " + direction), "Line (Local)")

    def test_missing_names_report_excludes_codes(self):
        self.save["lines"] = [{"name": n} for n in ("K;B", "1", "m12465878", "本線")]
        with patch("builtins.print") as printed:
            names.report_missing("city", self.save, {"stations": [], "lines": []}, "jp")
        self.assertEqual([call.args[0] for call in printed.call_args_list],
                         ["city missing en stations: 大阪", "city missing ja stations: Shoji",
                          "city missing en lines: 本線"])

    def test_same_label_different_routes(self):
        self.assertEqual(self.build()["lines"], [
            [0, "Main Line", {"ja": "本線"}],
            [1, "Main Line", {"ja": "幹線"}],
        ])

    def test_route_master_supplies_the_line_name(self):
        self.rels[3] = ({"type": "route_master", "name": "中央本線", "name:en": "Main Line"},
                        [("r", 1, "")])
        self.assertEqual(self.build()["lines"][0][2]["ja"], "中央本線")

    def test_russian_route_shortened_in_its_own_script(self):
        self.rels[1][0]["name"] = "МЦД-2: Нахабино → Подольск"
        self.rels[2][0]["name"] = "Маршрут: Москва → Тула"
        lines = names.build(self.save, self.stops, self.rels, "ru")["lines"]
        self.assertEqual([row[2]["ru"] for row in lines], ["МЦД-2", "Москва - Тула"])

    def test_only_one_side_of_route_name_is_a_stop(self):
        label = "Osaka - Kobe Line"
        self.save["nodes"][0]["name"] = "Osaka"
        self.save["lines"] = [{"name": label, "stops": [0, 2]}]
        self.stops[10] = ({"name": "大阪", "name:en": "Osaka"}, 0, 0)
        self.rels[1][0].update({"name": "阪神本線", "name:en": label})
        self.assertEqual(self.build()["lines"], [[0, label, {"ja": "阪神本線"}]])

    def test_two_short_services_cannot_pool_their_stops(self):
        self.rels[3] = ({"type": "route_master", "name": "中央本線", "name:en": "Main Line"},
                        [("r", 1, ""), ("r", 2, "")])
        routes = names.route_index(self.rels, {10: {0}, 11: {1}})
        self.assertEqual(names.route_names("Main Line", range(5), routes, "jp", ["ja"]), {})

    def test_local_script_fallback_belongs_to_its_country(self):
        self.assertEqual(names.translation({"name": "台北"}, "zh-TW", "tw"), "台北")
        self.assertEqual(names.translation({"name": "台北"}, "ja", "tw"), "")
        self.assertEqual(names.translation({"name": "台北 Taipei"}, "zh-TW", "tw"), "")

    def test_bilingual_local_name(self):
        for name, english, expected in [
            ("青衣 Tsing Yi", "Tsing Yi", "青衣"),
            ("TSING-YI / 青衣", "Tsing Yi", "青衣"),
            ("上環（西港城）總站 - Western Market Terminus", "Western Market Terminus", "上環（西港城）總站"),
            ("青衣 Tsing Yi East", "Tsing Yi", ""),
            ("青衣 Tsing Yi (East)", "Tsing Yi", ""),
            ("青衣 (East) Tsing Yi", "Tsing Yi", ""),
            ("青衣 (Москва) Tsing Yi", "Tsing Yi", ""),
            ("青衣 Tsing Yi (East)", "Tsing Yi (East)", "青衣"),
            ("Tsing Yi2 青衣", "Tsing Yi", ""),
            ("青衣 2Tsing Yi", "Tsing Yi", ""),
            ("青衣 Москва Tsing Yi", "Tsing Yi", ""),
            ("Tsing Yi", "Tsing Yi", ""),
        ]:
            with self.subTest(name=name):
                tags = {"name": name, "name:en": english}
                self.assertEqual(names.translation(tags, "zh-TW", "hk"), expected)
        tags = {"name": "الحي R1", "name:en": "R1"}
        self.assertEqual(names.translation(tags, "ar", "eg"), "")
        self.assertEqual(names.translation({**tags, "name:en": "R1 (East)"}, "ar", "eg"), "")
        self.assertEqual(names.translation({**tags, "name:ar": "الحي الأول"}, "ar", "eg"), "الحي الأول")

    def test_bilingual_route(self):
        tags = {"name": "本線2 Main Line 2", "name:en": "Main Line 2"}
        self.rels[1][0].update(tags)
        self.save["lines"][0]["name"] = "Main Line 2"
        self.assertEqual(self.build()["lines"][0][2]["ja"], "本線2")
        self.assertEqual(names.translation(tags, "ja", "jp"), "本線2")
        self.assertEqual(names.translation({**tags, "name:ja": "別名"}, "ja", "jp"), "別名")

    def test_freeze_includes_only_what_the_game_reads(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(freeze.shared_lock, "read_json", return_value={"cities": []}):
            real = Path(tmp, "data/packs/real")
            real.mkdir(parents=True)
            for file in ("city.names.json", "city.regions.json", "city.save", "city.json"):
                (real / file).touch()
            self.assertEqual(freeze.build_files(tmp)[0], ["real/city.names.json", "real/city.regions.json", "real/city.save"])

    def test_labels_ends_and_suffixes(self):
        self.stops[11][0]["name:ko"] = "쇼지"
        self.stops[12][0]["name:ko"] = "오사카"
        self.save["lines"] = [{"name": label, "stops": [0, 2]} for label in
                              ("Main Line Shoji - 大阪 express（1）", "JC Shoji", "Line 2 Shoji", "U2")]
        lines = self.build()["lines"]
        self.assertEqual([r[2]["ja"] for r in lines], ["本線 小路 - 大阪 急行（1）", "JC 小路", "路線2 小路"])
        self.assertEqual(lines[2][2]["ko"], "2호선 쇼지")

    def test_copy_checks_saved_coordinates_and_line_number(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(names.readsave, "read", return_value=self.save):
            src = Path(tmp, "src")
            src.mkdir()
            save = Path(tmp, "city.save")
            path = src / "city.names.json"
            target = save.with_suffix(".names.json")
            path.write_bytes(json.dumps(self.build()).encode())
            names.copy_checked("city", src, save)
            self.assertEqual(target.read_bytes(), path.read_bytes())
            self.save["nodes"][0]["x"] += .001
            with self.assertRaisesRegex(ValueError, "station"):
                names.copy_checked("city", src, save)
            self.save["nodes"][0]["x"] -= .001
            self.save["lines"].pop()
            with self.assertRaisesRegex(ValueError, "line"):
                names.copy_checked("city", src, save)
            path.unlink()
            names.copy_checked("city", src, save)
            self.assertFalse(target.exists())
