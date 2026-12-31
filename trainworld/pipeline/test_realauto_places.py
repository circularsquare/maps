"""A stop's name is its place's, a line's colour and side the map's (docs/architecture.md "Real networks"): the next
city's data can break them unseen."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import realauto
import realcolour
import realconfig
import realcorridors
import realextract
import reallabels
import realshared
import realside
import realstops


def named(rows, routes=()):
    """{the stop's name: its name after `place_names`}, for stops (name, metres east) on routes of their names."""
    stops = {i: ({"name": n}, m / 111195.0, 0.0) for i, (n, m) in enumerate(rows)}
    ids = {i: {j for j, (n, _) in enumerate(rows) if n in r} for i, r in enumerate(routes)}
    out = reallabels.place_names(stops, ids, 1.0)
    return [out.get(i, s)[0]["name"] for i, s in stops.items()]


class Register(unittest.TestCase):
    def runs(self, calls, shapeless=None):
        import realcountry
        stations = {f"n{i}": {"x": i / 100, "y": 0, "e": str(i)} for i in range(10)}
        line = {"id": "a", "kind": "rail", "name_en": "A",
                "sections": [(f"n{i}", f"n{i+1}", 1) for i in range(9)]}
        routes = [{"id": j, "tags": {"route": "train"}, "members": [{"ref": i, "role": "stop"} for i in seq]}
                  for j, seq in enumerate(calls)]
        with mock.patch.object(realcountry, "register_lines", return_value=[(line, stations)]):
            nodes = {i: (i / 100, 0) for seq in calls for i in seq}
            found, _ = realcountry.register_locals("xx", routes, nodes, {}, {}, shapeless)
        return [[i for i, _, _ in row["stop_nodes"]] for row in found]

    def test_unordered_train_cannot_replace_a_register_local(self):
        self.assertEqual(self.runs([list(range(11))], shapeless={0}), [list(range(10))])

    def test_express_covers_nothing(self):
        self.assertEqual(self.runs([[0, 4, 9]]), [list(range(10))])

    def test_local_can_skip_a_station(self):
        self.assertEqual(self.runs([[i for i in range(10) if i != 4]]), [])

    def test_infill_stop_missing_from_register(self):
        self.assertEqual(self.runs([[0, 1, 1.5, 2, 3]]), [list(range(3, 10))])

    def test_unmatched_stop_cannot_bridge_disconnected_track(self):
        import realcountry
        adj = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}
        self.assertEqual(realcountry.local_hops(adj, ["a", "b", None, "c", "d"]),
                         {frozenset("ab"), frozenset("cd")})

    def test_unmatched_stop_does_not_hide_skipped_stations(self):
        self.assertEqual(self.runs([[0, 1, 1.5, 8, 9]]), [list(range(10))])

    def test_gap_shares_both_ends(self):
        self.assertEqual(self.runs([range(4), range(6, 10)]), [[3, 4, 5, 6]])

    def test_tourist_track(self):
        import realcountry
        line = {"id": "a", "service": False, "sections": [["n1", "n2", 1]], "display": ["n1", "n2"]}
        files = [{"stations": {}}, {"lines": ["a"], "ways": {"1": [0]}}, {"lines": [line]}]
        with mock.patch("builtins.open", mock.mock_open()), mock.patch("json.load", side_effect=files):
            self.assertEqual(list(realcountry.register_lines("xx", {1: ({"usage": "tourism"}, [])})), [])


class Places(unittest.TestCase):
    def test_country_register_orders_and_follows_sections(self):
        import realcountry
        adj = {"a": ["b"], "b": ["a", "c"], "c": ["b"]}
        self.assertEqual(realcountry.ordered_calls(adj, ["a", "c", "b"], [1, 3, 2]), [1, 2, 3])
        self.assertIsNone(realcountry.ordered_calls(adj, ["a", None, "c"], [1, 3, 2]))
        with mock.patch("os.path.isfile", return_value=True), mock.patch("builtins.open", mock.mock_open()), \
                mock.patch("json.load", return_value={"a|b": [1, 2], "c|b": [4, 3]}):
            self.assertEqual(realcountry.register_shape("xx", {"id": "x"}, ["a", "b", "c"]), [1, 2, 3, 4])

    def test_missing_stop_order_needs_other_service_at_every_stop(self):
        import realcountry
        el = [{"type": "relation", "id": i, "tags": {"route": "train", "type": "route"},
               "members": [{"ref": j, "role": "stop"} for j in seq]}
              for i, seq in enumerate([(1, 2), (2, 1), (2, 3)])]
        keys = {i: str(i) for i in range(3)}
        realcountry.drop_unordered(el, keys, {1, 2}, [], {i: (i, 0) for i in range(1, 4)}, mock.Mock())
        self.assertEqual([r["id"] for r in el], [0, 2])
        self.assertEqual(set(keys), {0, 2})

    def test_detour_only_on_the_return(self):
        model = {"nodes": [{"xy": [x, 0]} for x in (0, 250, 2000)], "edges": [{"a": 0, "b": 2}],
                 "lines": [None, {"stops": [0, 1, 2], "path": [0]}]}
        track = {"stations": [{"name": n} for n in "ABC"], "demand": {"line_n": [3], "stops": [0, 1, 2]},
                 "lines": [{"index": 1, "name": "72", "hop_m": [[527, 1750], [1750, 1100]]}]}
        with tempfile.TemporaryDirectory() as root, mock.patch.object(realauto, "OUT", root):
            Path(root, "x_real_corridors.json").write_text(json.dumps({"model": model}))
            self.assertEqual(realauto.detours("x", track), [
                {"line": "72", "direction": "back", "from": "B", "to": "A", "save_m": 1100, "model_m": 250}])

    def test_report_refuses_a_detour_over_two_km(self):
        stations = [{"name": n, "key": n} for n in "AB"]
        lines = [{"name": n, "route": n, "stops": [0, 1], "kind": "metro"} for n in "12"]
        model = {"nodes": [{"xy": [x, 0]} for x in (0, 1000)], "edges": [{"a": 0, "b": 1}],
                 "lines": [{"stops": [0, 1], "path": [0]}] * 2}
        track = {"stations": stations, "demand": {"line_n": [2, 2], "stops": [0, 1, 0, 1]},
                 "lines": [{"index": i, "name": l["name"], "hop_m": [[1000], [1000]]} for i, l in enumerate(lines)]}
        with tempfile.TemporaryDirectory() as root, mock.patch.object(realauto, "OUT", root):
            Path(root, "auto_x.log").touch()
            Path(root, "x_real.save").write_bytes(b"x")
            Path(root, "x_real.json").write_text(json.dumps({"stations": stations, "lines": lines}))
            Path(root, "x_real_corridors.json").write_text(json.dumps({"model": model, "pieces": []}))
            for extra, passes in [(2100, False), (1900, True)]:
                track["lines"][0]["hop_m"][1] = [1000 + extra]
                Path(root, "x_real_track.json").write_text(json.dumps(track))
                self.assertEqual(realauto.report("x", {})["pass"], passes)

    def test_route_codes_from_the_lines_own_ends(self):
        data = {"nodes": [{"name": n} for n in ("Cannon Street / Bank", "Dartford", "Detkovo", "Povarovo")],
                "lines": [{"name": "Southeastern Cannon Street - Dartford", "stops": [0, 1]},
                          {"name": "Southeastern Cannon Street - Dartford express", "stops": [0, 1]},
                          {"name": "Detkovo - Povarovo", "stops": [2, 3]}]}
        with mock.patch("readsave.read", return_value=data):
            self.assertEqual(realauto.save_service("x")[0], {"Southeastern", "Detkovo - Povarovo"})

    def test_route_labels(self):
        self.assertEqual(reallabels.pick_ref({"ref": "K;B", "name": "Karasuma Line"}), "")
        self.assertEqual(reallabels.pick_ref({"ref": "T;M"}), "T")
        tags = {"ref": "A ↔ B", "name": "Tram: A → B"}
        self.assertEqual(reallabels.pick_ref(tags), "")
        self.assertEqual(reallabels.line_name(tags, ""), "A - B")
        row = [{"tags": {"name": name}} for name in ("", "North", "South")]
        train = {"route": "train", "ref": "IC 1234", "name": "Intercity"}
        self.assertEqual(realextract.route_name(train, [train], row), "North - South")
        self.assertEqual(train["ref"], "")
        master = {"name": "", "ref": ""}
        self.assertEqual(realextract.route_name(master, [{"route": "train", "name:en": "Circle"}], row), "Circle")

    def test_unlisted_track_is_different_from_missing_track(self):
        def reason(ways):
            return realextract.route_drop([{"route": "subway"}], [[(0, 0), (1, 0)]], [ways], {}, None, None, [])
        self.assertIsNone(reason([]))
        self.assertEqual(reason([42]), "no track in extract")

    def test_colours(self):
        def route(i, colour, stops):
            return {"type": "relation", "id": i, "tags": {"type": "route", "route": "subway", "colour": colour},
                    "members": [{"type": "node", "ref": j, "role": "stop"} for j in range(stops)]}
        master = {"type": "relation", "id": 9, "tags": {"type": "route_master"},
                  "members": [{"type": "relation", "ref": i, "role": ""} for i in (1, 2)]}

        def colours(routes, region=None):
            cfg = {"sources": [{"name": "osm", "adapter": "osm", "file": __file__}], **({"region": region} if region else {})}
            with mock.patch("realcolour.json.load", return_value={"elements": [*routes, master]}):
                return realcolour.line_colours(cfg, [{"feed": "osm", "route": "m9", "name": "x", "operator": ""}])
        self.assertEqual(colours([route(1, "#aa3333", 3), route(2, "#33aa33", 5)], "xx"), ["#33aa33"])
        blue = [route(1, "#0000ff", 3), route(2, "", 5)]
        self.assertNotEqual(colours(blue, "xx"), [None])
        self.assertEqual(colours(blue, "jp"), [None])
        self.assertEqual(colours(blue), [None])

    def test_side_from_two_directions(self):
        def shape(lat, lons):
            return [[lon, lat] for lon in lons]

        def left(north_of_eastbound):
            east = shape(0.0, (0.0, 0.005, 0.01))
            # the other direction, its ways listed backwards
            west = shape(north_of_eastbound, (0.0, 0.005, 0.01))
            stops = [(1, (0.009, north_of_eastbound)), (2, (0.005, north_of_eastbound)), (3, (0.001, north_of_eastbound))]
            osm = {"elements": [{"type": "relation", "id": 1, "tags": {"type": "route_master"},
                                 "members": [{"type": "relation", "ref": 2}]},
                                {"type": "relation", "id": 2, "tags": {"type": "route", "route": "subway"}, "members": []}],
                   "shapes": {"m1": [east, realstops.oriented(west, stops, 1.0)]}}
            return realside.running_side(osm)[0]
        self.assertIs(left(0.0001), False)
        self.assertIs(left(-0.0001), True)
        # one shared track, one direction ending 11 m sooner: no side
        self.assertEqual(realside.line_side([shape(0.0, (0.0, 0.00045)), shape(0.0, (0.00035, 0.0))]), (0, 0))

    def test_each_kind_has_its_own_side(self):
        osm = {"elements": [], "shapes": {}}
        for i, (route, left) in enumerate([("subway", True), ("subway", True), ("tram", False),
                                           ("light_rail", False), ("tram", True), ("train", False)]):
            osm["elements"].append({"type": "relation", "id": i, "tags": {"route": route}})
            y = -0.0001 if left else 0.0001
            osm["shapes"][f"r{i}"] = [[[0, 0], [0.01, 0]], [[0.01, y], [0, y]]]
        with mock.patch.object(realside, "entry", return_value={}) as entry:
            sides = realside.side("x", osm)
            self.assertIs(sides["left"], True)
            self.assertEqual(sides["votes"], {"metro": [2, 0], "tram": [1, 1], "light_rail": [0, 1], "commuter": [0, 1]})
            self.assertEqual(sides["other"], ["tram", "light_rail"])
            entry.return_value = {"left": {"commuter": False}}
            self.assertEqual(realside.side("x", osm)["other"], ["tram", "light_rail", "commuter"])
            entry.return_value = {"left": {"train": False}}
            with self.assertRaisesRegex(SystemExit, "'train'"):
                realside.side("x", osm)
            for stated in (True, False):
                entry.return_value = {"left": stated}
                sides = realside.side("x", osm)
                self.assertIs(sides["left"], stated)
                self.assertEqual(sides["other"], [])

    # docs/architecture.md "Running side and track kinds"
    def test_a_line_with_clear_tracks_keeps_its_own_side(self):
        osm = {"elements": [], "shapes": {}}
        for i, (route, left, km) in enumerate([("subway", False, 3), ("subway", False, 3), ("subway", True, 3), ("tram", False, 3),
                                               ("tram", False, 3), ("tram", False, 3), ("light_rail", True, 3), ("light_rail", True, 1.5),
                                               ("monorail", True, 3)]):
            osm["elements"].append({"type": "relation", "id": i, "tags": {"route": route, "ref": f"L{i}"}})
            y, x = -0.0001 if left else 0.0001, km / 111.195
            osm["shapes"][f"r{i}"] = [[[0, 0], [x, 0]], [[x, y], [0, y]]]

        def odd(sides):
            return {o["route"]: o["follows"] for o in sides["odd"]}
        with mock.patch.object(realside, "entry", return_value={}) as entry:
            sides = realside.side("x", osm)
            self.assertIs(sides["left"], False)
            self.assertEqual(sides["other"], ["r6"])
            self.assertEqual(odd(sides), {"r2": False, "r6": True, "r8": False})
            self.assertEqual({k: sides["odd"][1][k] for k in ("name", "left", "samples")}, {"name": "L6", "left": True, "samples": [60, 60]})
            for stated in ({"light_rail": False}, False):
                entry.return_value = {"left": stated}
                sides = realside.side("x", osm)
                self.assertEqual(sides["other"], [])
                self.assertEqual(odd(sides), {"r2": False, "r6": False, "r8": False})
            entry.return_value = {"left": True}
            sides = realside.side("x", osm)
            self.assertEqual(sides["other"], [])
            self.assertEqual(odd(sides), {"r0": False, "r1": False, "r3": False, "r4": False, "r5": False})

    def test_worded_endings(self):
        for was, now in (("Central, Platform 9", "Central"), ("Epping Station, Platform 1", "Epping"),
                         ("Paris Gare du Nord – Voie 41", "Paris Gare du Nord"), ("Atocha - Vía 1", "Atocha"),
                         ("出町柳駅1番線", "出町柳"), ("谷上駅4･5番線", "谷上"),
                         ("長岡京駅4番のりば", "長岡京"), ("町屋駅前", "町屋駅前"), ("仙台駅", "仙台駅"),
                         ("駅1番線", "駅"), ("元田中駅八瀬比叡山口・貴船口・鞍馬方面のりば", "元田中")):
            self.assertEqual(reallabels.unplatformed(was), now)

    def test_every_name_is_cut(self):
        stops = {1: ({"name": "中野", "name:en": "Nakano Platform 1"}, 0.0, 0.0)}
        self.assertEqual(reallabels.place_names(stops, {}, 1.0)[1][0], {"name": "中野", "name:en": "Nakano"})
        self.assertEqual(stops[1][0]["name:en"], "Nakano Platform 1")

    def test_a_route_that_numbers_its_platforms(self):
        rows = [("Craigieburn 1", 0), ("Craigieburn 2", 150), ("Roxburgh Park 1", 3000), ("Roxburgh Park 2", 3020),
                ("Upfield 1", 9000), ("Craigieburn 3", 100), ("Upfield 2", 15000)]
        route = {"Craigieburn 1", "Craigieburn 2", "Roxburgh Park 1", "Roxburgh Park 2", "Upfield 1"}
        self.assertEqual(named(rows, [route]), ["Craigieburn", "Craigieburn", "Roxburgh Park", "Roxburgh Park",
                                                "Upfield", "Craigieburn", "Upfield 2"])

    def test_a_worded_ending_is_no_evidence_for_bare_numbers(self):
        rows = [("Atocha - Vía 1", 0), ("Atocha - Vía 2", 20), ("Móstoles-El Soto - Vía 1", 3000),
                ("Móstoles-El Soto - Vía 2", 3020), ("Getafe Sector 3", 9000)]
        self.assertEqual(named(rows, [{n for n, _ in rows}])[-1], "Getafe Sector 3")

    def test_numbers_that_are_names_stay(self):
        for names in (["Terminal 1", "Terminal 2", "Terminal 3"], ["Noida Sector 51", "Noida Sector 52"],
                      ["Getafe Sector 3", "Esplanade (Line 1)"]):
            rows = [(n, 1000 * i if "Noida" in n else 200 * i) for i, n in enumerate(names)]
            self.assertEqual(named(rows, [set(names)]), names)


def at(east, north=0.0):
    """(lon, lat) that many metres from the origin, on the equator."""
    return east / 111195.0, north / 111195.0


def track(*ways):
    """(ways' node lists, xy_of) for ways given as their points in metres; equal points are one node."""
    ids = {}
    wl = [[ids.setdefault(at(*p), len(ids) + 1) for p in w] for w in ways]
    return wl, {i: p for p, i in ids.items()}.get


def every(a, b, step=500):
    return [(x, 0) for x in range(a, b + (1 if b > a else -1), step if b > a else -step)]


def calls(places):
    """The listed stops [(id, (lon, lat))] and their names, for (name, east, north)."""
    stops = [(100 + i, at(e, n)) for i, (_, e, n) in enumerate(places)]
    names = {100 + i: {"name": name} for i, (name, _, _) in enumerate(places)}
    return stops, lambda r: names.get(r, {})


def ordered(places, *ways, full=True):
    """The names `route_line` gives, in its order."""
    stops, tags = calls(places)
    wl, xy = track(*ways)
    return [tags(r)["name"] for r, _ in realstops.route_line(stops, wl, full, xy, 1.0, tags)[1]]


def row(names, east, north=0):
    return [(n, e, north) for n, e in zip(names, east)]


class Order(unittest.TestCase):
    def test_ways_listed_out_of_order(self):
        places = row("ADBCE", (0, 6000, 2000, 4000, 8000))
        self.assertEqual(ordered(places, every(0, 2000), every(4000, 6000), every(2000, 4000), every(6000, 8000)), list("ABCDE"))

    def test_an_out_and_back_is_no_ring(self):
        way = every(0, 4000)
        self.assertEqual(ordered(row("ABC", (0, 2000, 4000)), way, way[::-1]), list("ABC"))

    def test_rings(self):
        ring = [(0, 0), (2000, 0), (2000, 2000), (0, 2000), (0, 0)]
        closing = [("A", 0, 0), ("B", 2000, 0), ("C", 2000, 2000), ("D", 0, 2000), ("A", 0, 0)]
        self.assertEqual(ordered(closing, ring), list("ABCDA"))
        last = [("A", 0, 0), ("B", 2000, 0), ("D", 0, 2000), ("E", 1000, 0), ("C", 2000, 2000)]
        self.assertEqual(ordered(last, ring), list("AEBCD"))
        # a square with a gap at its west and a break in its east side keeps its list, C listed last and all
        gapped = [(0, 300), (0, 2000), (2000, 2000), (2000, 1100)], [(2000, 900), (2000, 0), (0, 0)]
        places = [("A", 0, 300), ("B", 0, 1200), ("D", 1000, 2000), ("E", 2000, 2000), ("F", 2000, 1100),
                  ("G", 2000, 600), ("H", 1000, 0), ("I", 0, 0), ("C", 0, 2000)]
        self.assertEqual(ordered(places, *gapped), list("ABDEFGHIC"))

    def test_a_small_saving_keeps_the_list(self):
        places = row("ABCDE", (0, 2000, 4000, 8000, 7750))
        self.assertEqual(ordered(places, every(0, 4000), every(4500, 8000)), list("ABCDE"))

    def test_a_station_passed_twice_is_called_at_twice(self):
        lollipop = [(0, 0), (1000, 0), (2000, 0), (2000, 1000), (1000, 1000), (1000, 0), (1000, -1000)]
        places = [("A", 0, 0), ("B", 1000, 0), ("C", 2000, 1000), ("B", 1000, 0), ("D", 1000, -1000)]
        self.assertEqual(ordered(places, lollipop), list("ABCBD"))
        self.assertEqual(ordered(places, lollipop[::-1]), list("ABCBD"))

    def test_a_terminus_past_the_end_of_the_track_says_nothing_of_the_order(self):
        # out to C and back through B: listed A C B D is forward, though B's nearest place on the track is before C
        way = [(0, 0), (4000, 0), (4000, -4000), (4000, 0), (4000, -5000)]
        places = [("A", 0, 0), ("C", 4000, -4000), ("B", 4000, 0), ("D", 4000, -5000), ("E", 4000, -5800)]
        self.assertEqual(ordered(places, way), list("ACBDE"))

    def test_a_stop_off_the_track(self):
        places = row("ABCDEFGHI", range(0, 9000, 1000)) + [("Depot", 4500, 700)]
        self.assertEqual(ordered(places, every(0, 9000)), list("ABCDEFGHI"))
        half = row("ABC", (0, 1000, 2000)) + row("DEF", (6000, 7000, 8000))
        self.assertEqual(ordered(half, every(0, 2000)), list("ABCDEF"))


    def test_a_loose_end_beside_a_gap_is_no_end_of_the_track(self):
        places = [("A", 0, 0), ("B", 2000, 0), ("Off", 4000, 1200), ("C", 6000, 0), ("D", 8000, 0)]
        self.assertEqual(ordered(places, every(0, 4000), every(4500, 8000)), list("ABCD"))

    def test_a_stop_near_a_gapped_line_stays(self):
        # 20 stops on track and 2 off it, few enough for the 300 m step of a whole line
        east = [*range(0, 4001, 500), *range(4500, 9501, 500)]
        places = [(str(e), e, 0) for e in east]
        places[3:3] = [("Near", 1250, 400)]
        places[10:10] = [("Far", 4000, 1200)]
        got = ordered(places, every(0, 4000), every(4500, 9500))
        self.assertEqual(("Near" in got, "Far" in got, len(got)), (True, False, len(places) - 1))

    def test_the_line_over_a_gap_follows_the_track(self):
        stops, tags = calls([("A", 0, 0), ("B", 3000, 0)])
        wl, xy = track([(0, 0), (1000, 0), (1000, 1000)], [(1200, 1000), (3000, 1000), (3000, 0)])
        line = realstops.route_line(stops, wl, True, xy, 1.0, tags)[0]
        for corner in ((1000, 1000), (1200, 1000), (3000, 1000)):
            self.assertTrue(any(realconfig.metres(p, at(*corner)) < 1 for p in line), corner)

    def test_stops_past_the_track_do_not_send_the_line_back_to_it(self):
        stops, tags = calls([("A", 1550, 0), ("B", 2150, 0)])
        wl, xy = track([(0, 0), (500, 0)], [(600, 0), (1000, 0)])
        line = realstops.route_line(stops, wl, True, xy, 1.0, tags)[0]
        self.assertGreater(min(east for east, _ in line), at(1549)[0])


class Roles(unittest.TestCase):
    def test_every_station_listed_counts_once(self):
        stops = {1: ({"name": "A", "railway": "stop"}, *at(0)), 2: ({"name": "B", "railway": "station"}, *at(1000)),
                 3: ({"name": "C", "railway": "stop"}, *at(2000)), 4: ({"name": "D", "railway": "platform"}, *at(3000)),
                 5: ({"name": "E", "railway": "station", "disused": "yes"}, *at(4000)),
                 6: ({"name": "Bus Road", "public_transport": "platform"}, *at(5000)),
                 7: ({"name": "A", "railway": "platform"}, *at(10))}
        roles = {1: "stop", 2: "", 3: "stop", 4: "platform", 5: "station", 6: "platform", 7: "platform"}
        rels = {9: ({"type": "route", "route": "train"}, [("n", r, role) for r, role in roles.items()])}
        out = realstops.read_roles(rels, stops)[9][1]
        self.assertEqual([r for _, r, role in out if role == "stop"], [1, 2, 3, 4])

    def test_a_route_with_one_stop_by_role(self):
        def admitted(listed, name="Line 1", other=()):
            """Whether a route with its first stop under "stop" and the rest blank comes in, beside a route
            listing `other`: stops as (name, metres east)."""
            stops, rels = {}, {}
            for rid, rows, title in ((9, listed, name), (8, other, "Other")):
                members = []
                for i, (n, east) in enumerate(rows):
                    r = rid * 100 + i
                    stops[r] = ({"name": n, "railway": "stop"}, *at(east))
                    members.append(("n", r, "stop" if rid == 8 or not i else ""))
                rels[rid] = ({"type": "route", "route": "subway", "name": title}, members)
            return sum(role == "stop" for _, _, role in realstops.read_roles(rels, stops)[9][1]) > 1
        three = [("A", 0), ("B", 1000), ("C", 2000)]
        self.assertTrue(admitted(three))
        self.assertFalse(admitted(three, other=[("A", 5000), ("B", 6000), ("C", 7000)]))  # served by name
        self.assertFalse(admitted(three, other=[("X", 100), ("Y", 1100), ("Z", 2100)]))  # served within 200 m
        self.assertFalse(admitted(three[:2]))
        self.assertFalse(admitted(three, name="Express"))
        # a stop with no name is no station: neither one of the 3 nor one that nothing else serves
        self.assertFalse(admitted([("", 9000), *three[:2]]))
        self.assertFalse(admitted([("", 9000), *three], other=[("A", 5000), ("B", 6000), ("C", 7000)]))

    def test_a_depot_way_is_no_track(self):
        ms = [("w", 1, ""), ("w", 2, "route"), ("w", 3, "depot"), ("w", 4, "platform"), ("w", 5, "route")]
        self.assertEqual(realstops.track_ways(ms, {1, 2, 3, 4}), [1, 2])

    def test_unnamed_stops(self):
        stops = {1: ({"name": "A", "railway": "stop"}, *at(0)), 2: ({"railway": "stop"}, *at(3000)),
                 3: ({"name": "B", "railway": "station"}, *at(3100)), 4: ({"railway": "stop"}, *at(6000)),
                 5: ({"railway": "stop"}, *at(150))}
        rels = {9: ({"type": "route", "route": "subway"}, [("n", r, "stop") for r in (1, 2, 4, 5)])}
        nodes = {r: s[1:] for r, s in stops.items()}
        named, going, nameless = realstops.name_unnamed(rels, [9], stops, nodes)
        self.assertEqual({r: s[0]["name"] for r, s in named.items()}, {2: "B"})
        self.assertEqual((dict(going), nameless), ({9: {4, 5}}, {4}))

    def test_a_bus_stop_on_the_track_is_no_station(self):
        stops = {1: ({"name": "Bus", "public_transport": "stop_position"}, *at(0)),
                 2: ({"name": "Rail", "public_transport": "stop_position", "train": "yes"}, *at(500))}
        got = realstops.track_stops({"route": "train"}, None, {}, [[1, 2]], stops, [1, 2])
        self.assertEqual([r for r, _ in got], [2])


class Ends(unittest.TestCase):
    def ends(self, tags, spacing=1000):
        stops = {i: ({"name": n, "railway": "stop"}, *at(e)) for i, n, e in
                 ((1, "A", 0), (2, "B", spacing), (3, "Middle", spacing + 1500), (4, "End", spacing + 4000))}
        order = [(r, stops[r][1:]) for r in (1, 2)]
        wl, xy = track(every(0, spacing + 4000))
        line, got = realstops.add_ends({"route": "train", **tags}, [], [at(0), at(spacing + 4000)], wl, order, 0, stops,
                                      np.array(list(stops)), np.array([s[1:] for s in stops.values()]), 1.0, lambda ll: True, xy)
        return [stops[r][0]["name"] for r, _ in got]

    def test_the_line_runs_to_the_end_of_its_track(self):
        self.assertEqual(self.ends({"name": "Line 1"}), ["A", "B", "End"])

    def test_a_break_in_mid_line_adds_nothing(self):
        stops = {i: ({"name": n, "railway": "stop"}, *at(e)) for i, n, e in ((1, "A", 0), (2, "B", 8000), (3, "Gapside", 2100))}
        wl, xy = track(every(0, 2000), every(2500, 8000))
        line = [at(0), at(8000)]
        _, got = realstops.add_ends({"route": "train"}, [], line, wl, [(r, stops[r][1:]) for r in (1, 2)], 1, stops,
                                   np.array(list(stops)), np.array([s[1:] for s in stops.values()]), 1.0, lambda ll: True, xy)
        self.assertEqual([r for r, _ in got], [1, 2])

    def test_an_express_stops_short_unless_it_says_where(self):
        self.assertEqual(self.ends({"name": "Express"}), ["A", "B"])
        self.assertEqual(self.ends({"name": "Line 1"}, spacing=12000), ["A", "B"])
        self.assertEqual(self.ends({"name": "Express", "to": "End"}), ["A", "B", "End"])


class Turnbacks(unittest.TestCase):
    def test_only_the_refused_end_moves_once(self):
        line = {"kind": "tram", "cars": 2, "stops": [0, 1], "feed": "osm", "route": "r", "name": "11"}
        net = {"lines": [line], "stations": [{"name": c, "key": c} for c in "ab"]}
        doc = {"pieces": [{"id": 0, "pairs": 1, "ends": [0, 1]}],
               "lines": [{"path": [[0, 1, 0]], "stops": [0, 1], "tph": [6, 6, 6]}]}
        key = realconfig.line_key(net, line)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(realauto, "OUT", tmp), \
                mock.patch.object(realauto, "side", return_value={"left": False, "other": []}), mock.patch.object(realauto, "report"):
            root = Path(tmp)
            (root / "osm_x.json").write_text("{}")
            (root / "x_real.json").write_text(json.dumps(net))
            moves = []

            def step(cmd, stdout, **kwargs):
                if cmd[0] == "realsave":
                    farther = realcorridors.farther_stops("x", tmp, net)
                    model = realshared.track_model(doc, [[[0, 0], [73, 0]]], net, farther)
                    moves.append([model["nodes"][n]["xy"][0] for n in model["lines"][0]["stops"]])
                    (root / "x_real_corridors.json").write_text(json.dumps({"model": model}))
                    running = [{"index": 0}]
                    if not realauto.dropped("x") and len(moves) <= refusals:
                        running = []
                        n = model["lines"][0]["stops"][-1]
                        stdout.write(f"line 0 (11) turnbacks refused: NoRoomForCrossovers {{ line: 0, from: {n}, to: {n} }} b to b\n")
                    (root / "x_real_track.json").write_text(json.dumps({"lines": running}))
                return mock.Mock(returncode=0)

            for refusals in (2, 1, 0):
                with self.subTest(refusals=refusals), mock.patch.object(realauto.subprocess, "run", side_effect=step):
                    moves.clear()
                    realauto.build_one("x", "realsave")
                    self.assertEqual(len(moves), refusals + 1)
                    self.assertEqual(moves[0], [-18.5, 91.5])
                    if refusals:
                        self.assertEqual(moves[1], [-18.5, 121.5])
                    self.assertEqual(key in realauto.dropped("x"), refusals == 2)

    def test_other_refusals_do_not_retry(self):
        room = "NoRoomForCrossovers { line: 0, from: 1, to: 1 } A to A"
        for refusal in (None, "LinePath", room + ", LinePath", room.replace("to: 1", "to: 2")):
            self.assertEqual(realauto.retry_ends("x", {"r": {"refused": refusal}}, {}), {})


if __name__ == "__main__":
    unittest.main()
