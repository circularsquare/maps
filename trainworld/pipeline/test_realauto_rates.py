"""A route's trains an hour (docs/architecture.md "Real networks"): run once per pattern, a line fills its track."""
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import calib_tyo
import numpy as np
import realconfig
import realcountry
import realextract
import realnet
from shapely.geometry import LineString, box

FULL = [1, 2, 3, 4, 5]
SHORT = [1, 2, 3]


def eight_o_clock(interval, rows=()):
    """{(direction, stops): trips from 8 to 9} of a route with a full and a short pattern, two relations each, all
    tagged `interval`."""
    els = [{"type": "node", "id": i, "lon": i / 100, "lat": 0.0, "tags": {"name": f"S{i}"}} for i in FULL]
    for rid, stops in enumerate((FULL, FULL[::-1], SHORT, SHORT[::-1]), 11):
        els.append({"type": "relation", "id": rid, "tags": {"type": "route", "route": "train", "ref": "X", "interval": interval},
                    "members": [{"type": "node", "ref": s, "role": "stop"} for s in stops]})
    els.append({"type": "relation", "id": 20, "tags": {"type": "route_master", "ref": "X"},
                "members": [{"type": "relation", "ref": r, "role": ""} for r in (11, 12, 13, 14)]})
    src = {"name": "osm", "pack": "x", "file": "x.json", "split_tph": True}
    with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps({"elements": els, "lines": list(rows)}))), \
            mock.patch.object(realnet, "origin", return_value=(0.0, 0.0)), mock.patch("builtins.print"):
        trips = realnet.load_osm(src, lambda lon, lat: True)[1]
    return dict(Counter((d, len(ks)) for _, d, ks, at in trips if 8 * 3600 <= at[0] < 9 * 3600))


def geometry(shapes, stations, lines):
    """The geometry step's lines for {route: its drawn route in degrees}, stations in metres and lines."""
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(realnet, "OUT", folder), \
            mock.patch.object(realnet, "origin", return_value=(0, 0)), mock.patch.object(sys, "argv", ["", "geom", "xx"]):
        cfg = realnet.auto_city("xx", "xx")
        src = cfg["sources"][0]
        Path(src["file"]).write_text(json.dumps({"shapes": {r: [s] for r, s in shapes.items()}}))
        Path(cfg["out"]).write_text(json.dumps({"stations": [dict(key=str(i), x=x, y=y) for i, (x, y) in enumerate(stations)],
                                                "lines": [dict(l, feed=src["name"]) for l in lines]}))
        with mock.patch.dict(realnet.CITIES, xx=cfg):
            realnet.cmd_geom()
        return json.loads(Path(folder, "xx_real_geom.json").read_text())["lines"]


def metres(points):
    return [[math.degrees(x / realnet.R_EARTH), math.degrees(y / realnet.R_EARTH)] for x, y in points]


def ring_trips(stops, relations, drawing, rows=()):
    """(source, stations, trips) of one route: `stops` in metres by id, its `relations`' stop ids and its one drawing."""
    els = [{"type": "node", "id": i, "lon": lon, "lat": lat, "tags": {"name": f"S{i}"}}
           for i, (lon, lat) in zip(stops, metres(stops.values()))]
    els += [{"type": "relation", "id": rid, "tags": {"type": "route", "route": "subway", "ref": "X"},
             "members": [{"type": "node", "ref": s, "role": "stop"} for s in seq]} for rid, seq in enumerate(relations, 11)]
    els.append({"type": "relation", "id": 20, "tags": {"type": "route_master", "ref": "X"},
                "members": [{"type": "relation", "ref": 11 + i, "role": ""} for i in range(len(relations))]})
    src = {"name": "osm", "pack": "x", "file": "x.json", "split_tph": True}
    data = {"elements": els, "lines": list(rows), "shapes": {"m20": [metres(drawing)]}}
    with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(data))), \
            mock.patch.object(realnet, "origin", return_value=(0.0, 0.0)), mock.patch("builtins.print"):
        st, trips, _ = realnet.load_osm(src, lambda lon, lat: True)
    return src, st, trips


def ring_lines(*route):
    src, st, trips = ring_trips(*route)
    return realnet.build_lines(src, trips, {k: realnet.to_xy(lon, lat, (0, 0)) for k, (_, lon, lat) in st.items()})


SQUARE = [(0, 0), (1000, 0), (2000, 0), (2000, 1000), (2000, 2000), (1000, 2000), (0, 2000), (0, 1000), (0, 0)]
ROUND = dict(enumerate(SQUARE[:-1]))


class Rings(unittest.TestCase):
    def test_a_ring_listed_from_two_stops_is_one_line_with_all_its_trains(self):
        both = ([0, 1, 2, 3, 4, 5, 6, 7], [3, 2, 1, 0, 7, 6, 5, 4])
        for rows, tph in (((), realnet.OSM_TPH["metro"][0]), ([[".", {"tph": [6, 3, 1]}]], 6)):
            line, = ring_lines(ROUND, both, SQUARE, rows)
            self.assertEqual([k.split(":n")[1] for k in line["stops"]], list("012345670"))
            self.assertEqual(line["tph"][0], tph)

    def test_what_is_not_a_ring_stays_open(self):
        whole = list(range(8))
        stick = {**ROUND, 8: (0, -600), 9: (0, -1200)}
        # stops a pattern has once its route is read: one more than listed when it closes
        cases = {"a pattern of part of the ring": (ROUND, [whole, [0, 2, 4, 6]], SQUARE, {9, 4}),
                 "a gap longer than any hop": (ROUND, [whole[:5]], SQUARE, {5}),
                 "a lollipop": (stick, [[9, 8] + whole], [(0, -1200)] + SQUARE + [(0, -1200)], {10}),
                 "out and back": (ROUND, [[0, 1, 2]], SQUARE[:3] + SQUARE[2::-1], {3}),
                 "ends 50 m apart": (ROUND, [whole], SQUARE[:-1] + [(0, 50)], {8}),
                 "a stop off the drawing": (stick, [whole[:-1] + [9]], SQUARE, {8}),
                 "two stops": (ROUND, [[0, 1]], SQUARE, {2})}
        for name, (stops, relations, drawing, lengths) in cases.items():
            with self.subTest(name):
                trips = ring_trips(stops, relations, drawing)[2]
                self.assertEqual({len(ks) for _, _, ks, _ in trips}, lengths)

    def test_a_lollipop_with_ends_a_hop_apart_stays_open_for_the_stops_it_passes(self):
        # up the stick, whose middle stop only the way out calls at, and once round
        stops = {**ROUND, 8: (0, -500), 9: (0, -1000)}
        xy = {k: realnet.np.array(p, float) for k, p in stops.items()}
        ks, out = [9, 8] + list(range(8)), [9, 8, 0]
        lap = realnet.filled(np.array([(0, -1000)] + SQUARE + [(0, -1000)], float))
        self.assertEqual(realnet.closes([lap], ks, [ks, out, [0, 4]], xy), "the way back passes other stops of the route")

    def test_a_census_loop_ends_where_it_starts(self):
        ring, = calib_tyo.paths([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
        self.assertEqual((len(set(ring)), ring[0] == ring[-1]), (4, True))


class Rates(unittest.TestCase):
    def test_routes_left_out_by_hand(self):
        stops = {i: ({"name": f"S{i}"}, i / 100, 0) for i in SHORT}
        rels = {r: ({"type": "route", "route": "train", "ref": str(r)},
                    [("n", i, "stop") for i in SHORT]) for r in (11, 12, 13, 14)}
        rels[20] = ({"type": "route_master"}, [("r", r, "") for r in (12, 13)])
        leave = {"11": "duplicate", "20": "shuttle"}
        with mock.patch.object(realextract, "entry", return_value={"leave_out": leave}), \
                mock.patch.object(realnet, "boundary", return_value=box(-1, -1, 1, 1)), \
                mock.patch.object(realextract, "airports_near", return_value=[]), \
                mock.patch("realtracks.lines", return_value=([], [])):
            result = realextract.cut("tai", rels, stops, {}, None)
            self.assertEqual([e["id"] for e in result["elements"] if e["type"] == "relation"], [14])
            self.assertEqual(result["realauto"]["dropped_routes"],
                             {"left out by hand": ["train 11", "train 12", "train 13"]})
            leave["99"] = "missing"
            with self.assertRaisesRegex(SystemExit, "99"):
                realextract.cut("tai", rels, stops, {}, None)

    def test_a_master_over_other_lines_is_split(self):
        for ref, shared, label, split in [("JB", {2}, "", True), ("JB", {8, 9}, "", False),
                                          ("JA", {2}, "", False), ("1234", {2}, "", False),
                                          ("JB", {2}, "X", False)]:
            with self.subTest(ref=ref, shared=shared, label=label):
                rels = {r: ({"type": "route", "route": "train", "ref": name}, [])
                        for r, name in enumerate(("JA", "JA", ref, "JA", ref), 1)}
                rels[10] = ({"type": "route_master", "ref": label}, [])
                master = dict.fromkeys((1, 2, 3), 10)
                keep = {1: {6, 7}, 2: {1, 2}, 3: {2, 3}, 4: {1, 4}, 5: shared}
                realextract.own_lines(rels, keep, master)
                if split:
                    self.assertEqual(master, {1: -1, 2: -1, 3: -3})
                    self.assertEqual([rels[master[r]][0]["ref"] for r in (1, 3)], ["JA", "JB"])
                else:
                    self.assertEqual(master, {1: 10, 2: 10, 3: 10})

    def test_long_coastal_shape_survives_geometry_extraction(self):
        line = {"kind": "commuter", "route": "r", "stops": [0, 1]}
        lines = geometry({"r": [[0, 0], [0.05, 0.1], [0.1, 0]], "s": [[0, 0], [0.05, 0.13], [0.1, 0]]}, [(0, 0), (11119, 0)],
                         [line, dict(line, kind="metro"), dict(line, hsr=True), dict(line, route="s")])
        self.assertEqual([len(g["hops"][0]) for g in lines], [1, 0, 0, 0])

    def test_a_stop_passed_twice_takes_the_pass_in_order(self):
        # the way out round the loop is shorter than the way back, 3 m beside it
        out_and_back = [[0, 0], [0.002, 0], [0.004, 0], [0.006, 0.001], [0.008, 0], [0.006, -0.002], [0.004, -0.00003],
                        [0.002, -0.00003], [0, -0.00003]]
        ring = [[0, 0], [0.002, 0], [0.004, 0], [0.004, 0.002], [0.004, 0.004], [0.002, 0.004], [0, 0.004], [0, 0.002], [0, 0]]
        hook = [[0, 0], [0.004, 0], [0.008, 0], [0.008, -0.00724], [0.004, -0.00724]]
        # stop 1 is nearest the way back; stop 3 is far off the route; stop 4 is 410 m from the hook's first pass, 395 from its last
        stations = [(0, 0), (445, -3), (890, 0), (445, 2000), (445, -410), (445, 222)]
        lines = geometry({"r": out_and_back, "o": ring, "back": ring[::-1], "h": hook}, stations, [
            {"kind": "tram", "route": "r", "stops": [0, 1, 2, 1, 0]},
            {"kind": "tram", "route": "o", "stops": [0, 1, 5, 0]},
            {"kind": "tram", "route": "back", "stops": [0, 1, 5, 0]},
            {"kind": "tram", "route": "r", "stops": [0, 1, 3, 1]},
            {"kind": "tram", "route": "h", "stops": [0, 4]}])
        ways = [[round(LineString([g["nodes"][k], *h, g["nodes"][k + 1]]).length, -1) for k, h in enumerate(g["hops"])] for g in lines]
        y = [[round(p[1]) for p in g["nodes"]] for g in lines]
        self.assertEqual((ways[0], y[0]), ([440, 500, 630, 440], [0, 0, 0, -3, -3]))
        # the last hop is over half the ring, and closes it whichever way the ring is drawn
        self.assertEqual(ways[1:3], [[440, 220, 1110]] * 2)
        self.assertEqual((ways[3][0], y[3][2:]), (440, [2000, -3]))
        self.assertEqual(y[4], [0, -805])

    def test_a_hop_starts_where_the_line_last_passes_its_stop(self):
        # trains turn round at the middle stop, and the drawing runs 500 m past it and back, as at Sodertalje hamn
        tail = [[0, 0], [0.01, 0], [0.0145, 0], [0.01, 0.00003], [0, 0.005]]
        stations = [(0, 0), (1112, 0), (0, 556)]
        for shape, stops in ((tail, [0, 1, 2]), (tail[::-1], [0, 1, 2]), (tail, [2, 1, 0])):
            g, = geometry({"r": shape}, stations, [{"kind": "tram", "route": "r", "stops": stops}])
            ways = [LineString([g["nodes"][k], *h, g["nodes"][k + 1]]).length for k, h in enumerate(g["hops"])]
            for way, want in zip(ways, (1112, 1243)[::1 if stops[0] == 0 else -1]):
                self.assertAlmostEqual(way, want, delta=10)

    def test_the_shortest_of_the_drawings_that_pass_the_stops(self):
        # 0.001 degrees is 111 m. Paris 7's drawing past a stop and back lies nearer the stops than the right one, 11 m
        # beside them; the third cuts the corner past the middle stop, and the fourth ends before the last
        folds = [[0, 0], [0.013, 0], [0.008, 0], [0.01, 0], [0.01, 0.01]]
        right = [[0, -0.0001], [0.0101, -0.0001], [0.0101, 0.01]]
        cuts, ends = [[0, 0], [0.01, 0.01]], [[0, 0], [0.01, 0]]
        stations = [(0, 0), (1111.9, 0), (1111.9, 1111.9)]
        for drawings in ([folds, right, cuts, ends], [ends, cuts, right, folds]):
            best, idx = realnet.nearest_drawing([np.array(d) * 111190 for d in drawings], [np.array(p) for p in stations])
            self.assertAlmostEqual(LineString(best).length, LineString(right).length * 111190, 3)
            self.assertNotIn(None, idx)
        # one 80 m off the middle stop is refused, though 760 m shorter; a stop 400 m or more off both has no say
        past, by = np.array([[0, 0], [2000, 0]]), np.array([[0, 0], [800, 0], [800, 380], [1000, 380], [1000, 0], [2000, 0]])
        for middle, length in ((80, 2760), (900, 2000)):
            best, _ = realnet.nearest_drawing([past, by], [np.array(p) for p in ((0, 0), (1000, middle), (2000, 0))])
            self.assertAlmostEqual(LineString(best).length, length, 3)
        # a ring drawn from half way along its last hop: that hop follows the drawing round the corner, either way round
        ring = [[0, 0.005], [0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01], [0, 0.005]]
        for stops, hops in (([0, 1, 2, 0], [1100, 1100, 2200]), ([0, 2, 1, 0], [2200, 1100, 1100])):
            g, = geometry({"r": ring}, stations, [{"kind": "tram", "route": "r", "stops": stops}])
            self.assertEqual([round(LineString([g["nodes"][k], *h, g["nodes"][k + 1]]).length, -2) for k, h in enumerate(g["hops"])], hops)

    def test_whole_country_trains(self):
        self.assertEqual(realcountry.whole_trains([0.1, 0.1, 0], [1, 1, 0], [0.5, 0.5, 0]), [1, 0, 0])
        self.assertEqual(realcountry.whole_trains([1.25, 0.7, 0.3], [3, 2, 1], [1.5, 1, 0.5]), [3, 1, 1])

    def test_high_speed_patterns_share_the_total(self):
        routes = [{"id": i, "tags": {"type": "route", "ref": str(i)}} for i in (1, 2)]
        rates = realcountry.country_rates(routes, {1: "a", 2: "b"}, {1: 3, 2: 1}, set(), {"high_speed": [5, 3, 0]})
        self.assertEqual(rates["a"]["tph"], [3.75, 2.25, 0])
        self.assertEqual(rates["b"]["tph"], [1.25, 0.75, 0])

    def test_country_orders_platforms_along_the_track(self):
        stops = {i: ({"name": f"S{i}"}, i / 100, 0) for i in FULL}
        members = [("n", i, "platform") for i in (1, 3, 2, 4, 5)] + [("w", 7, "")]
        rels = {1: ({"type": "route", "route": "train", "ref": "Z"}, members)}
        with mock.patch.object(realnet, "boundary", return_value=box(-1, -1, 1, 1)), \
                mock.patch.object(realextract, "airports_near", return_value=[]), mock.patch.object(realextract, "stated", return_value={}), \
                mock.patch("realcountry.register_lines", return_value=[]):
            result = realextract.cut("tw", rels, stops, {7: ({"railway": "rail"}, FULL)}, lambda i: stops[i][1:])
        route, = [e for e in result["elements"] if e["type"] == "relation"]
        self.assertEqual([m["ref"] for m in route["members"]], FULL)

    def test_adapter_only_admits_fast_and_long_distance_routes_for_countries(self):
        tags = [{}, {"service": "high_speed"}, {"service": "long_distance"}, {"highspeed": "yes"},
                {"service": "night"}, {"service": "tourism"}, {"railway": "preserved"}, {"usage": "tourism"}]
        elements = [{"type": "node", "id": i, "lon": i / 100, "lat": 0, "tags": {"name": str(i)}} for i in SHORT]
        elements.extend({"type": "relation", "id": i, "tags": {"type": "route", "route": "train", **t},
                         "members": [{"type": "node", "ref": s, "role": "stop"} for s in SHORT]}
                        for i, t in enumerate(tags))
        for extra, expected in [({}, {"r0"}), ({"realauto": {}}, {"r0"}),
                                ({"realauto": {}, "rates": {}}, {"r0", "r1", "r2", "r3"})]:
            src = {"name": "osm", "file": "x.json", "pack": "tai"}
            with self.subTest(extra=extra), mock.patch.object(realnet, "origin", return_value=(0, 0)), \
                    mock.patch("builtins.open", mock.mock_open(read_data=json.dumps({"elements": elements, **extra}))):
                _, trips, _ = realnet.load_osm(src, lambda lon, lat: True)
                self.assertEqual({trip[0] for trip in trips}, expected)

    def test_country_and_city_extract_refusals(self):
        stops = {i: ({"name": str(i)}, i / 4, 0) for i in SHORT}
        tags = [{"service": "night"}, {"service": "tourism"}, {}, {}, {"service": "high_speed"},
                {"service": "long_distance"}, {"highspeed": "yes"}, {}, {}]
        rels = {i: ({"type": "route", "route": "train", **t},
                    [("n", s, "stop") for s in SHORT] + [("w", i, "")]) for i, t in enumerate(tags)}
        ways = {2: ({"railway": "preserved"}, SHORT), 3: ({"usage": "tourism"}, SHORT),
                7: ({"highspeed": "yes"}, SHORT)}
        with mock.patch.object(realnet, "boundary", return_value=box(-1, -1, 1, 1)), \
                mock.patch.object(realextract, "airports_near", return_value=[]), mock.patch.object(realextract, "stated", return_value={}), \
                mock.patch("realcountry.register_lines", return_value=[]), mock.patch("realtracks.lines", return_value=([], [])):
            city = realextract.cut("tai", rels, stops, ways, lambda i: stops[i][1:])
            self.assertEqual(city["realauto"]["dropped"], {"service tag": 5, "heritage track": 2,
                                                          "high-speed track": 1, "stops far apart": 1})
            country = realextract.cut("tw", dict(list(rels.items())[:4]), stops, ways, lambda i: stops[i][1:])
            self.assertEqual(country["realauto"]["dropped"], {"service tag": 2, "heritage track": 2})

    def test_country_uses_start_only_for_coordinates(self):
        stops = {i: ({"name": f"S{i}"}, i / 4, 0) for i in FULL}
        rels = {i: ({"type": "route", "route": "train", "service": "high_speed", "ref": str(600 + i)},
                    [("n", j, "stop") for j in (FULL if i % 2 else FULL[::-1])]) for i in range(1, 5)}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(realnet, "OUT", folder), \
                mock.patch.object(realextract, "OUT", folder), mock.patch.object(realextract, "load_region", return_value=(rels, stops, {})), \
                mock.patch.object(realextract, "airports_near", return_value=[]), mock.patch.object(realextract, "stated", return_value={}), \
                mock.patch("realcountry.register_lines", return_value=[]), mock.patch("realcolour.line_colours", return_value=[]), \
                mock.patch.object(realnet, "origin", return_value=(0, 0)) as origin, \
                mock.patch.object(realnet, "boundary", return_value=box(-2, -2, 2, 2)) as boundary:
            with mock.patch.dict(realnet.CITIES, tw=realnet.auto_city("tw", "tw")):
                realextract.cmd_extract(["tw"])
                realnet.cmd_net("tw")
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["osm_tw.json", "tw_real.json"])
            self.assertEqual(boundary.call_args_list, [mock.call("tw"), mock.call("tw")])
            self.assertEqual(origin.call_args_list, [mock.call("tai"), mock.call("tai")])
            line, = json.loads(Path(folder, "tw_real.json").read_text())["lines"]
            self.assertEqual((line["name"], line["cars"], line["hsr"]), ("601", 12, True))
            self.assertEqual(line["tph"], [4 / 34, 4 / 34, 4 / 34 / 12])

    def test_country_floors_and_express(self):
        routes = [{"id": i, "tags": {"type": "route", "name": "A", "ref": "", "route": mode, "realtracks": source}}
                  for i, (mode, source) in enumerate([("subway", "register"), ("train", "register"), ("train", "")])]
        rates = realcountry.country_rates(routes, {i: str(i) for i in range(3)}, {}, set(), {})
        self.assertEqual([rates[str(i)]["tph"][0] for i in range(3)], [2, 1, 0.5])

    def test_opposite_platforms_keep_the_longer_pattern_and_all_trips(self):
        xy = {i: (i * 1000, 0) for i in FULL}
        xy.update({i + 10: (i * 1000, 200) for i in FULL})
        xy[6] = (5000, 1000)
        patterns = [([15, 14, 12, 11], 8), (FULL, 4), ([1, 2, 3, 6], 4), ([1, 3, 5], 4)]
        trips = [("X", "0", ks, [28800 + i * 60 for i in range(len(ks))]) for ks, count in patterns for _ in range(count)]
        src = realnet.auto_city("x", "xx")["sources"][0]
        src["train_m"] = {"_": 120}
        lines = realnet.build_lines(src, trips, xy)
        self.assertEqual([(l["stops"], l["trips_day"]) for l in lines], [(FULL, 12), ([1, 2, 3, 6], 4), ([1, 3, 5], 4)])
        del src["near_m"]
        self.assertEqual(len(realnet.build_lines(src, trips, xy)), 4)

    def test_joined_suburban_trains_keep_both_shapes_and_half_hour_interval(self):
        stops = {i: ({"name": f"S{i}"}, i / 100, 0) for i in FULL}
        rels = {i: ({"type": "route", "route": "train", "name": name, "colour": "#112233"},
                    [("n", j, "stop") for j in seq] + [("w", i, "")])
                for i, name, seq in [(11, "A - B", FULL), (12, "B - A", FULL[::-1])]}
        ways = {11: ({}, FULL), 12: ({}, FULL[::-1])}
        with mock.patch.object(realnet, "boundary", return_value=box(-1, -1, 1, 1)), \
                mock.patch.object(realextract, "region_of", return_value="xx"), mock.patch.object(realextract, "airports_near", return_value=[]), \
                mock.patch.object(realconfig, "listed", return_value=[]), mock.patch.object(realextract, "stated", return_value={}), \
                mock.patch("realtracks.lines", return_value=([], [])):
            with mock.patch("realcountry.register_locals") as locals_for_country:
                d = realextract.cut("x", rels, stops, ways, lambda i: stops[i][1:])
                locals_for_country.assert_not_called()
        self.assertNotIn("rates", d)
        master, = [e for e in d["elements"] if e["tags"].get("type") == "route_master"]
        self.assertEqual(master["tags"]["colour"], "#112233")
        key = f"m{master['id']}"
        self.assertEqual({k: len(v) for k, v in d["shapes"].items()}, {key: 2})
        src = {"name": "osm", "pack": "x", "file": "x.json", "split_tph": True}
        with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps(d))), \
                mock.patch.object(realnet, "origin", return_value=(0.0, 0.0)), mock.patch("builtins.print"):
            _, trips, names = realnet.load_osm(src, lambda lon, lat: True)
        self.assertEqual(names, {key: "A - B"})
        self.assertEqual(Counter(dr for _, dr, _, at in trips if 12 <= at[0] / 3600 < 13), {"0": 2, "1": 2})

    def test_stated_trains_run_on_the_longest_pattern_each_way(self):
        rows = [[realextract.relations_re([11, 12, 13, 14]), {"tph": [6, 3, 1]}]]
        self.assertEqual(eight_o_clock("10", rows), {("0", 5): 6, ("1", 5): 6})

    def test_a_ring_with_one_relation_runs_one_way(self):
        src = {"name": "osm", "pack": "x", "file": "x.json", "split_tph": True}
        # the ring's order is against its stops' keys, and the second passes its middle stop twice
        for seq, mapped, marked in (([1, 4, 3, 2, 1], 1, True), ([1, 5, 4, 5, 3, 1], 1, True),
                                    ([1, 4, 3, 2, 1], 2, False), ([4, 3, 2, 1], 1, False)):
            els = [{"type": "node", "id": i, "lon": i / 100, "lat": 0.0, "tags": {"name": f"S{i}"}} for i in FULL]
            for rid, stops in enumerate((seq, seq[::-1])[:mapped], 11):
                els.append({"type": "relation", "id": rid, "tags": {"type": "route", "route": "train", "ref": "R", "interval": "10"},
                            "members": [{"type": "node", "ref": s, "role": "stop"} for s in stops]})
            els.append({"type": "relation", "id": 20, "tags": {"type": "route_master", "ref": "R"},
                        "members": [{"type": "relation", "ref": 11 + i, "role": ""} for i in range(mapped)]})
            with self.subTest(seq=seq, mapped=mapped), mock.patch("builtins.open", mock.mock_open(read_data=json.dumps({"elements": els}))), \
                    mock.patch.object(realnet, "origin", return_value=(0.0, 0.0)), mock.patch("builtins.print") as said:
                run = {**src}
                stations, trips, _ = realnet.load_osm(run, lambda lon, lat: True)
                line, = realnet.build_lines(run, trips, {k: (v[1] * 1e5, 0.0) for k, v in stations.items()})
                self.assertEqual(line.get("one_way", False), marked)
                log = [c.args[0] for c in said.call_args_list if "runs one way" in c.args[0]]
                self.assertEqual(log, [f"  runs one way, its route has one relation: R: S{seq[0]} > S{seq[1]}"] if marked else [])
                if marked:
                    self.assertEqual([stations[k][0] for k in line["stops"]], [f"S{i}" for i in seq])
                    rate = round(6 * realnet.OSM_TPH["commuter"][0] / realnet.OSM_TPH["commuter"][1])
                    self.assertEqual(line["tph"][0], rate)

    def test_tags_run_on_every_pattern(self):
        peak = round(6 * realnet.OSM_TPH["commuter"][0] / realnet.OSM_TPH["commuter"][1])
        self.assertEqual(eight_o_clock("10"), {(d, n): peak for d in "01" for n in (3, 5)})

    def test_a_zero_interval_is_no_tag(self):
        self.assertEqual(eight_o_clock("0"), eight_o_clock(""))
        self.assertEqual(eight_o_clock("0")[("0", 5)], realnet.OSM_TPH["commuter"][0] // 2)

    def test_a_row_is_all_of_one_route(self):
        refs = {11: "X", 12: "X", 13: "", 14: "Y"}
        route = {11: "m1", 12: "m1", 13: "m2", 14: "m2"}.get
        self.assertEqual(realextract.stated_rows({"X": [6, 3, 1]}, refs, route, []), [[r"\| r(11|12)$", {"tph": [6, 3, 1]}]])
        for ref, heavy in (("Y", []), ("Z", []), ("X", [12])):
            with self.assertRaises(SystemExit):
                realextract.stated_rows({ref: [6, 3, 1]}, refs, route, heavy)


if __name__ == "__main__":
    unittest.main()
