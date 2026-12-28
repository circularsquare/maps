"""A route's trains an hour (docs/architecture.md "Real networks"): run once per pattern, a line fills its track."""
import json
import unittest
from collections import Counter
from unittest import mock

import realauto
import realnet
from shapely.geometry import box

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


class Rates(unittest.TestCase):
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
                mock.patch.object(realauto, "region_of", return_value="xx"), mock.patch.object(realauto, "airports_near", return_value=[]), \
                mock.patch.object(realauto, "listed", return_value=[]), mock.patch.object(realauto, "stated", return_value={}), \
                mock.patch("realtracks.lines", return_value=([], [])):
            d = realauto.cut("x", rels, stops, ways, lambda i: stops[i][1:])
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
        rows = [[realauto.relations_re([11, 12, 13, 14]), {"tph": [6, 3, 1]}]]
        self.assertEqual(eight_o_clock("10", rows), {("0", 5): 6, ("1", 5): 6})

    def test_tags_run_on_every_pattern(self):
        peak = round(6 * realnet.OSM_TPH["commuter"][0] / realnet.OSM_TPH["commuter"][1])
        self.assertEqual(eight_o_clock("10"), {(d, n): peak for d in "01" for n in (3, 5)})

    def test_a_zero_interval_is_no_tag(self):
        self.assertEqual(eight_o_clock("0"), eight_o_clock(""))
        self.assertEqual(eight_o_clock("0")[("0", 5)], realnet.OSM_TPH["commuter"][0] // 2)

    def test_a_row_is_all_of_one_route(self):
        refs = {11: "X", 12: "X", 13: "", 14: "Y"}
        route = {11: "m1", 12: "m1", 13: "m2", 14: "m2"}.get
        self.assertEqual(realauto.stated_rows({"X": [6, 3, 1]}, refs, route, []), [[r"\| r(11|12)$", {"tph": [6, 3, 1]}]])
        for ref, heavy in (("Y", []), ("Z", []), ("X", [12])):
            with self.assertRaises(SystemExit):
                realauto.stated_rows({ref: [6, 3, 1]}, refs, route, heavy)


if __name__ == "__main__":
    unittest.main()
