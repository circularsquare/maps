"""Closed corridors on real networks such as Chengdu Metro Line 7."""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from shapely.geometry import LineString

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realcorridors import Union, join_stops, line_items, map_chains, print_moved_ends, station_places  # noqa: E402
from reallevels import assign, edge_line  # noqa: E402
from realshared import track_model  # noqa: E402
from test_real_tram import _fake_graph  # noqa: E402


def ring(radius):
    angles = np.linspace(0, -2 * np.pi, 49)
    points = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    points[-1] = points[0]
    return _fake_graph([(points, 0, 0, 1, 4)])


def metro_runs(graph, hops):
    cmap, _ = map_chains(graph, {"lines": [{"kind": "metro"}]}, [hops])
    return line_items(hops, cmap, graph)


class TurnbackRoomTests(unittest.TestCase):
    """docs/architecture.md "Real networks"."""

    def test_ramp_clear_of_turnback_where_it_fits(self):
        for length in (2000, 680):
            with self.subTest(length=length):
                graph = _fake_graph([
                    ([[0, 0], [60, 0]], 0, 1, 1, 0),
                    ([[60, 0], [length + 500, 0]], 1, 2, 1, (-2 & 15) << 4),
                ])
                model = {"nodes": [{"xy": [x, 0], "station": {"platform": 120}} for x in (0, length, length + 500)],
                         "edges": [{"a": 0, "b": 1}, {"a": 1, "b": 2}]}
                stats = assign(model, graph)
                self.assertEqual([n["level"] for n in model["nodes"]], [0, -2, -2])
                edge = model["edges"][0]
                self.assertEqual([r[2] for r in edge["levels"]], [0, -2])
                clearance = edge["levels"][0][1] - 200 - 120
                if length == 2000:
                    self.assertGreaterEqual(clearance, 90)
                    self.assertEqual(edge["flat"], [200, 70])
                    self.assertEqual(stats["line ends with turnback room"], 2)
                else:
                    self.assertEqual(clearance, 30)
                    self.assertEqual(edge["flat"], [130, 70])
                    self.assertEqual(stats["line ends falling back"], 1)

    def crossed_tunnel(self, start, end, crossing):
        graph = _fake_graph([
            ([[0, 0], [start, 0]], 0, 1, 1, 0),
            ([[start, 0], [end, 0]], 1, 2, 1, 4),
            ([[end, 0], [1000, 0]], 2, 3, 1, 0),
            ([[crossing, -500], [crossing, 500]], 4, 5, 1, 0),
        ])
        model = {"nodes": [{"xy": [0, 0], "station": {"platform": 120}}, {"xy": [1000, 0]},
                           {"xy": [crossing, -500]}, {"xy": [crossing, 500]}],
                 "edges": [{"a": 0, "b": 1}, {"a": 2, "b": 3}]}
        stats = assign(model, graph)
        return model["edges"][0], stats

    def test_turnback_keeps_crossed_tunnel(self):
        edge, stats = self.crossed_tunnel(60, 480, 360)
        self.assertEqual([r[2] for r in edge["levels"]], [0, -1, 0])
        self.assertEqual(edge["flat"], [130, 0])
        self.assertEqual(stats["of those, flat after"], 0)
        self.assertEqual(stats["line ends falling back"], 1)
        self.assertEqual(stats["line ends with turnback room"], 0)

    def test_turnback_keeps_room_when_neither_layout_fits_crossed_tunnel(self):
        edge, stats = self.crossed_tunnel(450, 550, 500)
        self.assertEqual(edge["levels"], [[0, 1000, 0]])
        self.assertEqual(edge["flat"], [200, 0])
        self.assertEqual(stats["of those, flat after"], 1)
        self.assertEqual(stats["line ends falling back"], 0)
        self.assertEqual(stats["line ends with turnback room"], 1)


def corridors(graph, lines, *nodes):
    """The plan of lines between two stations, each with its two stops at `nodes` of its own."""
    import realcorridors
    import realnet

    stations = [dict(x=x, y=y, name=str(x), key=str(x)) for x, y in nodes[0]]
    lines = [dict(feed="osm", stops=[0, 1], cars=2, **l) for l in lines]
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(realnet, "OUT", folder), \
            mock.patch.object(realnet, "origin", return_value=(0, 0)), \
            mock.patch.object(realnet, "line_graph", return_value=graph), \
            mock.patch.object(realcorridors, "picture"), contextlib.redirect_stdout(io.StringIO()):
        cfg = realnet.auto_city("xx", "xx")
        Path(cfg["out"]).write_text(json.dumps(dict(stations=stations, lines=lines)))
        Path(folder, "xx_real_geom.json").write_text(json.dumps({"lines": [dict(nodes=n, hops=[None]) for n in nodes]}))
        with mock.patch.dict(realnet.CITIES, xx=cfg):
            realcorridors.build("xx", folder)
        return json.loads(Path(folder, "xx_real_corridors.json").read_text())


class TrackFamilyTests(unittest.TestCase):
    """docs/architecture.md "Real networks"."""

    def check_chain(self, kinds, levels):
        points = [[0, 0], [1000, 0]]
        lines = [dict(name=k, kind=k, tph=[2, 2, 1]) for k in kinds]
        doc = corridors(_fake_graph([(points, 0, 1, 0, 4)]), lines, *[points] * len(lines))
        self.assertEqual([p["pairs"] for p in doc["pieces"]], [len(kinds)])
        model = doc["model"]
        used = set()
        self.assertEqual(len(model["lines"]), len(levels))
        for line, level in zip(model["lines"], levels):
            self.assertTrue(line["path"])
            nodes = set(line["stops"])
            for step in line["path"]:
                edge = model["edges"][step >> 1]
                nodes.update((edge["a"], edge["b"]))
                self.assertEqual([span[2] for span in edge["levels"]], [level])
            self.assertTrue(used.isdisjoint(nodes))
            used.update(nodes)

    def test_monorail_and_train(self):
        self.check_chain(["monorail", "commuter"], [1, -1])

    def test_tram_and_train(self):
        self.check_chain(["tram", "commuter"], [0, -1])

    def test_three_families(self):
        self.check_chain(["monorail", "maglev", "commuter"], [1, 1, -1])


class DoubleTrackTests(unittest.TestCase):
    """docs/architecture.md "Real networks": how many double tracks a piece gets. The map has one here, its two tracks 8 m apart."""

    def pairs(self, full, tracks, kind="commuter", operators=None):
        """Double tracks for lines drawn on `tracks` (0 or 1 each), their trains together filling one double track `full` times."""
        from realcorridors import SECTION_BASE_S, SIGNAL_BRAKE, v_reach

        graph = _fake_graph([([[0, 0], [20, y], [1980, y], [2000, 0]], 0, 1, 0, 0) for y in (0, 8)])
        tph = full * 3600 / (SECTION_BASE_S + v_reach(1800) / SIGNAL_BRAKE) / len(tracks)
        lines = [dict(name=str(i), kind=kind, tph=[tph] * 3) for i in range(len(tracks))]
        for line, operator in zip(lines, operators or ()):
            line["operator"] = operator
        piece, = corridors(graph, lines, *[[[100, 8 * t], [1900, 8 * t]] for t in tracks])["pieces"]
        self.assertEqual(piece["tracks"], 2)
        return piece["pairs"]

    def test_either_mapped_track_gives_the_same(self):
        for full, pairs in ((0.8, 1), (1.6, 3)):
            for tracks in ([0] * 6, [0, 1] * 3):
                with self.subTest(full=full, tracks=tracks):
                    self.assertEqual(self.pairs(full, tracks), pairs)

    def test_two_operators_keep_one_each(self):
        self.assertEqual(self.pairs(0.8, [0, 1], operators=["Keisei", "JR"]), 2)
        self.assertEqual(self.pairs(0.8, [0, 1], operators=["JR", "JR"]), 1)

    def test_metro_lines_on_a_track_each_keep_one_each(self):
        self.assertEqual(self.pairs(1.0, [0, 1], "metro"), 2)

    def test_a_main_line_gets_a_second_once_over_full(self):
        for kind, full, pairs in (("commuter", 0.95, 1), ("commuter", 1.05, 2), ("metro", 1.05, 1)):
            with self.subTest(kind=kind, full=full):
                self.assertEqual(self.pairs(full, [0, 0], kind), pairs)

    def test_a_piece_partly_in_tunnel_counts_its_tracks(self):
        graph = _fake_graph([c for y, n in ((0, 0), (8, 3)) for c in (
            ([[0, y], [300, y]], n, n + 1, 0, 0), ([[300, y], [2000, y]], n + 1, n + 2, 0, 4))])
        piece, = corridors(graph, [dict(name="a", kind="commuter", tph=[2, 2, 1])], [[100, 0], [1900, 0]])["pieces"]
        self.assertEqual(piece["tracks"], 2)


class SpareTrackTests(unittest.TestCase):
    """docs/architecture.md "Real networks": a line keeps off another agency's track where it has its own."""

    def tracks_taken(self, joined):
        """The chain each line takes: the subway's busiest, another operator's of the subway's feed, and PATH's. All their
        stops lie nearest the subway's used track (0), then its spare one (1), then PATH's (2), joined to neither."""
        from realcorridors import route_hops

        graph = _fake_graph([([[0, y], [1000, y], [2000, y]], a, b, 1, 4)
                             for y, a, b in ((0, 0, 1), (4, *((0, 1) if joined else (2, 3))), (-9, 4, 5))])
        lines = [dict(kind="metro", feed=feed, operator=operator, tph=[tph])
                 for feed, operator, tph in (("subway", "A", 10), ("subway", "B", 5), ("path", "PATH", 2))]
        geo = [{"nodes": [[100, 0], [1900, 0]], "hops": [None]}] * len(lines)
        hops, _ = route_hops(graph, {"lines": lines}, geo)
        return [[c for c, _, _ in h["legs"]] for h, in hops]

    def test_only_another_agency_is_kept_off_the_spare_track(self):
        self.assertEqual(self.tracks_taken(joined=True), [[0], [1], [2]])

    def test_spare_track_joined_to_nothing_is_free(self):
        self.assertEqual(self.tracks_taken(joined=False), [[0], [1], [1]])


class HighSpeedTests(unittest.TestCase):
    def test_long_main_line_bend_must_follow_any_mapped_shape(self):
        from realcorridors import route_hops

        def routed(height, flags=0, shape=None):
            graph = _fake_graph([([(0, 0), (5000, height), (10000, 0)], 0, 1, 0, flags)])
            geo = [{"nodes": [[0, 0], [10000, 0]], "hops": [shape]}]
            hops, _ = route_hops(graph, {"lines": [{"kind": "commuter", "tph": [1]}]}, geo)
            return "legs" in hops[0][0]

        self.assertTrue(routed(10000))
        self.assertTrue(routed(10000, shape=[[5000, 10000]]))
        self.assertFalse(routed(10000, flags=8))
        self.assertFalse(routed(10000, shape=[[5000, 5000]]))
        self.assertFalse(routed(15000))

    def test_parallel_main_line_has_its_own_corridor(self):
        """docs/architecture.md "Real networks"."""
        from realcorridors import line_class
        graph = _fake_graph([([(0, 0), (500, y), (1000, 0)], 0, 1, 1, 0) for y in (0, 5)])
        lines = [{"kind": "commuter", "hsr": fast} for fast in (False, True)]
        self.assertNotEqual(*map(line_class, lines))
        hops = [[{"legs": [(i, 0, graph.len[i])]}] for i in range(2)]
        cmap, _ = map_chains(graph, {"lines": lines}, hops)
        for i in range(2):
            self.assertEqual(set(cmap[i][1]), {i})


class ClosedCorridorTests(unittest.TestCase):
    def check_lap(self, direction):
        graph = ring(640)
        length = graph.len[0]
        stops = graph.pts[0][4::8][::direction]
        stops = np.vstack((stops, stops[0]))
        hops = [{"legs": graph.route(a, b, 50, 1)[3]} for a, b in zip(stops, stops[1:])]
        runs = metro_runs(graph, hops)
        spans = [(al[0], al[-1]) for _, _, al, _, _ in runs]
        for _, master, al, _, _ in runs:
            self.assertEqual(master, 0)
            self.assertTrue(np.all(direction * np.diff(al) >= -1e-8), spans)
        self.assertEqual(len(runs), 2)
        self.assertAlmostEqual(spans[0][1], length if direction > 0 else 0)
        self.assertAlmostEqual(spans[1][0], 0 if direction > 0 else length)
        self.assertAlmostEqual(sum(abs(b - a) for a, b in spans), length)
        self.assertEqual([k for run in runs for k in run[3]], list(range(len(stops))))

    def test_clockwise(self):
        self.check_lap(1)

    def test_counterclockwise(self):
        self.check_lap(-1)

    def test_short_loop_snap_away_from_closing_point(self):
        graph = ring(30)
        hops = [{"legs": [(0, 10, 40)]}, {"legs": [(0, 150, 180)]}]
        runs = metro_runs(graph, hops)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][3][1], [40, 150])


def sampled(length, master, along):
    """A chain's mapping as map_chains gives it: samples every 10 m, each at `along(d)` of `master(d)`."""
    a = np.arange(0.0, length + 1, 10.0)
    return a, np.array([master(d) for d in a]), np.array([float(along(d)) for d in a]), np.ones(len(a))


class JumpTests(unittest.TestCase):
    """A run ends where the line goes between two places the master joins only the long way."""

    def spans(self, hops, cmap, master):
        graph = _fake_graph([(master, 0, 1, 1, 4)])
        return [(al[0], al[-1], sorted(st)) for _, m, al, st, _ in line_items(hops, cmap, graph) if m == 0]

    def test_a_loop_whose_far_end_lies_beside_its_start(self):
        # Seoul Line 6 at Eungam: the track into the loop lies beside the loop's last metres first
        loop = [[0, 0], [1500, 0], [1500, 1500], [0, 1500], [0, 20]]
        cmap = {0: sampled(5980, lambda d: 0, lambda d: d),
                1: sampled(160, lambda d: 1 if d < 120 else 0, lambda d: d if d < 120 else 5980 if d < 150 else 0)}
        hops = [{"legs": [(1, 120, 160), (0, 0, 1000)]}, {"legs": [(0, 1000, 5980)]}]
        self.assertEqual(self.spans(hops, cmap, loop), [(5980, 5980, [0]), (0, 5980, [1, 2])])

    def test_places_as_far_apart_as_their_alongs_stay_one_run(self):
        # a snap between hops, or a crossover dropped, further along one stretch of track
        cmap = {0: sampled(2000, lambda d: 0, lambda d: d), 1: sampled(20, lambda d: 1, lambda d: d)}
        hops = [{"legs": [(0, 0, 500), (1, 0, 20), (0, 600, 1400)]}]
        self.assertEqual(self.spans(hops, cmap, [[0, 0], [2000, 0]]), [(0, 1400, [0, 1])])


class OneStopPerTrackTests(unittest.TestCase):
    """docs/architecture.md, "Real networks": a station has one stop on a track."""

    def test_two_stops_of_one_station_are_one_cut(self):
        def run(al, st):
            return [("run", 0, al, st, [0] * len(al))]
        # station 1 at 1000 for a line that ends there and 1100 for one that runs on
        items = [run([0, 1000], {0: [0], 1: [1000]}), run([2000, 1100, 0], {0: [2000], 1: [1100], 2: [0]})]
        places, ends, turned = station_places(items, [[0, 1], [2, 1, 0]], {})
        self.assertEqual((places[(0, 0, 1)], places[(1, 0, 1)]), (1050, 1050))
        self.assertEqual(ends, {(0, 0): (0, 1050), (1, 0): (2000, 0)})
        self.assertEqual(turned, [])

    def test_a_short_track_passed_through_keeps_its_ends(self):
        def run(m, al, st):
            return ("run", m, al, st, [0] * len(al))
        # 40 m of track 1 between two others, with a stop in the middle; then a line whose stop is on both tracks
        items = [[run(0, [0, 500], {0: [0]}), run(1, [0, 40], {1: [20]}), run(2, [0, 500], {2: [500]})],
                 [run(0, [0, 500], {0: [0], 1: [490]}), run(2, [10, 500], {1: [15], 2: [500]})]]
        _, ends, _ = station_places(items, [[0, 1, 2], [0, 3, 2]], {})
        self.assertEqual([ends[(0, r)] for r in range(3)], [(0, 500), (0, 40), (0, 500)])
        self.assertEqual([ends[(1, r)] for r in range(2)], [(0, 490), (15, 500)])

    def test_a_run_takes_the_stop_on_its_side_of_the_closing_point(self):
        L = 4000.0
        items = [[("run", 0, [3000, 3980], {0: [3000], 1: [3980]}, [0, 0])], [("run", 0, [80, 1000], {0: [80], 1: [1000]}, [0, 0])]]
        places, ends, turned = station_places(items, [[0, 1], [1, 2]], {0: L})
        self.assertEqual((places[(0, 0, 1)], places[(1, 0, 0)]), (L, 30))
        self.assertEqual(ends, {(0, 0): (3000, L), (1, 0): (30, 1000)})
        self.assertEqual(turned, [])

    def pieces(self, *polys):
        return [{"ends": (i, i + 1), "poly": np.array(p, float)} for i, p in enumerate(polys)]

    def test_stops_either_side_of_a_corridor_change_join_midway(self):
        pieces, nodes = self.pieces([[0, 0], [900, 0]], [[900, 0], [1000, 0]], [[1000, 0], [2000, 0]]), Union()
        join_stops(pieces, [{0: 7, 1: 8}, {2: 8, 3: 9}], nodes)
        self.assertEqual(nodes.find(1), nodes.find(2))
        self.assertEqual([pieces[0]["poly"][-1].tolist(), pieces[2]["poly"][0].tolist()], [[950, 0], [950, 0]])
        for P in (pieces[0], pieces[2]):
            self.assertTrue(np.all(np.diff(P["poly"][:, 0]) >= 0))

    def test_a_piece_that_passes_the_middle_starts_there(self):
        pieces, nodes = self.pieces([[0, 0], [900, 0]], [[900, 0], [1000, 0]], [[1000, 0], [2000, 0]]), Union()
        pieces.append({"ends": (1, 4), "poly": np.array([[900.0, 0], [900, 5], [1500, 5]])})
        join_stops(pieces, [{0: 7, 1: 8}, {2: 8, 3: 9}], nodes)
        self.assertEqual(pieces[3]["poly"].tolist(), [[945, 5], [1500, 5]])

    def test_stops_on_two_tracks_at_a_corner_stay_two(self):
        pieces, nodes = self.pieces([[0, 0], [900, 0]], [[900, 0], [900, 100]], [[900, 100], [900, 900]]), Union()
        join_stops(pieces, [{0: 7, 1: 8}, {2: 8, 3: 9}], nodes)
        self.assertNotEqual(nodes.find(1), nodes.find(2))


class JunctionTests(unittest.TestCase):
    """docs/architecture.md, "Real networks": a line through a junction leaves it by another side than it came in (T-8240)."""

    def model(self, *runs, to_a=None):
        """Three pieces from a stop in the middle to A, B and C; each run "AB" is a line A to B by the middle, "A" one that
        ends there, "AA" one that turns back there. In small letters it runs on a second double track beside.
        `to_a`: the piece to A, where it isn't straight."""
        at = [math.radians(d) for d in (90, 210, 330)]
        doc = {"pieces": [{"id": i, "ends": [0, i + 1], "pairs": 2 if any(r.islower() for r in runs) else 1} for i in range(3)], "lines": []}
        net = {"stations": [{"name": n, "key": n} for n in ("middle", "A", "B", "C")], "lines": []}
        for run in runs:
            a, *b = ("ABC".index(c) for c in run.upper())
            k = int(run.islower())
            stops = [a + 1, 0] + [i + 1 for i in b]
            doc["lines"].append({"path": [(a, -1, k)] + [(i, 1, k) for i in b], "stops": stops, "tph": [6, 4, 2]})
            net["lines"].append({"feed": "t", "name": run, "kind": "tram", "cars": 2, "stops": stops})
        polys = [np.linspace([0, 0], [600 * math.cos(t), 600 * math.sin(t)], 31) for t in at]
        if to_a is not None:
            polys[0] = np.array(to_a, float)
        with contextlib.redirect_stdout(io.StringIO()):
            return track_model(doc, polys, net)

    def middles(self, model):
        return [i for i, n in enumerate(model["nodes"]) if n["station"] and n["station"]["name"] == "middle"]

    def test_lines_between_all_three_arms(self):
        model = self.model("AB", "AC", "BC", "A")
        self.assertEqual(model["reversals"], [])
        self.assertEqual(len(self.middles(model)), 4)
        for l in model["lines"]:
            nodes = [model["edges"][c >> 1]["b" if c & 1 else "a"] for c in l["path"]]
            ends = [model["edges"][c >> 1]["a" if c & 1 else "b"] for c in l["path"]]
            self.assertEqual(nodes[1:], ends[:-1])
        end = model["lines"][3]["stops"][-1]
        self.assertEqual(sum(end in (e["a"], e["b"]) for e in model["edges"]), 1)

    def test_tracks_side_by_side_do_not_cross(self):
        model = self.model("AB", "AC", "BC", "ab")
        tracks = {tuple(e["beside"]): LineString(edge_line(model, e)) for e in model["edges"] if e.get("beside")}
        for piece in ("p0", "p1"):
            self.assertGreater(tracks[(piece, 0)].distance(tracks[(piece, 1)]), 4)

    def test_the_straight_run_from_the_far_station_ends_where_the_piece_bends_away(self):
        # 45 m from A the piece swings 20 m out, and is back in line 75 m from it
        model = self.model("AB", "AC", "BC", to_a=[[0, 0], [0, 300], [0, 525], [20, 540], [0, 555], [0, 600]])
        end = next(i for i, n in enumerate(model["nodes"]) if n["station"] and n["station"]["name"] == "A")
        edge = next(e for e in model["edges"] if e["b"] == end)
        self.assertLess(math.dist(edge["lead_b"], model["nodes"][end]["xy"]), 55)

    def test_two_sides_where_they_do(self):
        for runs in (("AB", "AC"), ("AB", "AC", "AA")):
            with self.subTest(runs):
                model = self.model(*runs)
                self.assertEqual(len(self.middles(model)), 1)
                self.assertEqual(len(model["reversals"]), runs.count("AA"))


class MovedEndTests(unittest.TestCase):
    def test_far_ends_are_named(self):
        """T-8135: the build's log flags an end over 100 m out."""
        def node(x, name):
            return {"xy": [x, 0.0], "level": 0, "station": name and {"platform": 40, "name": name}}
        model = {"nodes": [node(-120.0, "Far"), node(-24.0, "Near"), node(200.0, None)],
                 "edges": [{"a": 0, "b": 2}, {"a": 1, "b": 2}],
                 "moved_ends": [{"nodes": [0], "m": 120.0, "from": [0.0, 0.0]}, {"nodes": [1], "m": 24.0, "from": [0.0, 0.0]}]}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            print_moved_ends(model)
        far, near = out.getvalue().splitlines()
        self.assertIn("FAR end moved out: Far 120 m", far)
        self.assertNotIn("FAR", near)
