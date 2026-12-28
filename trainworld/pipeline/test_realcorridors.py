"""Closed corridors on real networks such as Chengdu Metro Line 7."""
import contextlib
import io
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realcorridors import Union, join_stops, line_items, map_chains, print_moved_ends, station_places  # noqa: E402
from test_real_tram import _fake_graph  # noqa: E402


def ring(radius):
    angles = np.linspace(0, -2 * np.pi, 49)
    points = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    points[-1] = points[0]
    return _fake_graph([(points, 0, 0, 1, 4)])


def metro_runs(graph, hops):
    cmap, _ = map_chains(graph, {"lines": [{"kind": "metro"}]}, [hops])
    return line_items(hops, cmap, graph)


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


class MovedEndTests(unittest.TestCase):
    def test_far_and_held_ends_are_named(self):
        """T-8135: the build's log flags an end over 100 m out, and says what held one back."""
        def node(x, name, level=0):
            return {"xy": [x, 0.0], "level": level, "station": name and {"platform": 40, "name": name}}
        model = {"nodes": [node(-120.0, "Far"), node(-24.0, "Near"), node(-30.0, "Other", -1), node(200.0, None)],
                 "edges": [{"a": 0, "b": 3}, {"a": 1, "b": 3}],
                 "moved_ends": [{"nodes": [0], "m": 120.0, "from": [0.0, 0.0], "short": 0.0, "held_by": None},
                                {"nodes": [1], "m": 24.0, "from": [0.0, 0.0], "short": 21.0, "held_by": 2}]}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            print_moved_ends(model)
        far, near, held = out.getvalue().splitlines()
        self.assertIn("FAR end moved out: Far 120 m", far)
        self.assertNotIn("FAR", near)
        self.assertIn("21 m short of room to turn: the platform at Other (level -1) is in the way", held)
