"""Closed corridors on real networks such as Chengdu Metro Line 7."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realcorridors import line_items, map_chains  # noqa: E402
from test_real_tram import _fake_graph  # noqa: E402


def ring(radius):
    angles = np.linspace(0, -2 * np.pi, 49)
    points = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    points[-1] = points[0]
    return _fake_graph([(points, 0, 0, 1, 4)])


def metro_runs(graph, hops):
    cmap, _ = map_chains(graph, {"lines": [{"kind": "metro"}]}, [hops])
    return line_items(hops, cmap, {0: graph.len[0]})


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
