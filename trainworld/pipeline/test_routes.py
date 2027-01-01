"""A pair no road joins drives at 1.3 times the straight line in the game (docs/demand-runtime.md "Routed walking
and driving").

    venv\\Scripts\\python.exe -m unittest trainworld/pipeline/test_routes.py
"""
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import routes  # noqa: E402

SPACING_M = 2000.0


def zones(n):
    """`n` one-cell zones in a row, a square apart."""
    at = np.arange(n)
    return routes.ZoneSet({}, {"zone": at, "zone_gx": at, "zone_gy": np.zeros(n), "x_m": at * SPACING_M,
                               "y_m": np.zeros(n), "pop": np.ones(n), "jobs": np.ones(n)})


def two_roads():
    """A graph of two roads with no way between them, each in short ways so that it has junctions."""
    x = np.concatenate([np.repeat(np.linspace(x0, x1, 50), 2)[1:-1] for x0, x1 in ((0.0, 7.0), (9.0, 15.0))]) * SPACING_M
    n = len(x) // 2
    ways = {"off": np.arange(n + 1) * 2, "lon": np.degrees(x / routes.R_EARTH), "lat": np.zeros(len(x)),
            "flags": np.ones(n, int), "cls": np.zeros(n, int)}
    with mock.patch.object(routes, "MIN_COMPONENT", 2):
        return routes.RoadGraph([ways], 0.0, 0.0)


class InlinePool:
    """multiprocessing.Pool in this process, so the test starts none."""
    def __init__(self, workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def imap_unordered(self, f, xs):
        return map(f, xs)


class NoPath(unittest.TestCase):
    def setUp(self):
        src = (HERE.parent / "sim/src/demand/kernel.rs").read_text(encoding="utf-8")
        a, b = re.search(r"road_routed_scale: ([\d.]+) / ([\d.]+),", src).groups()
        self.scale = float(a) / float(b)

    def driven(self, q):
        return np.exp(np.asarray(q, float) / routes.QSCALE) * self.scale

    def assert_no_path(self, q):
        step = routes.ROAD_DETOUR * (np.exp(0.5 / routes.QSCALE) - 1)  # half a stored step
        np.testing.assert_allclose(self.driven(q), routes.ROAD_DETOUR, rtol=0, atol=step)

    def test_no_road_to_join(self):
        graph = SimpleNamespace(joinable=False, n=0)
        near, _, far, _, _ = routes.drive_tables(zones(16), graph, None, None, log=lambda *a, **k: None)
        self.assert_no_path(near)
        self.assert_no_path(far)

    def test_far_pair_with_no_path_among_roads(self):
        with mock.patch("multiprocessing.Pool", InlinePool), \
                mock.patch.object(routes, "crosses_water", lambda xa, *a: np.zeros(len(xa), bool)):
            _, sup, far, _, _ = routes.drive_tables(zones(16), two_roads(), None, None, log=lambda *a, **k: None)
        n = int(sup.max()) + 1
        far = far.reshape(n, n)
        self.assertEqual(n, 4)
        self.assert_no_path(far[:2, 2:])
        self.assertLess(self.driven(far[0, 1]), 1.2)  # a straight road: the routed factor, scaled


if __name__ == "__main__":
    unittest.main()
