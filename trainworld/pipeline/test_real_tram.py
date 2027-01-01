"""T-3514: real-network start saves build tram lines on tram track, separate from rail/metro."""
import os
import sys
import unittest

import numpy as np
from shapely.geometry import LineString, Point

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reallevels  # noqa: E402
import realroute  # noqa: E402
import realshared  # noqa: E402


def _fake_graph(chains):
    """Build a minimal realroute.Graph without disk I/O: chains = [(pts, ja, jb, fam, flags), ...]."""
    g = object.__new__(realroute.Graph)
    g.pts, g.cum, g.ja, g.jb, g.fam, g.ha, g.hb, g.flags = [], [], [], [], [], [], [], []
    g.grid, g.adj = {}, {}
    for pts, ja, jb, fam, flags in chains:
        p = np.asarray(pts, float)
        seg = np.hypot(*np.diff(p, axis=0).T)
        k = len(g.pts)
        head_m = realroute.HEADING_TRAM_M if fam == 2 else realroute.HEADING_M
        g.pts.append(p)
        g.cum.append(np.concatenate([[0.0], np.cumsum(seg)]))
        g.ja.append(ja)
        g.jb.append(jb)
        g.fam.append(fam)
        g.flags.append(flags)
        g.ha.append(realroute.Graph._end_heading(p, g.cum[-1], False, head_m))
        g.hb.append(realroute.Graph._end_heading(p, g.cum[-1], True, head_m))
        g.adj.setdefault(ja, []).append(2 * k)
        g.adj.setdefault(jb, []).append(2 * k + 1)
        for pt in p:
            cell = (int(pt[0] // realroute.CELL), int(pt[1] // realroute.CELL))
            g.grid.setdefault(cell, []).append(k)
    g.len = [float(c[-1]) for c in g.cum]
    return g


def length(p):
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


class RealTramTests(unittest.TestCase):
    def test_platform_len_by_kind(self):
        self.assertEqual(realshared.platform_len(1, tram=True), 20)
        self.assertEqual(realshared.platform_len(2, tram=True), 40)
        self.assertEqual(realshared.platform_len(6, tram=True), 80)
        self.assertEqual(realshared.platform_len(2, tram=False), 60)
        self.assertEqual(realshared.platform_len(6, tram=False), 120)

    def test_realroute_keeps_rail_off_tram_chains(self):
        g = _fake_graph([
            ([[0.0, 0.0], [500.0, 0.0]], 0, 1, 2, 0),      # tram chain
            ([[0.0, 40.0], [500.0, 40.0]], 2, 3, 1, 4),    # subway chain
        ])
        self.assertEqual([c for _, c, _, _ in g.candidates(np.array([0.0, 0.0]), 50.0, allow_tram=False)], [1])
        self.assertEqual([c for _, c, _, _ in g.candidates(np.array([0.0, 0.0]), 50.0, allow_tram=True)], [0, 1])
        r_rail = g.route(np.array([0.0, 0.0]), np.array([500.0, 0.0]), 50.0, 1)
        r_tram = g.route(np.array([0.0, 0.0]), np.array([500.0, 0.0]), 50.0, 2)
        self.assertIsNotNone(r_rail)
        self.assertIsNotNone(r_tram)
        self.assertEqual([c for c, _, _ in r_rail[3]], [1])
        self.assertEqual([c for c, _, _ in r_tram[3]], [0])

    def test_reallevels_keeps_street_tram_above_subway(self):
        # Tram chain at ground (flags=0) directly above a subway tunnel chain (flags=4)
        g = _fake_graph([
            ([[0.0, 0.0], [600.0, 0.0]], 0, 1, 2, 0),
            ([[0.0, 0.0], [600.0, 0.0]], 2, 3, 1, 4),
        ])
        model = {
            "nodes": [
                {"xy": [0.0, 0.0], "level": -1, "station": {"platform": 40, "name": "T-A", "key": "t:a"}},
                {"xy": [600.0, 0.0], "level": -1, "station": {"platform": 40, "name": "T-B", "key": "t:b"}},
                {"xy": [0.0, 0.0], "level": -1, "station": {"platform": 120, "name": "M-A", "key": "m:a"}},
                {"xy": [600.0, 0.0], "level": -1, "station": {"platform": 120, "name": "M-B", "key": "m:b"}},
            ],
            "edges": [
                {"a": 0, "b": 1, "lead_a": None, "lead_b": None, "line": []},
                {"a": 2, "b": 3, "lead_a": None, "lead_b": None, "line": []},
            ],
        }
        reallevels.assign(model, g, tram_edges=frozenset({0}))
        self.assertEqual([model["nodes"][0]["level"], model["nodes"][1]["level"]], [0, 0])
        self.assertEqual([model["nodes"][2]["level"], model["nodes"][3]["level"]], [-1, -1])

    def test_a_branch_keeps_its_bends(self):
        """docs/architecture.md, "Real networks": a branch bending away from a junction keeps its mapped curve."""
        through = np.column_stack([np.linspace(-2000, 2000, 161), np.zeros(161)])
        heading = np.deg2rad(np.linspace(60, 150, 81))
        steps = 1500 * (np.pi / 2) / 80 * np.column_stack([np.cos(heading), np.sin(heading)])
        branch = np.vstack([[0, 0], np.cumsum(steps, axis=0)])
        net = {"lines": [{"kind": "metro", "cars": 6, "stops": [0, i], "feed": "osm", "name": str(i)} for i in (1, 2)],
               "stations": [{"name": c, "key": c} for c in "abc"]}
        for direction in (1, -1):
            with self.subTest(direction=direction):
                ends = [[0, 1], [1, 2], [1, 3][::direction]]
                doc = {"pieces": [{"id": i, "pairs": 1, "ends": e} for i, e in enumerate(ends)],
                       "lines": [{"path": [[0, 1, 0], [1, 1, 0]], "stops": [0, 2], "tph": [6] * 3},
                                 {"path": [[0, 1, 0], [2, direction, 0]], "stops": [0, 3], "tph": [6] * 3}]}
                model = realshared.track_model(doc, [through[:81], through[80:], branch[::direction]], net)
                main, spur = [{v >> 1 for v in line["path"]} for line in model["lines"]]
                edge = next(model["edges"][i] for i in spur - main if model["edges"][i]["lead_a"] is not None)
                laid = reallevels.edge_line(model, edge)
                self.assertLess(np.hypot(*np.diff(laid, axis=0).T).max(), 1000)
                track = LineString(laid)
                self.assertLess(max(track.distance(Point(p)) for p in branch), 60)

    def test_a_lead_trims_a_short_kink(self):
        """Both sharp turns fit within the cut to the first gentle turn."""
        poly = [[0, 0], [80, 0], [100, 40], [110, 50], [220, 0], [1000, 0]]
        doc = {"pieces": [{"id": 0, "pairs": 1, "ends": [0, 1]}],
               "lines": [{"path": [[0, 1, 0]], "stops": [0, 1], "tph": [6] * 3}]}
        net = {"lines": [{"kind": "metro", "cars": 6, "stops": [0, 1], "feed": "osm", "name": "1"}],
               "stations": [{"name": c, "key": c} for c in "ab"]}
        model = realshared.track_model(doc, [poly], net)
        self.assertEqual([p for edge in model["edges"] for p in edge["line"]], [[220, 0]])

    def test_monorail_above_subway(self):
        """docs/architecture.md "Real networks"."""
        points = [[0, 0], [600, 0]]
        graph = _fake_graph([(points, 0, 1, 1, 4)])
        model = {"nodes": [{"xy": p} for p in points], "edges": [{"a": 0, "b": 1}]}
        reallevels.assign(model, graph, raised={0})
        self.assertEqual([n["level"] for n in model["nodes"]], [1, 1])
        self.assertEqual(model["edges"][0]["levels"], [[0, 600, 1]])

    def test_a_line_end_has_room_to_turn(self):
        """docs/architecture.md, "Real networks": an end short of room runs on by all that is missing, the others stay, and
        the track keeps the real curve's length (T-8135)."""
        def straight(a, b):
            return np.array([a, np.add(a, b) / 2, b], float)
        # the stop stands at the start of 300 m of curve; then 200 m straight to the next one
        t, go = np.linspace(0, 1, 61), np.array([np.cos(1), np.sin(1)])
        bend = 300 * np.column_stack([np.sin(t), 1 - np.cos(t)])
        curve = np.vstack([bend, bend[-1] + go * np.linspace(5, 200, 40)[:, None]])
        ahead = straight(curve[-1], curve[-1] + 1000 * go)
        for what, polys, kind, cars, moved in [
            ("by less than half a platform", [straight([0, 0], [73, 0]), straight([73, 0], [1000, 0])], "tram", 2, {"a": 17.0}),
            ("by more", [straight([0, 0], [45, 0]), straight([45, 0], [1000, 0])], "tram", 2, {"a": 45.0}),
            ("both ends of a line of two stops", [straight([0, 0], [73, 0])], "tram", 2, {"a": 18.5, "b": 18.5}),
            ("on a curve", [curve, ahead], "metro", 20, {"a": 130.0}),
            ("on a curve, at the piece's far end", [ahead[::-1], curve[::-1]], "metro", 20, {"c": 130.0}),
        ]:
            with self.subTest(what):
                n = len(polys)
                doc = {"pieces": [{"id": i, "pairs": 1, "ends": [i, i + 1]} for i in range(n)],
                       "lines": [{"path": [[i, 1, 0] for i in range(n)], "stops": list(range(n + 1)), "tph": [6, 6, 6]}]}
                net = {"lines": [{"kind": kind, "cars": cars, "stops": list(range(n + 1)), "feed": "osm", "name": "11"}],
                       "stations": [{"name": c, "key": c} for c in "abc"]}
                model = realshared.track_model(doc, polys, net)
                nodes = model["nodes"]
                self.assertEqual({nodes[m["nodes"][0]]["station"]["name"]: m["m"] for m in model["moved_ends"]}, moved)
                laid = [reallevels.edge_line(model, e) for e in model["edges"]]
                self.assertAlmostEqual(sum(map(length, laid)), sum(map(length, polys)) + sum(moved.values()), delta=1.0)
                if "curve" not in what:
                    self.assertTrue(all(np.all(np.diff(p[:, 0]) > 0) for p in laid))

    def test_junctions_with_no_room_between_them_are_one(self):
        """docs/architecture.md, "Real networks": a short piece gets one junction for its two ends, and only a piece
        joins junctions."""
        def model_of(stops, pieces, routes, passed=(), bends={}, starts={}):
            """`stops` are points, `pieces` the pairs of them they join, `routes` the points each line runs by. No line
            stops at those in `passed`, a piece in `bends` runs by way of that point, and one in `starts` is drawn from
            that point on."""
            polys = [np.array([starts.get((a, b), stops[a]), *bends.get((a, b), []), stops[b]], float) for a, b in pieces]
            called = [[n for n in r if n not in passed] for r in routes]
            path = [[[pieces.index((a, b)), 1, 0] if (a, b) in pieces else [pieces.index((b, a)), -1, 0]
                     for a, b in zip(r, r[1:])] for r in routes]
            doc = {"pieces": [{"id": i, "pairs": 1, "ends": list(e)} for i, e in enumerate(pieces)],
                   "lines": [{"path": p, "stops": r, "tph": [6] * 3} for p, r in zip(path, called)]}
            net = {"lines": [{"kind": "tram", "cars": 2, "stops": r, "feed": "osm", "name": str(i)} for i, r in enumerate(called)],
                   "stations": [{"name": str(i), "key": str(i)} for i in range(len(stops))]}
            return realshared.track_model(doc, polys, net)

        def junctions(model):
            return sum(not n["station"] for n in model["nodes"])

        def check_paths(model, routes):
            for line, route in zip(model["lines"], routes):
                ends = [(model["edges"][v >> 1]["a"], model["edges"][v >> 1]["b"])[::-1 if v & 1 else 1] for v in line["path"]]
                self.assertEqual([b for _, b in ends[:-1]], [a for a, _ in ends[1:]])
                self.assertEqual([model["nodes"][n]["station"]["name"] for n in line["stops"]], [str(s) for s in route])
                # a line passes a junction from one side to the other
                for u, v in zip(line["path"], line["path"][1:]):
                    node, into = ends[line["path"].index(u)][1], model["edges"][u >> 1]
                    if not model["nodes"][node]["station"]:
                        a, b = (np.subtract(toward(model, e, node), model["nodes"][node]["xy"])
                                for e in (into, model["edges"][v >> 1]))
                        self.assertLess(a @ b, 0)

        def toward(model, edge, node):
            """The point `edge` leaves `node` toward."""
            end, other = ("a", "b") if edge["a"] == node else ("b", "a")
            return edge["lead_" + end] or model["nodes"][edge[other]]["xy"]

        def check_headings(model):
            """The ends at a junction lie along one heading, or the game refuses it (`NodeHeading`)."""
            for i, node in enumerate(model["nodes"]):
                if node["station"]:
                    continue
                to = [toward(model, e, i) for e in model["edges"] if i in (e["a"], e["b"])]
                at = np.array([np.arctan2(*np.subtract(p, node["xy"])[::-1]) for p in to])
                self.assertLess(np.abs((at - at[0] + np.pi / 2) % np.pi - np.pi / 2).max(), 0.003)

        # a branch leaves each of the two middle stops across the piece between them, one more sharply than the other,
        # so the two junctions have different headings
        pieces = [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5)]
        routes = [[0, 1, 2, 3], [0, 1, 4], [3, 2, 5]]
        for gap, want in ((29, 1), (60, 2)):
            with self.subTest(gap=gap):
                stops = [(-500, 0), (0, 0), (gap, 0), (gap + 500, 0), (500, 150), (gap - 500, -250)]
                model = model_of(stops, pieces, routes)
                self.assertEqual(junctions(model), want)
                self.assertGreaterEqual(min(length(reallevels.edge_line(model, e)) for e in model["edges"]), 3)
                check_paths(model, routes)
                check_headings(model)

        # three junctions in a chain, headed about 0, 50 and 100 degrees
        u = np.array([np.cos(np.radians(100)), np.sin(np.radians(100))])
        m = np.array([20, 0])
        stops = [(-500, 0), (0, 0), tuple(m), tuple(m + 18 * u), tuple(m + 500 * u), (500, 150),
                 tuple(m + 18 * u - 500 * np.array([u[1], -u[0]]) - 300 * u)]
        pieces = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (3, 6)]
        routes = [[0, 1, 2, 3, 4], [0, 1, 5], [4, 3, 6]]
        model = model_of(stops, pieces, routes, passed=(2,),
                         bends={(1, 5): [(60, 0)], (3, 6): [tuple(m + 18 * u - 60 * u)]})
        self.assertEqual(junctions(model), 1)
        check_paths(model, [[0, 1, 3, 4], [0, 1, 5], [4, 3, 6]])
        check_headings(model)

        # the junctions at a piece's two ends have passed each other by 4 m, as at Rome Termini, where the branches are
        # drawn from beside the piece; farther apart than it is long, they stay two
        pieces = [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5)]
        routes = [[0, 1, 2, 3], [0, 1, 4], [3, 2, 5]]
        for long, apart, want in ((44, 14, 1), (29, 54, 2)):
            with self.subTest(long=long, apart=apart):
                stops = [(-500, 0), (0, 0), (long, 0), (500, 0), (500, 150), (-500, 3 * apart + 100)]
                model = model_of(stops, pieces, routes, passed=(1, 2), starts={(1, 4): (30, 0), (2, 5): (18 - 2 * long, 3 * apart)})
                self.assertEqual(junctions(model), want)
                check_headings(model)
                if want == 1:
                    check_paths(model, [[0, 3], [0, 4], [3, 5]])

        # a 4 m piece, with lines between all three arms at one end: its junction there and the one at the other end, drawn to
        # one side, are 4.7 m apart, more than the piece is long but less than two junctions need
        stops = [(-500, 0), (0, 0), (4, 0), (500, 0), (500, 150), (-500, 150)]
        model = model_of(stops, pieces, [*routes, [4, 1, 2, 3]], passed=(1, 2), starts={(2, 5): (1, 13.5)})
        self.assertEqual(junctions(model), 3)
        check_paths(model, [[0, 3], [0, 4], [3, 5], [4, 3]])
        check_headings(model)

        # two pieces turn square aside from a stop: short ones, and each arm has its own junction, or the one junction
        # past the platform stands beyond their ends and trams run there and back
        pieces = [(0, 1), (1, 2), (1, 3), (1, 4), (3, 5), (4, 6)]
        routes = [[0, 1, 2], [0, 1, 3, 5], [0, 1, 4, 6]]
        for long, want in ((30, 4), (200, 1)):
            with self.subTest(aside=long):
                stops = [(-500, 0), (0, 0), (500, 0), (0.5, long), (0.5, -long), (0.5, long + 500), (0.5, -long - 500)]
                model = model_of(stops, pieces, routes)
                self.assertEqual(junctions(model), want)
                check_paths(model, routes)
                if want == 4:
                    for line in model["lines"][1:]:
                        laid = sum(length(reallevels.edge_line(model, model["edges"][v >> 1])) for v in line["path"])
                        self.assertLess(laid, 1000 + long + 20)

        # two forks facing each other on separate pieces, their junctions 1 m apart
        stops = [(-500, 0), (0, 0), (500, 0), (500, 150), (600, 1), (100, 1), (-400, 1), (-400, 151)]
        pieces = [(0, 1), (1, 2), (1, 3), (4, 5), (5, 6), (5, 7)]
        routes = [[0, 1, 2], [0, 1, 3], [4, 5, 6], [4, 5, 7]]
        model = model_of(stops, pieces, routes)
        at = [n["xy"] for n in model["nodes"] if not n["station"]]
        self.assertEqual(len(at), 2)
        self.assertLess(np.hypot(*np.subtract(*at)), 2)
        check_paths(model, routes)

    def test_a_ring_runs_through_the_stop_that_closes_it(self):
        """docs/architecture.md, "Real networks": a line whose first and last stop are one station runs through it, unless
        it comes back along the track it left by."""
        corner = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
        square = [np.linspace(corner[i], corner[(i + 1) % 4], 21) for i in range(4)]
        # starting halfway along a side, the ring closes straight on
        half = [np.array([[500, 0], [1000, 0], [1000, 500]], float), np.array([[1000, 500], [1000, 1000], [500, 1000]], float),
                np.array([[500, 1000], [0, 1000], [0, 500]], float), np.array([[0, 500], [0, 0], [500, 0]], float)]
        beside = [np.array([[0, 0], [1000, 0]], float), np.array([[1000, 8], [0, 8]], float)]
        ring = [[0, 1], [1, 2], [2, 3], [3, 0]]
        # each route: its path, its stops' nodes and their stations
        round_trip = ([[i, 1, 0] for i in range(4)], [0, 1, 2, 3, 0], [0, 1, 2, 3, 0])
        through = ([[3, 1, 0], [0, 1, 0]], [3, 0, 1], [3, 0, 1])
        for what, polys, ends, routes, tph, closed in [
            ("a ring", half, ring, [round_trip], 6, True),
            ("a ring that closes at a corner", square, ring, [round_trip], 6, True),
            ("with a second pattern through it", half, ring, [round_trip, through], 20, True),
            ("out and back side by side", beside, [[0, 1], [1, 0]], [([[0, 1, 0], [1, 1, 0]], [0, 1, 0], [0, 1, 0])], 6, False),
            ("two end stations on one node", half, ring, [(*round_trip[:2], [0, 1, 2, 3, 4])], 6, False),
        ]:
            with self.subTest(what):
                doc = {"pieces": [{"id": i, "pairs": 1, "ends": e} for i, e in enumerate(ends)],
                       "lines": [{"path": p, "stops": s, "tph": [tph] * 3} for p, s, _ in routes]}
                net = {"lines": [{"kind": "metro", "cars": 6, "stops": s, "feed": "osm", "name": str(i)} for i, (*_, s) in enumerate(routes)],
                       "stations": [{"name": c, "key": c} for c in "abcde"]}
                model = realshared.track_model(doc, polys, net)
                first, *_, last = model["lines"][0]["stops"]
                self.assertEqual(first == last, closed)
                if closed:
                    self.assertEqual((model["moved_ends"], model["reversals"]), ([], []))


if __name__ == "__main__":
    unittest.main()
