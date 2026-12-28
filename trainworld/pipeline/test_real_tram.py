"""T-3514: real-network start saves build tram lines on tram track, separate from rail/metro."""
import os
import sys
import unittest

import numpy as np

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

    def test_a_line_end_has_room_to_turn(self):
        """docs/architecture.md, "Real networks": the end at x = 0, short of room, runs on by all that is missing, but never
        through another platform or a junction (here 30 m on). The other end stays."""
        north, south, west = [[-30, -500], [-30, 0]], [[-30, 0], [-30, 500]], [[-30, 0], [-300, 300]]
        # pieces by their ends' nodes, 3 to 6 on the tracks 30 m on
        ends = [[0, 1], [1, 2], [3, 4], [4, 5], [4, 6]]
        stops, passes = ([[2, 1, 0], [3, 1, 0]], [3, 4, 5]), ([[2, 1, 0], [3, 1, 0]], [3, 5])
        branch = ([[2, 1, 0], [4, 1, 0]], [3, 6])
        for what, x, tracks, others, m, short, held_by in [
            ("short by less than half a platform", 73, [], [], 17.0, 0.0, None),
            ("short by more", 45, [], [], 45.0, 0.0, None),
            ("over other track", 45, [north, south], [passes], 45.0, 0.0, None),
            ("another platform", 45, [north, south], [stops], 24.0, 21.0, "4"),
            ("a junction", 45, [north, south, west], [passes, branch], 24.0, 21.0, "junction"),
        ]:
            with self.subTest(what):
                polys = [np.array([a, np.add(a, b) / 2, b], float) for a, b in [[[0, 0], [x, 0]], [[x, 0], [1000, 0]], *tracks]]
                paths = [([[0, 1, 0], [1, 1, 0]], [0, 1, 2]), *others]
                doc = {"pieces": [{"id": i, "pairs": 1, "ends": ends[i]} for i in range(len(polys))],
                       "lines": [{"path": p, "stops": s, "tph": [6, 6, 6]} for p, s in paths]}
                net = {"lines": [{"kind": "tram", "cars": 2, "stops": s, "feed": "osm", "name": "11"} for _, s in paths],
                       "stations": [{"name": n, "key": n} for n in "0123456"]}
                model = realshared.track_model(doc, polys, net)
                nodes = model["nodes"]
                self.assertEqual([n["xy"][0] for n in nodes if n["station"] and n["station"]["name"] in "012"], [-m, x, 1000.0])
                end, = model["moved_ends"]
                self.assertEqual((nodes[end["nodes"][0]]["station"]["name"], end["m"], end["short"]), ("0", m, short))
                by = None if end["held_by"] is None else nodes[end["held_by"]]["station"]
                self.assertEqual("junction" if end["held_by"] is not None and by is None else by and by["name"], held_by)
                for path in model["lines"][0]["path"]:
                    self.assertTrue(np.all(np.diff(reallevels.edge_line(model, model["edges"][path >> 1])[:, 0]) > 0))


if __name__ == "__main__":
    unittest.main()
