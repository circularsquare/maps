"""docs/demand-rules.md M37a: the zones near an attraction share its visitors. python -I trainworld/pipeline/test_attraction_shares.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import attraction_shares  # noqa: E402

KM = 1 / 111.195  # degrees at the equator


def put_zone(packs, zone, cells, country="AA", ground=None):
    """A pack of `cells` (km east, people, leisure jobs) with its boundary from `ground` km east to another; its registry row."""
    import numpy as np
    columns = {"x_m": [1000 * c[0] for c in cells], "y_m": [0] * len(cells), "pop": [c[1] for c in cells],
               "leisure_jobs": [c[2] for c in cells], "errand_jobs": [1] * len(cells)}
    arrays, body = [], b""
    for name, v in columns.items():
        arrays.append({"name": name, "dtype": "f32", "per": "cell", "offset": len(body), "count": len(v)})
        body += np.array(v, "<f4").tobytes() + b"\0" * (4 * len(v) % 8)
    header = {"cells": len(cells), "origin": {"lon": 0, "lat": 0}, "arrays": arrays}
    (packs / f"{zone}.json").write_text(json.dumps(header), encoding="utf-8")
    (packs / f"{zone}.bin").write_bytes(body)
    w, e = (KM * x for x in ground or (1000, 1001))
    ring = [[w, -1], [e, -1], [e, 1], [w, 1], [w, -1]]
    (packs / f"{zone}.boundary.geojson").write_text(json.dumps(
        {"features": [{"geometry": {"type": "Polygon", "coordinates": [ring]}}]}), encoding="utf-8")
    return {"id": zone, "country": country, "box": [w, -1, e, 1]}


def sight(row, km, visitors=365000):
    return [row, f"Sight {row}", KM * km, 0, visitors, 0, "museum"]


class Shares(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.rules({}, [])

    def rules(self, national, pairs):
        (self.p / "borders.json").write_text(json.dumps({"national": national, "national_default": 0.05}), encoding="utf-8")
        (self.p / "border_pairs.json").write_text(json.dumps({"pairs": pairs}), encoding="utf-8")

    def of(self, *cities, at=0):
        """The zones' thousandths of a sight `at` km east."""
        got = attraction_shares.shares([sight(7, at)], self.p, cities, self.p).get("7")
        if got is not None:
            self.assertEqual(sum(got[1::2]), 1000)
        return got and dict(zip(got[::2], got[1::2]))

    def test_nearer_and_bigger_zones_get_more(self):
        a = put_zone(self.p, "a", [(-1, 100, 10)], ground=(-9, 0.5))
        self.assertEqual(self.of(a, put_zone(self.p, "b", [(1, 100, 10)])), {"a": 500, "b": 500})
        nearer = self.of(a, put_zone(self.p, "b", [(2.5, 100, 10)]))
        self.assertGreater(nearer["a"], nearer["b"])
        bigger = self.of(a, put_zone(self.p, "b", [(1, 300, 10)]))
        self.assertEqual(bigger, {"a": 375, "b": 625}, "half by people (1 to 3), half by leisure jobs (1 to 1)")
        beyond = self.of(a, put_zone(self.p, "b", [(1, 100, 10), (6, 200, 0)]))
        self.assertEqual(beyond, {"a": 429, "b": 571}, "b's people 6 km off weigh in too, half as much each as those at 1 km")

    def test_borders_cut_who_comes_and_never_the_total(self):
        a = put_zone(self.p, "a", [(-1, 100, 10)], ground=(-9, 0.5))
        abroad = put_zone(self.p, "b", [(1, 100, 10)], country="BB")
        self.assertEqual(self.of(a, abroad), {"a": 952, "b": 48})
        self.rules({"AA|BB": 0.5}, [])
        self.assertEqual(self.of(a, abroad), {"a": 667, "b": 333})
        self.assertEqual(self.of(a, abroad, at=0.6), {"a": 297, "b": 703}, "in neither zone: a's people cross to b, the nearest")
        self.rules({"AA|BB": 0}, [])
        self.assertEqual(self.of(a, abroad), {"a": 1000})
        self.rules({}, [{"a": "b", "b": "a", "factor": 0.25}])
        self.assertEqual(self.of(a, abroad), {"a": 800, "b": 200})

    def test_jerusalem_and_ramallah_keep_their_own_share_for_sights(self):
        self.rules({}, [{"a": "jer", "b": "ram", "factor": 0.2}])
        jer = put_zone(self.p, "jer", [(-1, 100, 10)], country="IL", ground=(-9, 0.5))
        self.assertEqual(self.of(jer, put_zone(self.p, "ram", [(1, 100, 10)], country="PS")), {"jer": 667, "ram": 333})

    def test_one_zone_near_gives_no_entry(self):
        a = put_zone(self.p, "a", [(-1, 100, 10)], ground=(-9, 0.5))
        self.assertIsNone(self.of(a, put_zone(self.p, "b", [(3.1, 100, 10)])))

    def test_an_older_answer_is_replaced(self):
        cities = [put_zone(self.p, "a", [(-1, 100, 10)], ground=(-9, 0.5)), put_zone(self.p, "b", [(1, 100, 10)])]
        game, registry = self.p / "attractions.json", self.p / "registry.json"
        rows = [sight(7, 0), sight(-8, -2)]
        game.write_text(json.dumps({"rows": rows, "shares": {"-8": ["b", 1000]}}), encoding="utf-8")
        registry.write_text(json.dumps({"cities": cities}), encoding="utf-8")
        attraction_shares.write(game, self.p, registry, self.p, [])
        self.assertEqual(json.loads(game.read_text(encoding="utf-8")), {"rows": rows, "shares": {"7": ["a", 500, "b", 500]}})


if __name__ == "__main__":
    unittest.main()
