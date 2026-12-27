"""Long-trip survey pairs and independence of trips abroad."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import longtrip_fit as LF  # noqa: E402
import market_zones as MZ  # noqa: E402

# three places in one country on the equator: p, n 167 km east (a near pair), q 500 km east
PLACES = {"p": (0.0, 0.0), "n": (1.5, 0.0), "q": (4.5, 0.0)}


def tiny_market():
    rows = {z: {"place": k, "country": "AA", "lon": lon, "lat": lat, "g": 100.0, "fx": 1e-5, "tx": 1., "near_open": 1., "a": 1e6, "ta": 5e6,
                "inc": 0.4, "fh": 1e-5, "pop": 1e6, "near": []} for k, (z, (lon, lat)) in enumerate(PLACES.items())}
    rows["p"]["near"], rows["n"]["near"] = [[1, 500.0]], [[0, 500.0]]
    m = LF.Market(rows=rows, rule=MZ.registry_rule())
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


FAR, NEAR = {"places": [["p"], ["q"]]}, {"places": [["p"], ["n"]]}


class StopRule(unittest.TestCase):
    def test_legs_recover_both_ways_even_below_onset(self):
        m = tiny_market()
        for lon in (1.5, 0.1):
            m.lon[m.at["n"]] = lon
            directed = {}
            for i in range(len(m.ids)):
                js, _, _, parts, unassigned = m.legs(i)
                parts[0] += unassigned
                for j, part in zip(js, parts.T):
                    directed[i, j] = part
            for i, j in directed:
                np.testing.assert_allclose(directed[i, j] + directed[j, i], m.both_ways(i, j)[0], rtol=1e-12)

    def test_survey_pairs_have_trips(self):
        m = tiny_market()
        for row in (FAR, NEAR):
            self.assertGreater(m.pair(row)[0], 0)


# two countries on the equator: AA's p and q, BB's b and c 500 km apart
TWO = {"p": (0.0, 0.0, 0), "q": (4.5, 0.0, 0), "b": (9.0, 0.0, 1), "c": (13.5, 0.0, 1)}


def two_country_market():
    rows = {z: {"place": k, "country": ("AA", "BB")[cc], "lon": lon, "lat": lat, "g": 100.0, "fx": 1e-5, "tx": 1., "near_open": 1., "a": 1e6,
                "ta": 5e6, "inc": 0.4, "fh": 1e-5, "pop": 1e6, "near": []} for k, (z, (lon, lat, cc)) in enumerate(TWO.items())}
    rule = dict(MZ.registry_rule(), border_table={"BB": "2 0", "AA": "0 5"})
    m = LF.Market(rows=rows, rule=rule)
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


class Domestic(unittest.TestCase):
    def test_each_direction_has_its_own_number(self):
        m = two_country_market()
        d = m.km(1, np.array([2]))
        np.testing.assert_allclose(m.directed(1, np.array([2]), d),
                                   np.array(m.directed(2, np.array([1]), d)) * 5 / 2)

    def test_domestic_numbers_leave_trips_abroad_unchanged(self):
        m = two_country_market()
        base = m.rates()
        m.rule["domestic"] *= 2
        m.fh *= 3
        moved = m.rates()
        for c in ("AA", "BB"):
            self.assertGreater(base[c]["abroad"], 0)
            self.assertEqual(moved[c]["abroad"], base[c]["abroad"])
            g0, t0 = base[c]["parts"]["300+"]
            g1, t1 = moved[c]["parts"]["300+"]
            self.assertAlmostEqual(g1 / g0, 2.0, delta=1e-12)
            self.assertAlmostEqual(t1 / t0, 3.0, delta=1e-12)
            self.assertGreater(base[c]["km"], 0)
            self.assertGreater(base[c]["km_300"], 0)


if __name__ == "__main__":
    unittest.main()
