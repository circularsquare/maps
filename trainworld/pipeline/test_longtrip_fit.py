"""Long-trip survey pairs and independence of trips abroad."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import border_fit as BF  # noqa: E402
import gtmdview_plan  # noqa: E402
from demandview.helper import Explorer  # noqa: E402
import longtrip_fit as LF  # noqa: E402
import market_zones as MZ  # noqa: E402

# three places in one country on the equator: p, n 167 km east (a near pair), q 500 km east
PLACES = {"p": (0.0, 0.0), "n": (1.5, 0.0), "q": (4.5, 0.0)}


def with_zones(m):
    m.attractions = np.array([[0., 0., 300000.]])
    m._field = SimpleNamespace(wf=SimpleNamespace(countries=[]))
    for i, lon in enumerate(m.lon):
        pack = dict(frame=dict(lon=lon, lat=0.), inc=0.5, zones=[0, 1], zone_nh=[2., 12.],
                    sites=[[0., 0., 10000., 5000., 0], [6000., 0., 30000., 0., 1]],
                    cell_pop=[100000., 400000.], hol=[[1, 20000., 5000., 900000.]] if i else [])
        with patch.object(LF.shared_lock, "read_json", return_value=pack):
            m.zones(i)
    return m


def tiny_market(near_lon=1.5):
    rows = {z: {"place": k, "country": "AA", "lon": lon, "lat": lat, "g": 100.0, "fx": 1e-5, "tx": 1., "near_open": 1., "a": 1e6, "ta": 5e6,
                "inc": 0.4, "fh": 1e-5, "pop": 1e6, "near": []} for k, (z, (lon, lat)) in enumerate(PLACES.items())}
    rows["n"]["lon"] = near_lon
    rows["p"]["near"], rows["n"]["near"] = [[1, 500.0]], [[0, 500.0]]
    m = LF.Market(rows=rows, rule=MZ.registry_rule())
    return with_zones(m)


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


def two_country_market(b_lon=9.):
    rows = {z: {"place": k, "country": ("AA", "BB")[cc], "lon": lon, "lat": lat, "g": 100.0, "fx": 1e-5, "tx": 1., "near_open": 1., "a": 1e6,
                "ta": 5e6, "inc": 0.4, "fh": 1e-5, "pop": 1e6, "near": []} for k, (z, (lon, lat, cc)) in enumerate(TWO.items())}
    rows["b"]["lon"] = b_lon
    rule = dict(MZ.registry_rule(), border_table={"BB": "2 0", "AA": "0 5"})
    m = LF.Market(rows=rows, rule=rule)
    return with_zones(m)


class AverageDay(unittest.TestCase):
    # docs/demand-market.md:88-111, A superholiday's lean and the zone pairs.
    def test_longer_trips_keep_the_average_with_less_weekend_tilt(self):
        rate, tilt = LF.day_factors()
        self.assertAlmostEqual(rate, 1.16714, places=5)
        self.assertAlmostEqual(tilt, 0.17532, places=5)

    def test_distant_directions_equal_explicit_zone_sum(self):
        m = two_country_market()
        m.g[1] *= 3
        m.fh[0] *= 2
        inc = .5 ** m.rule["eps"]
        a, b = m.zones(0), m.zones(1)
        np.testing.assert_allclose(a.g, np.array([5000., 2500.]) * m.rule["R"] * inc)
        np.testing.assert_allclose(b.a, np.array([16000., 29000.]) * inc)
        np.testing.assert_allclose(b.ta, np.array([16000., 24000. * 4 ** m.rule["TH"] + 20000.]) * inc)
        expected = np.zeros(2)
        for i, j, ti, tj in [(0, 1, [1, 0], [0, 1]), (1, 0, [0, 1], [1, 0])]:
            x, y = m.zones(i), m.zones(j)
            legs = m.directed(i, np.array([j]), m.km(i, np.array([j])))
            for kind, (start, end) in enumerate([(x.g, y.a), (x.pop, y.ta)]):
                for u, v in np.ndindex(2, 2):
                    share = start[u] / start.sum() * end[v] / end.sum()
                    expected[kind] += legs[kind][0] * share * m.day * (1 + m.tilt * (ti[u] + tj[v]))
        np.testing.assert_allclose(m.average_pair(0, 1)[0], expected)

    def test_shared_attraction_goes_to_nearest_open_site_only(self):
        m = tiny_market(.001)
        np.testing.assert_array_equal(m.pair_tours(1, 0), [[0, 1], [1, 0]])
        np.testing.assert_array_equal(m.pair_tours(1, 2), [[1, 1], [0, 1]])

    def test_near_cutoff_before_tilt_and_packed_total(self):
        m = tiny_market()
        a, b = m.zones(0), m.zones(1)
        d = m.km(0, np.array([1]))[0]
        trips = np.array([[(a.g[u] * b.a[v] + b.g[v] * a.a[u]) * m.rule["domestic"]
                           * MZ.ground(d + (v - u) * 6, m.rule) for v in range(2)] for u in range(2)])
        m.rule["min_trips"] = np.median(trips) / 2
        selected = np.where(trips >= 2 * m.rule["min_trips"], trips, 0)
        factor = np.average(1 + m.tilt * np.array([[1, 2], [0, 1]]), weights=selected)
        np.testing.assert_allclose(m.average_pair(0, 1)[0], [1000 * m.share * m.day * factor, 0])

    def test_border_trial_uses_input_country_order_and_both_numbers(self):
        trial = np.array([[0., 3.], [7., 0.]])
        for lon in (9., 6.):
            m = two_country_market(lon)
            m.near_open[1] = 0.
            m.fx[1] = 0.
            inp = SimpleNamespace(m=m, ci=1 - m.c)
            unit = BF.pair_legs(inp, np.ones_like(trial), 1, 2)
            self.assertGreater(unit, 0.)
            self.assertAlmostEqual(BF.pair_legs(inp, trial, 2, 1), 3 * unit)

    def test_bulk_and_individual_pairs_agree_even_below_centre_onset(self):
        m = tiny_market()
        m.lon[1] = .1
        ex = Explorer.__new__(Explorer)
        ex.m = m
        ex.aggregate({0: [1, 2], 1: [0], 2: [0]}, {"AA": []})
        matrix, _ = gtmdview_plan.place_trips(m)
        for j in (1, 2):
            pair, _ = m.average_pair(0, j)
            np.testing.assert_allclose(ex.kept[tuple(sorted(("p", m.ids[j])))], pair)
            np.testing.assert_allclose(matrix[0, j], pair.sum(), rtol=1e-6)
        np.testing.assert_allclose(ex.dest.sum() / m.pop.sum(), sum(m.rates()["AA"][k] for k, *_ in LF.BANDS))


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


class DomesticMultiplier(unittest.TestCase):
    def test_comparisons_take_it_off_domestic_trips_only(self):
        # AA's p, n (near p) and q; BB's b (near q) and c
        places = {"p": (0.0, "AA"), "n": (1.5, "AA"), "q": (4.5, "AA"), "b": (6.0, "BB"), "c": (13.5, "BB")}

        def figures(held):
            """What a comparison reads off rows and a rule holding the multiplier `held`, as packed."""
            rows = {z: {"place": k, "country": cc, "lon": lon, "lat": 0.0, "g": 100.0, "a": 1e6, "ta": 5e6,
                        "inc": 0.4, "fh": 1e-5 * held, "fx": 1e-5, "tx": 1.0, "near_open": 1.0, "pop": 1e6, "near": []}
                    for k, (z, (lon, cc)) in enumerate(places.items())}
            rows["p"]["near"], rows["n"]["near"] = [[1, 500.0 * held]], [[0, 500.0 * held]]
            rows["q"]["near"], rows["b"]["near"] = [[3, 70.0]], [[2, 70.0]]
            # both copies of the file: other tests clear borders' cache, so it may no longer be MZ.RULE
            read = LF.survey_targets.borders.load_longhaul()
            with patch.dict(MZ.RULE, domestic_multiplier=held), patch.dict(read, domestic_multiplier=held):
                m =LF.Market(rows=rows, rule=dict(MZ.registry_rule(), border_table={"AA": "0 5", "BB": "2 0"}))
            pairs = {"domestic far": ("p", "q"), "domestic near": ("p", "n"), "across near": ("q", "b"),
                     "across far": ("p", "c")}
            return {k: m.both_ways(m.at[a], m.at[b])[0] for k, (a, b) in pairs.items()}

        base, doubled = figures(1), figures(2)
        self.assertTrue(all(x > 0 for x in base["domestic far"]))
        for k, v in base.items():
            self.assertGreater(v.sum(), 0, k)
            np.testing.assert_allclose(doubled[k], v, rtol=1e-12, err_msg=k)


if __name__ == "__main__":
    unittest.main()
