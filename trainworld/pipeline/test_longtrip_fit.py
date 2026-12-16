"""T-5960: longtrip_fit's stop rule. Master's own values through the scenario path (the field's normalisers worked out
again under them) give every pair 1.000; a stronger pull then raises a pulled far pair and, with each origin's
departures kept, lowers a near one."""
import sys
import unittest
from pathlib import Path

import h3
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import longtrip_fit as LF  # noqa: E402
import market_zones as MZ  # noqa: E402
import world_field as W  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

# three places in one country on the equator: p, n 167 km east (a near pair), q 500 km east, pulled (px 2)
PLACES = {"p": (0.0, 0.0, 0.0), "n": (1.5, 0.0, 0.0), "q": (4.5, 0.0, 2.0)}


def tiny_field():
    """A world field of the r5 cells within four rings of each place, 10,000 people each, the cells near q with
    q's excess."""
    cells = set()
    for lon, lat, _ in PLACES.values():
        cells |= set(h3.grid_disk(h3.latlng_to_cell(lat, lon, 5), 4))
    cells = sorted(cells)
    ll = np.array([h3.cell_to_latlng(c) for c in cells])
    n = len(cells)
    r5 = W.Level(5, np.array([h3.str_to_int(c) for c in cells], np.uint64), ll[:, 1].copy(), ll[:, 0].copy(),
                 np.full(n, 1e4), np.full(n, 3e4), np.zeros(n, np.int64), np.zeros(n, np.int64))
    r4 = W._coarsen(r5, 4)
    r3 = W._coarsen(r4, 3)
    wf = SimpleNamespace(r5=r5, r4=r4, r3=r3, countries=[{"iso2": "AA"}])
    ex = np.where(W.km(PLACES["q"][0], PLACES["q"][1], r5.lon, r5.lat) < 30, PLACES["q"][2], 0.0)
    return MZ.Field(wf=wf, ex=ex)


def tiny_market():
    rule = {**{k: v for k, v in MZ.RULE.items() if k not in ("task", "date", "form", "notes")}, **MZ.pull_rule(),
            "pull_gamma": 0.6, "pull_off": [], "near_km": 250.0, "min_trips": 0.01}
    rows = {z: {"place": k, "country": "AA", "lon": lon, "lat": lat, "g": 100.0, "t": 0.001, "a": 1e6, "ta": 5e6,
                "inc": 0.4, "px": px, "pop": 1e6, "near": []} for k, (z, (lon, lat, px)) in enumerate(PLACES.items())}
    rows["p"]["near"], rows["n"]["near"] = [[1, 500.0]], [[0, 500.0]]
    m = LF.Market(rows=rows, rule=rule, field=tiny_field(), borders_data={"national": {}, "national_default": 1.0})
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


FAR, NEAR = {"places": [["p"], ["q"]]}, {"places": [["p"], ["n"]]}


class StopRule(unittest.TestCase):
    def test_master_through_the_scenario_path_is_1(self):
        m = tiny_market()
        ks = list(range(len(m.ids)))
        # the field under master's own knobs is the built one to the bit
        np.testing.assert_array_equal(m.normalisers(ks), m.normalisers(ks, m.rule))
        base, same = m.scenario(), m.scenario(**{k: m.rule[k] for k in LF.KNOBS})
        for row in (FAR, NEAR):
            b, s = base.pair(row)[0], same.pair(row)[0]
            self.assertGreater(b, 0)
            self.assertAlmostEqual(s / b, 1.0, delta=1e-12)

    def test_a_stronger_pull_moves_trips_out_and_keeps_departures(self):
        m = tiny_market()
        base, up = m.scenario(), m.scenario(pull_gamma=1.2)
        self.assertGreater(up.pair(FAR)[0], base.pair(FAR)[0])
        self.assertLess(up.pair(NEAR)[0], base.pair(NEAR)[0])
        # p's departures are shared over more weight, so its row's g and t fall
        self.assertTrue((up.ratios([m.at["p"]]) < 1).all())

    def test_only_a_row_the_pull_reaches_anchors(self):
        m = tiny_market()
        # 500 km is half the 300-700 km window's pull, 167 km none of it
        anchors, unreached = LF.reached(m, [dict(FAR, id="far"), dict(NEAR, id="near")])
        self.assertEqual(([r["id"] for r in anchors], [r["id"] for r in unreached]), (["far"], ["near"]))


# two countries on the equator: AA's p and q as above, BB's b and c 500 km apart, both pulled
TWO = {"p": (0.0, 0.0, 0.0, 0), "q": (4.5, 0.0, 2.0, 0), "b": (9.0, 0.0, 2.0, 1), "c": (13.5, 0.0, 2.0, 1)}


def two_country_market():
    """The tiny market's kind over TWO: each field cell in the country of its nearest place, the excess of a place
    within 30 km."""
    cells = set()
    for lon, lat, _, _ in TWO.values():
        cells |= set(h3.grid_disk(h3.latlng_to_cell(lat, lon, 5), 4))
    cells = sorted(cells)
    ll = np.array([h3.cell_to_latlng(c) for c in cells])
    n = len(cells)
    d = np.array([W.km(lon, lat, ll[:, 1], ll[:, 0]) for lon, lat, _, _ in TWO.values()])
    near = np.argmin(d, axis=0)
    country = np.array([v[3] for v in TWO.values()])[near].astype(np.int64)
    r5 = W.Level(5, np.array([h3.str_to_int(c) for c in cells], np.uint64), ll[:, 1].copy(), ll[:, 0].copy(),
                 np.full(n, 1e4), np.full(n, 3e4), country, np.zeros(n, np.int64))
    r4 = W._coarsen(r5, 4)
    wf = SimpleNamespace(r5=r5, r4=r4, r3=W._coarsen(r4, 3), countries=[{"iso2": "AA"}, {"iso2": "BB"}])
    ex = np.where(d.min(axis=0) < 30, np.array([v[2] for v in TWO.values()])[near], 0.0)
    rule = {**{k: v for k, v in MZ.RULE.items() if k not in ("task", "date", "form", "notes")}, **MZ.pull_rule(),
            "pull_gamma": 0.6, "pull_off": [], "near_km": 250.0, "min_trips": 0.01}
    rows = {z: {"place": k, "country": ("AA", "BB")[cc], "lon": lon, "lat": lat, "g": 100.0, "t": 0.001, "a": 1e6,
                "ta": 5e6, "inc": 0.4, "px": px, "pop": 1e6, "near": []} for k, (z, (lon, lat, px, cc)) in enumerate(TWO.items())}
    m = LF.Market(rows=rows, rule=rule, field=MZ.Field(wf=wf, ex=ex), borders_data={"national": {}, "national_default": 1.0})
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


class PerCountry(unittest.TestCase):
    """T-5960 per-country: a country's live value through its own path is master to the bit, a home gamma is
    pull_gamma x pull_country_gamma, another country's leaves it alone, and the median rule finds the gamma its
    counts were made at."""

    def test_a_countrys_home_gamma_leaves_another_countrys_normalisers(self):
        """What lets `home` work out only its own countries' places: the field under BB's home gamma gives AA's
        places master's normalisers to the bit, and BB's others."""
        m = two_country_market()
        aa, bb = [m.at["p"], m.at["q"]], [m.at["b"], m.at["c"]]
        R = m.home(["BB"], 1.5).R
        np.testing.assert_array_equal(m.normalisers(aa, R), m.normalisers(aa))
        self.assertTrue((m.normalisers(bb, R) != m.normalisers(bb)).all())

    def test_live_through_the_country_path_is_1(self):
        m = tiny_market()
        base, same = m.scenario(), m.home(["AA"], 0.6)
        for row in (FAR, NEAR):
            self.assertAlmostEqual(same.pair(row)[0] / base.pair(row)[0], 1.0, delta=1e-12)

    def test_a_home_gamma_is_the_pulls_gamma_times_the_countrys(self):
        m = tiny_market()
        a, b = m.home(["AA"], 1.2).pair(FAR)[0], m.scenario(pull_gamma=1.2).pair(FAR)[0]
        self.assertAlmostEqual(a / b, 1.0, delta=1e-9)
        self.assertGreater(a, m.scenario().pair(FAR)[0])

    def test_another_countrys_gamma_leaves_these_places_alone(self):
        m = tiny_market()
        s = m.home(["BB"], 2.0)
        self.assertEqual(s.pair(FAR)[0], m.scenario().pair(FAR)[0])
        self.assertEqual(s.ratios([0, 1, 2]).tolist(), [[1.0, 1.0]] * 3)

    def test_the_median_rule_finds_the_counts_gamma(self):
        m = tiny_market()
        made = m.home(["AA"], 1.2).pair(FAR)[0]
        rows = [dict(FAR, id=f"far{k}", value=made, modes="all") for k in range(2)]
        with patch.object(LF, "MIN_DAY", 0.0):
            f = LF.fit_country(m, "AA", rows, log=lambda s: None)
        self.assertTrue(f["fitted"])
        self.assertIsNone(f["flag"])
        self.assertAlmostEqual(f["gamma"], 1.2, delta=0.006)
        self.assertLess(f["stop"], 1e-9)


if __name__ == "__main__":
    unittest.main()
