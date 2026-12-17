"""T-6732: longtrip_fit's stop rule, resort factor, domestic levels, and S-curve handover invariant."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h3
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import longtrip_fit as LF  # noqa: E402
import market_zones as MZ  # noqa: E402
import world_field as W  # noqa: E402

# three places in one country on the equator: p, n 167 km east (a near pair), q 500 km east, resort (px 1.5)
PLACES = {"p": (0.0, 0.0, 0.0), "n": (1.5, 0.0, 0.0), "q": (4.5, 0.0, 1.5)}


def base_rule(**extra):
    r = {k: v for k, v in MZ.RULE.items() if k not in ("task", "date", "form", "notes", "domestic")}
    r.update(MZ.pull_rule())
    r.update({"pull_gamma": 0.6, "pull_gamma_x": 0.25, "pull_off": [], "domestic": [1.0, 1.0],
              "domestic_by_country": {}, "near_km": 250.0, "min_trips": 0.01})
    r.update(extra)
    return r


def tiny_field():
    """A world field of the r5 cells within four rings of each place, 10,000 people each, the cells near q with
    q's resort excess."""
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
    rows = {z: {"place": k, "country": "AA", "lon": lon, "lat": lat, "g": 100.0, "t": 0.001, "a": 1e6, "ta": 5e6,
                "inc": 0.4, "px": px, "pop": 1e6, "near": []} for k, (z, (lon, lat, px)) in enumerate(PLACES.items())}
    rows["p"]["near"], rows["n"]["near"] = [[1, 500.0]], [[0, 500.0]]
    m = LF.Market(rows=rows, rule=base_rule(), field=tiny_field(), borders_data={"national": {}, "national_default": 1.0})
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


FAR, NEAR = {"places": [["p"], ["q"]]}, {"places": [["p"], ["n"]]}


class StopRule(unittest.TestCase):
    def test_legs_recover_both_ways_even_below_onset(self):
        m = tiny_market()
        for lon in (1.5, 0.1):
            m.lon[m.at["n"]] = lon
            sc = m.scenario()
            directed = {}
            for i in range(len(m.ids)):
                js, _, _, parts, unassigned = sc.legs(i)
                parts[0] += unassigned
                for j, part in zip(js, parts.T):
                    directed[i, j] = part
            for i, j in directed:
                np.testing.assert_allclose(directed[i, j] + directed[j, i], sc.both_ways(i, j)[0], rtol=1e-12)

    def test_master_through_the_scenario_path_is_1(self):
        m = tiny_market()
        ks = list(range(len(m.ids)))
        np.testing.assert_array_equal(m.normalisers(ks), m.normalisers(ks, m.rule))
        base, same = m.scenario(), m.scenario(**{k: m.rule[k] for k in LF.KNOBS})
        for row in (FAR, NEAR):
            b, s = base.pair(row)[0], same.pair(row)[0]
            self.assertGreater(b, 0)
            self.assertAlmostEqual(s / b, 1.0, delta=1e-12)

    def test_resort_factor_moves_only_far_part(self):
        m = tiny_market()
        g0, t0 = m.directed(m.rule, m.at["p"], np.array([m.at["q"]]), np.array([500.0]), m.g[0], m.t[0])
        r_off = {**m.rule, "pull_off": ["AA"]}
        g1, t1 = m.directed(r_off, m.at["p"], np.array([m.at["q"]]), np.array([500.0]), m.g[0], m.t[0])
        self.assertEqual(g0[0], g1[0])
        self.assertAlmostEqual(t0[0] / t1[0], math.exp(0.6 * 1.5), delta=1e-12)


# two countries on the equator: AA's p and q, BB's b and c 500 km apart
TWO = {"p": (0.0, 0.0, 0.0, 0), "q": (4.5, 0.0, 1.5, 0), "b": (9.0, 0.0, 1.5, 1), "c": (13.5, 0.0, 1.5, 1)}


def two_country_market():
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
    rows = {z: {"place": k, "country": ("AA", "BB")[cc], "lon": lon, "lat": lat, "g": 100.0, "t": 0.001, "a": 1e6,
                "ta": 5e6, "inc": 0.4, "px": px, "pop": 1e6, "near": []} for k, (z, (lon, lat, px, cc)) in enumerate(TWO.items())}
    m = LF.Market(rows=rows, rule=base_rule(), field=MZ.Field(wf=wf, ex=ex), borders_data={"national": {}, "national_default": 1.0})
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


def line_market():
    """Four places of AA on the equator, 334 km apart (p, r, v, s); master's figures only, so no field."""
    rows = {z: {"place": k, "country": "AA", "lon": 3.0 * k, "lat": 0.0, "g": 100.0, "t": 0.001, "a": 1e6, "ta": 5e6,
                "inc": 0.4, "px": 0.0, "pop": 1e6, "near": []} for k, z in enumerate("prvs")}
    m = LF.Market(rows=rows, rule=base_rule(pull_off=["AA"]), field=None, borders_data={"national": {}, "national_default": 1.0})
    m._tours = {k: 0.0 for k in range(len(rows))}
    return m


class Levels(unittest.TestCase):
    """T-6732: domestic levels (kR, kT) multiply only a country's domestic trips (ground and far), leaving trips
    abroad and other countries unchanged."""

    def test_one_one_is_master_and_levels_leave_abroad_and_others_unchanged(self):
        m = two_country_market()
        base = m.scenario()
        one = m.scenario(levels={"AA": (1.0, 1.0), "BB": (1.0, 1.0)})
        moved = m.scenario(levels={"AA": (2.0, 3.0)})
        rb, r1, rm = base.rates(), one.rates(), moved.rates()
        for c in ("AA", "BB"):
            for k in [b[0] for b in LF.BANDS] + ["abroad", "km", "km_300"]:
                self.assertEqual(r1[c][k], rb[c][k], (c, k))
        # AA's trips abroad and all of BB's rates are unchanged
        self.assertEqual(rm["AA"]["abroad"], rb["AA"]["abroad"])
        for k in [b[0] for b in LF.BANDS] + ["abroad", "km", "km_300"]:
            self.assertEqual(rm["BB"][k], rb["BB"][k], k)
        # AA's domestic pair moves by kR on ground and kT on far
        g0, t0, _ = base.parts({"places": [["p"], ["q"]]})
        g1, t1, _ = moved.parts({"places": [["p"], ["q"]]})
        self.assertAlmostEqual(g1 / g0, 2.0, delta=1e-12)
        self.assertAlmostEqual(t1 / t0, 3.0, delta=1e-12)
        self.assertGreater(rb["AA"]["km"], 0)
        self.assertGreater(rb["AA"]["km_300"], 0)

    def fit_made_at(self, m, group, pairs, level):
        made = m.scenario(levels={group: level})
        rows = [{"places": [[a], [b]], "id": f"{a}{b}", "value": made.pair({"places": [[a], [b]]})[0], "modes": "all",
                 "source": ["x"]} for a, b in pairs]
        with patch.object(LF, "MIN_DAY", 0.0), patch.object(LF.survey_targets, "load", return_value={"sources": {"x": {"year": 1}}, "targets": []}):
            return LF.fit_level(m, group, rows, m.scenario(), log=lambda s: None), rows

    def test_the_fit_finds_the_level_its_counts_were_made_at(self):
        m = line_market()
        pairs = [("p", "r"), ("r", "v"), ("v", "s"), ("p", "v"), ("r", "s"), ("p", "s")]
        base = m.scenario()
        sides = [base.parts({"places": [[a], [b]]}) for a, b in pairs]
        self.assertEqual(sum(g >= t for g, t, _ in sides), 3)
        f, _ = self.fit_made_at(m, "AA", pairs, (0.8, 1.3))
        self.assertEqual(f["kind"], "pairs")
        self.assertAlmostEqual(f["kR"], 0.8, delta=1e-9)
        self.assertAlmostEqual(f["kT"], 1.3, delta=1e-9)

    def test_one_number_when_the_votes_dont_split(self):
        m = two_country_market()
        f, rows = self.fit_made_at(m, "BB", [("b", "c")] * 2, (0.8, 1.3))
        self.assertEqual(f["kind"], "one number")
        g, t, _ = m.scenario().parts(rows[0])
        self.assertAlmostEqual(LF.at((f["kR"], f["kT"]), (2 * g, 2 * t)) / sum(r["value"] for r in rows), 1.0, delta=1e-9)


class CurveInvariant(unittest.TestCase):
    """T-6732 done-when 3: the rule alone at every domestic pair in longhaul.json has log-log slope turning by at
    most 0.25 within 1% of distance past 60 km, and never rises with distance."""

    def test_rule_alone_is_smooth_and_monotone(self):
        import market_rows
        R = MZ.RULE
        rows = [r for r in market_rows.load(LF.ROOT).values() if r["country"] == "US"]
        pop = sum(r["pop"] for r in rows)
        g = sum(r["g"] for r in rows) / pop
        t = sum(r["t"] for r in rows) / pop
        a = sum(r["a"] for r in rows) / len(rows)
        ta = sum(r["ta"] for r in rows) / len(rows)
        d = np.geomspace(25.0, 3000.0, 2000)
        on = np.clip((d - R["onset_km"][0]) / (R["onset_km"][1] - R["onset_km"][0]), 0, 1)
        ton = MZ.handover(d, R)
        gr = g * a * on * (1.0 - ton) * np.maximum(d, R["d0_km"]) ** -R["A"]
        tl = t * ta * ton * np.maximum(d, R["D1_km"]) ** -R["G"]
        ld = np.log(d)
        for name, (kr, kt) in R["domestic"].items():
            y = kr * gr + kt * tl
            ly = np.log(np.maximum(y, 1e-300))
            s = np.diff(ly) / np.diff(ld)
            self.assertFalse((s[d[:-1] > 60.0] > 0).any(), f"{name}: curve rose with distance")
            ds = np.abs(np.diff(s)) / np.diff(ld)[1:] * 0.01
            turn = float(np.max(np.where(d[1:-1] > 60.0, ds, 0.0)))
            self.assertLess(turn, 0.25, f"{name}: max turn {turn:.3f} >= 0.25")


if __name__ == "__main__":
    unittest.main()
