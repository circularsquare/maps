"""T-6845, T-7609, T-7798: border_fit's legs with no border on a small field and between two places' zones; its rules on
four countries, in the order they apply; the similar pair; and the lift toward no border and the multiplier applied after
the fit."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import border_fit as BF  # noqa: E402
import market_zones as MZ  # noqa: E402
import world_field as W  # noqa: E402

A, B, C, D = range(4)   # A and C share a land border; B and D are far from everyone
NAN = np.nan
FIGURES = "gtmd night cap visitors similar hand".split()


def run(closed=(), **figures):
    """What `targets` makes of a few pairs' figures ({(a, b): legs a day}): 1,000 legs with no border and a day-trip
    multiple of 2 on every pair, a survey's counts, no flights unless given. As (target, source name) by pair."""
    n = 4
    x = {k: np.full((n, n), NAN) for k in FIGURES} | {"air": np.zeros((n, n))}
    for k, cells in figures.items():
        for q, v in cells.items():
            x[k][q] = v
    land, shut = np.zeros((2, n, n), bool)
    land[A, C] = land[C, A] = True
    for q in closed:
        shut[q] = True
    T, src = BF.targets(nb=np.full((n, n), 1000.0), multiple=np.full((n, n), 2.0), land=land, closed=shut,
                        night_src=np.full((n, n), BF.SRC["survey"]), **x)
    return lambda *q: (T[q], BF.SOURCES[src[q]])


def tiny_field():
    """A field of five r3 cells, all beyond W.MID_KM of (0, 0) (so only the far branch), in countries 0 and 1
    and one with no country (-1, as the world field marks it), with the pull off in both."""
    lon, lat, country = np.array([20.0, 30.0, 40.0, -25.0, -40.0]), np.array([0.0, 5.0, -5.0, 10.0, -8.0]), np.array([0, 1, 0, 1, -1])
    assert (W.km(0.0, 0.0, lon, lat) > W.MID_KM).all()
    empty = SimpleNamespace(lon=np.zeros(0), lat=np.zeros(0), country=np.zeros(0, np.int64), start=np.zeros(0, np.int64), end=np.zeros(0, np.int64))
    F = object.__new__(MZ.Field)
    F.wf = SimpleNamespace(r5=empty, r4=empty, r3=SimpleNamespace(lon=lon, lat=lat, country=country),
                           countries=[{"iso2": "AA"}, {"iso2": "BB"}])
    none = np.zeros(0)
    F.a = [none, none, np.array([4e5, 2e5, 1e6, 3e5, 6e5])]
    F.tb = [none, none, np.array([2e5, 7e5, 5e5, 1e5, 4e5])]
    F.inc = [none, none, np.array([0.4, 1.0, 0.7, 0.2, 0.5])]
    F.floor = np.array([[1.0, 0.3], [0.3, 1.0]])
    F.off = np.array([True, True])
    return F


def shared_cell_field():
    """From (0, 0): a cell of B's 334 km away, and 2,200 km away a coarse cell holding A's people and a few of B's, each
    in a fine cell of its own."""
    F = tiny_field()
    F.wf.r5 = SimpleNamespace(lon=np.array([3.0, 20.0, 20.5]), lat=np.zeros(3), country=np.array([B, A, B]))
    coarse = dict(lon=np.array([3.0, 20.0]), lat=np.zeros(2), country=np.array([B, A]), start=np.array([0, 1]))
    F.wf.r4 = SimpleNamespace(**coarse, end=np.array([1, 3]))
    F.wf.r3 = SimpleNamespace(**coarse, end=np.array([1, 2]))
    F.a, F.tb = F.up(np.array([2e5, 4e5, 1e4])), F.up(np.array([1e5, 7e5, 3e4]))
    F.inc = [np.ones(3), np.ones(2), np.ones(2)]
    for lv, pop in zip((F.wf.r5, F.wf.r4, F.wf.r3), F.up(np.array([2e5, 4e5, 1e4]))):
        lv.pop = pop
    return F


def cells(F):
    return F.cells(0.0, 0.0, split=True)


class Legs(unittest.TestCase):
    """The unit legs: a budget shared over the world as the trips' own curves share it."""

    def test_a_country_inside_anothers_coarse_cell_keeps_its_trips(self):
        F = shared_cell_field()
        _, _, _, today = F.normalisers(0.0, 0.0, A, 0.5, by_country=True)
        tp = F.trip_terms(cells(F), A, 0.5, BF.overnight_share)[-1]
        near = F._terms([(1, np.array([0]), np.array([BF.fit.W.km(0.0, 0.0, 3.0, 0.0)]))], A, 0.5)[2][0]
        weight = F.border_weights(A, 0.5)[B]
        self.assertAlmostEqual(today[B] / (weight * near), 1)   # the coarse cell counts as A's
        self.assertGreater(tp[B], near)

    def test_ground_trips_stop_where_the_far_part_takes_over(self):
        F = shared_cell_field()
        wg, gp, *_ = F.trip_terms(cells(F), A, 0.5, BF.overnight_share)
        self.assertEqual(gp[A], 0.0)         # 2,200 km away, though the sum counts it
        self.assertGreater(wg, gp.sum())
        self.assertGreater(gp[B], 0.0)

    def test_the_overnight_part_is_weighed_cell_by_cell(self):
        """B has a cell 334 km away and a small one at 2,280 km: its overnight share lies between theirs, and its ground
        trips, all to the near cell, take that cell's."""
        F = shared_cell_field()
        _, gp, tp, gn, tn, _ = F.trip_terms(cells(F), A, 0.5, BF.overnight_share)
        near, far = (BF.overnight_share(BF.fit.W.km(0.0, 0.0, x, 0.0)) for x in (3.0, 20.5))
        self.assertAlmostEqual(gn[B] / gp[B], near)
        self.assertTrue(near < tn[B] / tp[B] < far)

    def test_legs_with_no_border_do_not_depend_on_the_border_weight(self):
        """The same nearby trips under a loose and a tight border: today's legs abroad move, those with no border don't,
        and the overnight ones take NEAR_ABROAD of the nearby ones."""
        got = []
        for floor in (0.9, 0.1):
            F = shared_cell_field()
            F.floor = np.array([[1.0, floor], [floor, 1.0]])
            ng, nt = F.normalisers(0.0, 0.0, A, 0.5)
            whole, gp, tp, gn, tn, _ = F.trip_terms(cells(F), A, 0.5, BF.overnight_share)
            m = SimpleNamespace(lon=[0.0], lat=[0.0], inc=[0.5], pop=[1000.0], g=[30.0 / ng], t=[70.0 / nt], day=1.0)
            got.append(BF.field_legs(F, m, np.array([A]), np.zeros((2, 2), bool), [ng / whole]))
        (Ug, Ut, Un, today, fx), (Ug2, Ut2, Un2, today2, _) = got
        np.testing.assert_allclose((Ug, Ut, Un), (Ug2, Ut2, Un2))
        self.assertLess(Ug[A].sum(), 30.0)
        self.assertAlmostEqual(Un[A, B], BF.NEAR_ABROAD * 30.0 / whole * gn[B] + 1000.0 * fx[0] * tn[B])
        self.assertGreater(today[A, B], 1.1 * today2[A, B])
        self.assertEqual(today[A, A], 0.0)


class Faraway(unittest.TestCase):
    def test_a_person_makes_the_pot_times_the_share_who_live_far_away(self):
        F = shared_cell_field()
        pot = MZ.FAR_W * 0.5 ** MZ.RULE["eps"]
        far = F.trip_terms(cells(F), A, 0.5, np.ones_like)[2]
        near_b = MZ.handover(BF.fit.W.km(0.0, 0.0, 3.0, 0.0), MZ.RULE)
        self.assertAlmostEqual(MZ.far_rate(F, cells(F), 0.5) * far.sum() / pot, (4.1e5 + 2e5 * near_b) / 6.1e5)
        home = F.tb[0][1] * MZ.far_curve(BF.fit.W.km(0.0, 0.0, 20.0, 0.0), MZ.RULE)
        self.assertAlmostEqual(MZ.far_rate(F, cells(F), 0.5, A) * home / pot, 1)

    def test_a_country_draws_by_its_people_whatever_their_density(self):
        F = shared_cell_field()
        F.inc[0] = np.array([0.5, 1.0, 0.5])
        for denser in (1.0, 3.0):
            F.tb = F.up(np.array([1e5, 7e5, 3e4]) * [denser, 1.0, 1.0])
            F.__dict__.pop("country_draw", None)
            into = np.bincount(F.wf.r5.country, F.tb[0] * F.country_draw[F.wf.r5.country], 2)
            np.testing.assert_allclose(into, [4e5, 2.1e5 * 0.5 ** MZ.RULE["eps"]])


class Zones(unittest.TestCase):
    """Place 0 in A with one zone, place 1 in B with a zone 100 km off and one 200 km off drawing 1% as much."""

    def setUp(self):
        self.rule = {**MZ.RULE, "min_trips": 0.01}
        at = lambda *lon: BF.fit.W._unit(np.array(lon), np.zeros(len(lon)))
        deg = 180 / np.pi / BF.fit.W.R_KM
        self.sides = {0: (at(0.0), np.array([40.0]), np.array([10.0])),
                      1: (at(100 * deg, 200 * deg), np.array([20.0, 0.2]), np.array([1000.0, 10.0]))}
        self.curve = [MZ.ground(d, self.rule) for d in (100.0, 200.0)]

    def trips(self, number=None):
        return BF.near_trips(self.sides, {0: np.array([1])}, np.array([A, B]), 2, self.rule, number)

    def test_every_zone_pair_each_way_at_its_own_distance(self):
        c1, c2 = self.curve
        np.testing.assert_allclose(self.trips(), [[0, 40 * (1000 * c1 + 10 * c2)], [10 * (20 * c1 + 0.2 * c2), 0]])

    def test_a_zone_pair_is_left_out_by_the_mean_of_its_two_ways(self):
        c1, c2 = self.curve
        out, back = 400 * c2, 2 * c2
        least = 2 * 0.01 / BF.NEAR_ABROAD
        ab = np.array([[0, 0.9 * least / out], [1.0, 0]])          # with B's way at 1, just under or over
        for up, both in ((1.0, False), (1.2, True)):
            got = self.trips(ab * [[0, up], [1, 0]])
            np.testing.assert_allclose(got[A, B], 40 * 1000 * c1 + (out if both else 0))
            np.testing.assert_allclose(got[B, A], 10 * 20 * c1 + (back if both else 0))

    def test_a_zone_files_sides(self):
        z = {"inc": 0.5, "zones": [[0, 0], [1, 0]], "zone_ng": [4.0, 0.0], "zone_tw": [0.0, 7.0],
             "frame": {"lon": 10.0, "lat": 0.0},
             "sites": [[0.0, 0.0, 100.0, 50.0, 0], [6000.0, 0.0, 300.0, 50.0, 1]]}
        xyz, g, a = BF.zone_sides(z, MZ.RULE)
        s = 0.5 ** MZ.RULE["eps"]
        np.testing.assert_allclose(g, [100 * MZ.RULE["R"] * s / 4, 0])
        np.testing.assert_allclose(a, [200 * 400 / 600 * s, 400 * 400 / 600 * s + 7 * s])
        np.testing.assert_allclose(np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) - 10, np.degrees([0, 6000 / MZ.R_EARTH]))


class Targets(unittest.TestCase):
    def test_the_rules_order(self):
        """One land pair with every figure, the first taken away each time."""
        given = dict(hand=10.0, visitors=700.0, night=30.0, gtmd=400.0)
        want = [(10.0, "hand"), (700.0, "visitors"), (60.0, "survey"), (400.0, "gtmd"), (0.0, "none")]
        for w in want:
            self.assertEqual(run(**{k: {(A, C): v} for k, v in given.items()})(A, C), w)
            if given:
                given.pop(next(iter(given)))

    def test_a_closed_border_is_0_whatever_the_figures_but_the_hand_tables(self):
        given = {k: {q: 700.0 for q in ((A, B), (A, C))} for k in ("visitors", "night", "gtmd", "air")}
        t = run(closed=[(A, B), (A, C)], **given)
        self.assertEqual((t(A, B), t(A, C)), ((0.0, "closed"), (0.0, "closed")))
        self.assertEqual(run(closed=[(A, C)], hand={(A, C): 10.0}, **given)(A, C), (10.0, "hand"))

    def test_an_overnight_count_is_held_to_all_visitors_and_never_under_itself(self):
        for cap, want in ((NAN, 60.0), (50.0, 50.0), (20.0, 30.0)):
            for q in ((A, C), (A, B)):
                self.assertEqual(run(night={q: 30.0}, cap={q: cap})(*q), (want, "survey"))

    def test_only_a_neighbours_gtmd_figure_is_held_to_no_border(self):
        t = run(gtmd={(A, C): 1500.0, (A, B): 1500.0})
        self.assertEqual((t(A, C), t(A, B)), ((1000.0, "gtmd"), (1500.0, "gtmd")))

    def test_a_similar_pair_is_for_far_pairs_and_held_to_no_border(self):
        t = run(similar={(A, B): 40.0, (A, D): 1500.0, (A, C): 40.0})
        self.assertEqual((t(A, B), t(A, D), t(A, C)), ((40.0, "similar"), (1000.0, "similar"), (0.0, "none")))

    def test_flights_are_a_floor_where_there_is_no_land_border(self):
        far = {(A, B): 500.0}
        self.assertEqual(run(air=far)(A, B), (500.0, "air"))
        self.assertEqual(run(air=far, night={(A, B): 30.0})(A, B), (500.0, "air"))
        self.assertEqual(run(air=far, gtmd={(A, B): 600.0})(A, B), (600.0, "gtmd"))
        self.assertEqual(run(air=far, hand={(A, B): 10.0})(A, B), (10.0, "hand"))
        self.assertEqual(run(air={(A, C): 500.0})(A, C), (0.0, "none"))

    def test_half_the_legs_are_overnight_at_the_curves_distance(self):
        np.testing.assert_allclose(BF.overnight_share(np.array([0.0, BF.NIGHT_KM])), [0.0, 0.5])
        np.testing.assert_allclose(BF.overnight_share(np.array([30.0, 100.0, 200.0, 500.0])), [0.07, 0.35, 0.62, 0.88],
                                   atol=0.01)


class Similar(unittest.TestCase):
    """Origins 0 to 3 have figures for destinations 4 to 7, in order of distance from 4; origin 0 has none for 4."""

    def setUp(self):
        self.real = np.full((8, 8), NAN)
        self.real[0, 5:] = 100.0, 100.0, 100.0
        self.real[1:4, 4:] = 20.0, 10.0, 5.0, 40.0     # 4 gets 2, 4 and 0.5 times what 5, 6 and 7 do
        self.land = np.zeros((8, 8), bool)
        at = np.arange(8.0)
        self.km = np.abs(at[:, None] - at)
        self.want = np.zeros((8, 8), bool)
        self.want[0, 4] = True

    def pick(self):
        x, ref, by = BF.similar_pairs(self.real, self.land, self.km, self.want)
        self.assertEqual(np.isfinite(x).sum(), int(np.isfinite(x[0, 4])))
        return x[0, 4], ref[0, 4], by[0, 4]

    def test_the_middle_one_scaled_by_both_ends_visitors(self):
        self.assertEqual(self.pick(), (200.0, 5, 2.0))

    def test_the_lower_of_two(self):
        self.real[0, 7] = NAN
        self.assertEqual(self.pick(), (200.0, 5, 2.0))

    def test_one_needing_much_scaling_goes_only_where_two_others_are_left(self):
        self.real[1:4, 5] = 1.0                         # now 20 times
        self.assertEqual(self.pick(), (50.0, 7, 0.5))
        self.real[0, 6:] = NAN
        self.assertEqual(self.pick(), (2000.0, 5, 20.0))

    def test_neighbours_are_left_out_at_both_ends(self):
        self.land[0, 5] = self.land[5, 0] = True        # 0 touches 5: no look-alike for it
        self.assertEqual(self.pick(), (50.0, 7, 0.5))
        self.land[1, 4] = self.land[4, 1] = True        # two origins left for 4: too few to scale by
        self.assertTrue(np.isnan(self.pick()[0]))


class Inputs(unittest.TestCase):
    def inputs(self, n):
        inp = BF.Inputs.__new__(BF.Inputs)
        inp.n, inp.land, inp.scale = n, np.zeros((n, n), bool), np.full(n, (365 / 2) ** 0.5)   # a visit a year is a leg a day
        inp.iso2 = "AA BB CC DD".split()[:n]
        inp.of2 = {c: k for k, c in enumerate(inp.iso2)}
        return inp

    def test_one_way_gtmd_counts_at_both_hubs(self):
        inp = self.inputs(2)
        inp.wf = SimpleNamespace(locate=lambda lon, lat: (lon,))
        inp.popA = inp.scale = np.ones(2)
        inp.gtmd_filled = np.array([[NAN, 500 * 365], [NAN, NAN]])
        routes = {"airports": {"a": [A, 0], "b": [B, 0]}, "routes": [["a", "b", 2000 * 365 * BF.AIR_HIGH]]}
        with patch.object(BF, "found") as path:
            path.return_value.read_text.return_value = json.dumps(routes)
            air = inp.read_air()
        np.testing.assert_allclose(inp.tau, [0.5, 0.5])
        self.assertAlmostEqual(air[A, B], 500)
        inp.scale = np.array([0.5, 0.1])        # half of A's people and a tenth of B's are in the game
        with patch.object(BF, "found") as path:
            path.return_value.read_text.return_value = json.dumps(routes)
            self.assertAlmostEqual(inp.read_air()[A, B], 500 * 0.5 * 0.1)
        self.assertAlmostEqual(inp.legs(np.full((2, 2), 365 / 2))[A, B], 0.5 * 0.1)

    def test_an_official_count_beats_a_survey_and_a_survey_eurostat(self):
        inp = self.inputs(4)
        given = {"under15": {}, "overnight": {"AA>BB": {"visits": 20}, "AA>CC": {"visits": 21}},
                 "official": {"AA>BB": {"kind": "overnight", "overnight": 30, "all_visitors": 70},
                              "BB>AA": {"kind": "overnight", "overnight": 31, "all_visitors": None},
                              "AA>DD": {"kind": "all", "overnight": 32, "all_visitors": 80}}}
        with patch.object(BF.Inputs, "read_eurostat", return_value={"AA>BB": 10, "AA>CC": 11, "AA>DD": 12}):
            inp.read_counts(given)
        np.testing.assert_allclose(inp.night[A, 1:], [30, 21, 12])
        self.assertEqual([BF.SOURCES[inp.night_src[A, k]] for k in (B, C, D)], ["official", "survey", "eurostat"])
        np.testing.assert_allclose((inp.cap[A, B], inp.cap[B, A], inp.cap[A, C]), (70, NAN, NAN))
        self.assertEqual(np.argwhere(np.isfinite(inp.visitors)).tolist(), [[A, D]])
        self.assertAlmostEqual(inp.visitors[A, D], 80)


class Level(unittest.TestCase):
    def fit(self, kept=None, floors=None, **over):
        """fit_all on four countries, 100 unit trips a pair and 180 with no border, each origin rising half its room, with
        GTMD's figure on A>B (200) and both ways between A and C (50); `kept`: the unit trips left at given numbers."""
        n = 4
        none = lambda: np.full((n, n), NAN)
        inp = SimpleNamespace(U=np.full((n, n), 100.0), nb=np.full((n, n), 180.0), multiple=np.full((n, n), 2.0),
                              land=np.zeros((n, n), bool), closed=np.zeros((n, n), bool), gtmd=none(), night=none(),
                              night_src=np.full((n, n), BF.SRC["survey"]), cap=none(), visitors=none(), similar=none(),
                              air=np.zeros((n, n)), hand=none(), share=np.full(n, 0.5))
        inp.land[A, C] = inp.land[C, A] = True
        inp.gtmd[A, B], inp.gtmd[A, C], inp.gtmd[C, A] = 200.0, 50.0, 50.0
        for k, given in over.items():
            for q, v in given.items():
                getattr(inp, k)[q] = v
        inp.kept = kept or (lambda number: inp.U)
        with (patch.object(BF, "survey_trips", return_value=[]), patch.object(BF, "SURVEY_FLOORS", floors is not None),
              patch.object(BF, "survey_floors", return_value=floors)):
            g, f, src, T, info = BF.fit_all(inp)
        return g, f, lambda *q: BF.SOURCES[src[q]], T, info

    def test_a_pair_meets_its_target_then_rises(self):
        g, f, src, T, _ = self.fit()
        self.assertEqual((src(A, B), T[A, B], f[A, B]), ("gtmd", 200.0, 2.0))
        self.assertAlmostEqual(g[A, B], BF.MULTIPLIER * 2.0)                   # above no border: no lift
        self.assertAlmostEqual(g[A, C], BF.MULTIPLIER * (0.5 + 0.5 * 1.3))
        self.assertEqual((src(B, D), T[B, D]), ("none", 0.0))
        self.assertAlmostEqual(g[B, D], BF.MULTIPLIER * 0.5 * 1.8)

    def test_a_closed_border_gets_the_lift_of_a_pair_with_no_figure(self):
        g, f, src, T, _ = self.fit(hand={(A, C): 10.0}, closed={(A, C): True, (C, A): True})
        self.assertEqual((src(A, C), T[A, C], f[A, C]), ("hand", 10.0, 0.1))
        self.assertEqual((src(C, A), T[C, A], f[C, A]), ("closed", 0.0, 0.0))
        self.assertAlmostEqual(g[C, A], g[B, D])

    def test_what_is_left_of_a_pair_makes_up_for_the_zone_pairs_left_out(self):
        seen = []
        kept = lambda number: (seen.append(number), np.full((4, 4), 80.0))[1]
        g, f, _, T, info = self.fit(kept)
        self.assertAlmostEqual(seen[0][A, C], 0.5 + 0.5 * 1.3)                 # the last step isn't in what is left out
        self.assertAlmostEqual(f[A, C] * 80, 50)
        self.assertAlmostEqual(g[A, C] * 80, BF.MULTIPLIER * (50 + 0.5 * 130))

    def test_a_pair_with_no_trips_to_fit_on_counts_as_far(self):
        g, _, src, T, _ = self.fit(U={(A, B): 0.0}, nb={(A, B): 0.0})
        self.assertEqual((src(A, B), T[A, B]), ("none", 0.0))
        self.assertAlmostEqual(g[A, B], BF.MULTIPLIER * 0.5)

    def test_nothing_comes_after_the_multiplier(self):
        """Closed pairs, a hand figure, floors and zone pairs left out: another multiplier scales every number alike."""
        floors = np.zeros((4, 4))
        floors[A, D] = floors[D, A] = 5.0
        fit = lambda: self.fit(lambda number: np.where(number > 1, 100.0, 90.0), floors, hand={(A, C): 10.0},
                               closed={(A, C): True, (C, A): True, (B, D): True})
        g, _, src, *_ = fit()
        self.assertEqual([src(*q) for q in ((A, D), (A, C), (C, A))], ["survey-pair", "hand", "closed"])
        self.assertAlmostEqual(g[A, D], BF.MULTIPLIER * 5.0)
        with patch.object(BF, "MULTIPLIER", 3 * BF.MULTIPLIER):
            np.testing.assert_allclose(fit()[0], 3 * g, rtol=1e-12)

    def test_the_lift_share_by_income(self):
        np.testing.assert_allclose(BF.lift_share(np.array([1.0, 0.25, 0.04])), BF.LIFT * np.array([1.0, 0.5, 0.2]))


if __name__ == "__main__":
    unittest.main()
