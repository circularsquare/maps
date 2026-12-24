"""T-6845: border_fit's unit legs on a small field, and its rules on four countries: the order they apply in, a land
border's target, the default from both ends, and the lift toward no border and the multiplier applied after the fit, a
closed border taking CLOSED of its open trips."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import border_fit as BF  # noqa: E402
from test_country_parts import tiny_field  # noqa: E402

A, B, C, D = range(4)   # A and C share a land border; B and D are far from everyone
NAN = np.nan


def case(**over):
    """Equal unit legs (100) on every pair, so medians are plain ones. GTMD: A>B 200, B>A 50, B>D 400, D>B 100, so the
    origins' medians are A 2, B 0.5, D 1 and the world's 1; inbound medians A 0.5, B 1, D 4. On the land border GTMD
    A>C 100 and C>A 50, overnight A>C 30 with A's home ratio 2: 60, under GTMD, so the land share is 0.6."""
    n = 4
    U = np.full((n, n), 100.0)
    np.fill_diagonal(U, 0.0)
    land = np.zeros((n, n), bool)
    land[A, C] = land[C, A] = True
    gtmd = np.full((n, n), NAN)
    for (a, b), x in {(A, B): 200, (B, A): 50, (B, D): 400, (D, B): 100, (A, C): 100, (C, A): 50}.items():
        gtmd[a, b] = x
    overnight = np.full((n, n), NAN)
    overnight[A, C] = 30.0
    args = dict(U=U, land=land, closed=np.zeros((n, n), bool), gtmd=gtmd, crossings=np.zeros((n, n), bool),
                air=np.zeros((n, n)), overnight=overnight, overnight_src=np.full((n, n), BF.SRC["eurostat"]),
                home=np.array([2.0, NAN, NAN, NAN]), hand=np.full((n, n), NAN))
    for k, v in over.items():
        args[k] = v
    return args


def run(**over):
    f, src, T, info = BF.rules(**case(**over))
    return f, [[BF.SOURCES[x] for x in row] for row in src], T, info


def with_cell(name, cell, value):
    x = case()[name].copy()
    x[cell] = value
    return {name: x}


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
    return F


class Legs(unittest.TestCase):
    """The unit legs: a budget shared over the world as the trips' own curves share it."""

    def test_a_country_inside_anothers_coarse_cell_keeps_its_trips(self):
        F = shared_cell_field()
        _, _, _, today = F.normalisers(0.0, 0.0, A, 0.5, by_country=True)
        _, wt, _, tp = F.trip_terms(0.0, 0.0, A, 0.5)
        near = F._terms([(1, np.array([0]), np.array([BF.fit.W.km(0.0, 0.0, 3.0, 0.0)]))], A, 0.5)[2][0]
        weight = F.border_weights(A, 0.5)[B]
        self.assertAlmostEqual(today[B] / (weight * near), 1)   # the coarse cell counts as A's
        self.assertGreater(tp[B], near)
        self.assertAlmostEqual(tp.sum() / wt, 1)

    def test_ground_trips_stop_where_the_far_part_takes_over(self):
        F = shared_cell_field()
        wg, _, gp, _ = F.trip_terms(0.0, 0.0, A, 0.5)
        self.assertEqual(gp[A], 0.0)         # 2,200 km away, though the sum counts it
        self.assertGreater(wg, gp.sum())
        self.assertGreater(gp[B], 0.0)

    def test_unit_legs_do_not_depend_on_the_border_weight(self):
        """The same budget under a loose and a tight border: today's legs abroad move, the unit legs don't. The far
        ones are the whole budget; the ground ones lose what the fade takes."""
        got = []
        for floor in (0.9, 0.1):
            F = shared_cell_field()
            F.floor = np.array([[1.0, floor], [floor, 1.0]])
            ng, nt = F.normalisers(0.0, 0.0, A, 0.5)
            m = SimpleNamespace(lon=[0.0], lat=[0.0], inc=[0.5], g=[30.0 / ng], t=[70.0 / nt], day=1.0)
            got.append(BF.unit_legs(F, m, np.array([A]), np.zeros((2, 2), bool), np.ones(2), np.ones(2)))
        (Ug, Ut, today, _), (Ug2, Ut2, today2, _) = got
        np.testing.assert_allclose((Ug, Ut), (Ug2, Ut2))
        self.assertAlmostEqual(Ut[A].sum(), 70.0)
        self.assertLess(Ug[A].sum(), 30.0)
        self.assertGreater(today[A, B], 1.1 * today2[A, B])

    def test_the_far_level_is_the_fits_own(self):
        np.testing.assert_array_equal(BF.far_levels(["US", "JP", "FR", "CN"], ["FR"]), [2.001, 1.833, 3.899, 1.917])


class Rules(unittest.TestCase):
    def test_absent_destination_keeps_default_and_far_lift(self):
        U = case()["U"]
        U[:, C] = 0
        f, src, T, _ = run(U=U)
        self.assertEqual((src[A][C], f[A, C]), ("default", 2.0))
        self.assertTrue(np.isnan(T[A, C]))
        room = BF.lift_room(f, U, U, np.ones(4), np.full(4, 3.0))
        self.assertAlmostEqual(BF.at_level(f, room, np.full(4, 0.5))[A, C], BF.MULTIPLIER * 2.5)

    def test_one_way_gtmd_counts_at_both_hubs(self):
        inp = BF.Inputs.__new__(BF.Inputs)
        inp.n, inp.land = 2, np.zeros((2, 2), bool)
        inp.wf = SimpleNamespace(locate=lambda lon, lat: (lon,))
        inp.popA = inp.scale = np.ones(2)
        inp.gtmd_visits = np.array([[NAN, 500 * 365], [NAN, NAN]])
        routes = {"airports": {"a": [A, 0], "b": [B, 0]}, "routes": [["a", "b", 2000 * 365 * BF.AIR_HIGH]]}
        with patch.object(BF, "found") as path:
            path.return_value.read_text.return_value = json.dumps(routes)
            air = inp.read_air()
        np.testing.assert_allclose(inp.tau, [0.5, 0.5])
        self.assertAlmostEqual(air[A, B], 500)

    def test_hand_wins_and_only_closed_direction_is_scaled(self):
        args = case(**with_cell("hand", (A, C), 10.0))
        args["closed"] = args["land"]
        inp = SimpleNamespace(**args, Ug=args["U"], Ut=np.zeros((4, 4)), kR=np.ones(4), kT=np.ones(4),
                              share=np.full(4, 0.5))
        with patch.object(BF, "survey_trips", return_value=[]):
            g, f, src, T, info = BF.fit_all(inp)
        self.assertAlmostEqual(g[C, A], BF.CLOSED * info["opened"][C, A])
        self.assertEqual((src[A, C], T[A, C], f[A, C]), (BF.SRC["hand"], 10, 0.1))
        self.assertAlmostEqual(info["room"][A, C], 0.9)
        self.assertEqual(src[C, A], BF.SRC["closed"])
        self.assertAlmostEqual(T[C, A], 30 * BF.CLOSED)
        self.assertAlmostEqual(f[C, A] * 100, T[C, A])
        self.assertAlmostEqual(info["room"][C, A], 0.7 * BF.CLOSED)

    def test_medians_and_land_share(self):
        _, _, _, info = run()
        self.assertEqual(list(info["med_o"][[A, B, D]]), [2.0, 0.5, 1.0])
        self.assertEqual(info["world"], 1.0)
        self.assertEqual(list(info["med_i"][[A, B, D]]), [0.5, 1.0, 4.0])
        self.assertAlmostEqual(info["land_share"], 0.6)

    def test_a_fitted_pair_meets_its_target(self):
        f, src, T, _ = run()
        self.assertEqual((src[A][B], f[A, B] * 100, T[A, B]), ("gtmd", 200.0, 200.0))

    def test_air_lifts_gtmd(self):
        f, src, T, _ = run(**with_cell("air", (A, B), 500.0))
        self.assertEqual((src[A][B], f[A, B] * 100, T[A, B]), ("air", 500.0, 500.0))

    def test_a_land_border(self):
        """The smaller of GTMD and overnight x the home ratio; GTMD x the land share without both."""
        f, src, T, _ = run()
        self.assertEqual((src[A][C], round(T[A, C], 6)), ("eurostat", 60.0))
        self.assertEqual((src[C][A], round(T[C, A], 6)), ("land", 30.0))       # no overnight figure
        f, src, T, _ = run(**with_cell("overnight", (C, A), 10.0))
        self.assertEqual((src[C][A], round(T[C, A], 6)), ("land", 30.0))       # C has no home ratio
        f, src, T, info = run(**with_cell("overnight", (A, C), 80.0))
        self.assertEqual((src[A][C], round(T[A, C], 6), info["land_share"]), ("gtmd", 100.0, 1.0))   # GTMD caps it

    def test_the_rules_order(self):
        """On one pair with every figure: the hand table, then the land border's target. A closed border keeps the
        factor it would have open here (the lift step takes CLOSED of it)."""
        f, src, _, _ = run(**with_cell("hand", (A, C), 10.0))
        self.assertEqual((src[A][C], round(f[A, C], 6)), ("hand", 0.1))
        f, src, _, _ = run(**with_cell("closed", (A, C), True))
        self.assertEqual((src[A][C], round(f[A, C], 6)), ("closed", 0.6))
        f, src, _, _ = run()
        self.assertEqual(src[A][C], "eurostat")

    def test_the_default_reads_both_ends(self):
        """No figure: the origin's median x the destination's inbound median over the world's, at most 1."""
        f, src, _, _ = run()
        self.assertEqual((src[D][A], f[D, A]), ("default", 0.5))   # A's inbound median 0.5 lowers D's 1
        self.assertEqual((src[D][C], f[D, C]), ("default", 1.0))   # C has none: the world's
        self.assertEqual((src[A][D], f[A, D]), ("default", 2.0))   # D's inbound 4 does not raise A's 2

    def test_the_lift_comes_after(self):
        """Ground 60 and far 40 of every pair's 100 unit legs at kR 1 and kT 3: no border is a factor of 1.8. Each pair
        rises its origin's share of the way there, a pair already above gets no lift, a closed one gets CLOSED of what
        it would open, and the multiplier comes last."""
        args = case(**with_cell("closed", (D, C), True))
        f, _, _, _ = BF.rules(**args)
        n = len(f)
        Ug, Ut = args["U"] * 0.6, args["U"] * 0.4
        room = BF.lift_room(f, Ug, Ut, np.ones(n), np.full(n, 3.0))
        self.assertAlmostEqual(room[B, A], 1.3)   # 0.5 real
        self.assertAlmostEqual(room[D, C], 0.8)   # 1 open, the default
        self.assertEqual((room[A, B], room[A, A]), (0.0, 0.0))   # 2 is above 1.8; home
        f, room = BF.closed_share(f, room, args["closed"])
        share = BF.lift_share(np.array([1.0, 0.25, 1.0, 0.04]))
        np.testing.assert_allclose(share, BF.LIFT * np.array([1.0, 0.5, 1.0, 0.2]))
        g = BF.at_level(f, room, share)
        self.assertAlmostEqual(g[B, A], BF.MULTIPLIER * (0.5 + share[B] * 1.3))
        self.assertAlmostEqual(g[D, C], BF.MULTIPLIER * BF.CLOSED * (1.0 + share[D] * 0.8))
        self.assertAlmostEqual(g[A, B], BF.MULTIPLIER * f[A, B])
        floors = np.zeros_like(f)
        floors[A, B] = 100.0
        self.assertEqual(BF.at_level(f, room, share, floors)[A, B], 100.0)


if __name__ == "__main__":
    unittest.main()
