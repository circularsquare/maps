"""T-6845: border_fit's rules on four countries: the order they apply in, a land border's target, the default from
both ends, and the lift toward no border applied after the fit, a closed border taking CLOSED of its open trips."""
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


class Rules(unittest.TestCase):
    def test_r5_recovers_only_missing_destinations(self):
        field = tiny_field()
        fine = field.wf.r5
        fine.lon, fine.lat, fine.country = np.array([30.0]), np.array([5.0]), np.array([B])
        for weights in (field.a, field.tb, field.inc):
            weights[0] = weights[2][1:2]
        m = SimpleNamespace(lon=[0], lat=[0], inc=[0.5], g=[1], t=[1], day=1)
        Ug, Ut = np.zeros((2, 2)), np.zeros((2, 2))
        BF.fill_missing_units(field, m, np.array([A]), Ug, Ut)
        self.assertGreater(Ug[A, B], 0)
        self.assertGreater(Ut[A, B], 0)
        before = (Ug.copy(), Ut.copy())
        BF.fill_missing_units(field, m, np.array([A]), Ug, Ut)
        np.testing.assert_array_equal((Ug, Ut), before)

    def test_absent_destination_keeps_default_and_far_lift(self):
        U = case()["U"]
        U[:, C] = 0
        f, src, T, _ = run(U=U)
        self.assertEqual((src[A][C], f[A, C]), ("default", 2.0))
        self.assertTrue(np.isnan(T[A, C]))
        room = BF.lift_room(f, U, U, np.ones(4), np.full(4, 3.0))
        self.assertEqual(BF.at_level(f, room, 0.5)[A, C], 2.5)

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
                              pp=np.ones(4), today_abroad=lambda: 0)
        with patch.object(BF, "survey_trips", return_value=[]):
            _, f, src, T, info = BF.fit_all(inp)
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
        rises lambda of its way there, a pair already above stays, a closed one gets CLOSED of what it would open."""
        args = case(**with_cell("closed", (D, C), True))
        f, _, _, _ = BF.rules(**args)
        n = len(f)
        Ug, Ut = args["U"] * 0.6, args["U"] * 0.4
        room = BF.lift_room(f, Ug, Ut, np.ones(n), np.full(n, 3.0))
        self.assertAlmostEqual(room[B, A], 1.3)   # 0.5 real
        self.assertAlmostEqual(room[D, C], 0.8)   # 1 open, the default
        self.assertEqual((room[A, B], room[A, A]), (0.0, 0.0))   # 2 is above 1.8; home
        f, room = BF.closed_share(f, room, args["closed"])
        total = (f * args["U"]).sum() + 0.5 * (room * args["U"]).sum()
        lam = BF.fit_lambda(f, room, args["U"], total)
        self.assertAlmostEqual(lam, 0.5)
        g = BF.at_level(f, room, lam)
        self.assertAlmostEqual(g[B, A], 0.5 + 0.5 * 1.3)
        self.assertAlmostEqual(g[D, C], BF.CLOSED * (1.0 + 0.5 * 0.8))
        self.assertEqual(g[A, B], f[A, B])
        floors = np.zeros_like(f)
        floors[A, B] = 100.0
        self.assertEqual(BF.at_level(f, room, lam, floors)[A, B], 100.0)


if __name__ == "__main__":
    unittest.main()
