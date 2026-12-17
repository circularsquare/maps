"""T-6753: purpose_fit's rule and fit on a small made-up field. An origin's trips over every destination, home and
abroad, are its people x rate x inc^power x stay-home term (none leak), in both stay-home forms; the border factor
scales trips abroad; a fit to rows the rule made finds the falloff they were made with; shown rows weigh nothing and
each country's rows weigh the same; jobs fall back to people outside packs country by country; a cell's visitors are
the larger figure, never a sum. T-6754: the bent curve's slope is the near one to 300 km and the far one from 700 km,
moving smoothly between, and a fit finds it; a folded purpose's rows are its parts' summed band by band."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import h3
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import market_zones as MZ  # noqa: E402
import purpose_fit as PF  # noqa: E402
import world_field as W  # noqa: E402


def line_field():
    """r5 cells within two rings of points every 1.5 degrees along the equator (0 to 15 E, about 1,700 km), 10,000
    people each; west of 7.5 E is "US", east "FR"."""
    cells = set()
    for k in range(11):
        cells |= set(h3.grid_disk(h3.latlng_to_cell(0.0, 1.5 * k, 5), 2))
    cells = sorted(cells)
    ll = np.array([h3.cell_to_latlng(c) for c in cells])
    n = len(cells)
    country = (ll[:, 1] > 7.5).astype(np.int64)
    r5 = W.Level(5, np.array([h3.str_to_int(c) for c in cells], np.uint64), ll[:, 1].copy(), ll[:, 0].copy(),
                 np.full(n, 1e4), np.where(country == 0, 5e4, 3e4), country, np.zeros(n, np.int64))
    r4 = W._coarsen(r5, 4)
    r3 = W._coarsen(r4, 3)
    wf = SimpleNamespace(r5=r5, r4=r4, r3=r3, countries=[{"iso2": "US"}, {"iso2": "FR"}])
    return MZ.Field(wf=wf, ex=np.zeros(n))


def hist(F):
    n = len(F.wf.r5.pop)
    draws = {"people": F.wf.r5.pop, "jobs": 0.5 * F.wf.r5.pop, "visitors": np.linspace(0, 100, n)}
    return PF.Hist(F, draws, ("US", "FR"), log=lambda s: None)


def with_floor(F, floor):
    """F with every border pair's floor at `floor` and no general border factor."""
    g = copy.copy(F)
    g.floor = np.full_like(F.floor, floor)
    g.rule = {**F.rule, "border": 0.0}
    return g


class Rule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.F = line_field()
        cls.h = hist(cls.F)

    def test_every_trip_lands_somewhere_home_or_abroad(self):
        h = self.h
        self.assertGreater(h.abroad["people"].sum(), 0)
        for form, x in (("saturating", {"a": 1.2, "log10_L": 2.5, "log10_stay": -0.3}),
                        ("power", {"a": 1.2, "log10_L": 2.5, "k": 0.6})):
            pred, kept, abroad = PF.predict(h, "social", "cutoff", form, x, rate=0.02)
            reach = (h.home["people"] + h.abroad["people"]) @ PF.curve("cutoff", x, PF.CENTRES, h.on)
            typical = np.exp(h.pop @ np.log(reach) / h.pop.sum())
            s = reach / (reach + 10 ** x["log10_stay"] * typical) if form == "saturating" else (reach / typical) ** x["k"]
            for c in ("US", "FR"):
                m = h.code == c
                want = h.pop[m] @ (0.02 * h.inc[m] ** PF.INCOME_POWER["social"] * s[m]) / h.pop[m].sum()
                self.assertGreater(abroad[c], 0)
                self.assertAlmostEqual((pred[c].sum() + abroad[c]) / want, 1.0, places=9)
                self.assertAlmostEqual(kept[c], float(h.pop[m] @ s[m] / h.pop[m].sum()), places=9)

    def test_the_border_factor_scales_trips_abroad(self):
        a, b = hist(with_floor(self.F, 0.3)), hist(with_floor(self.F, 0.6))
        np.testing.assert_allclose(b.abroad["people"], 2 * a.abroad["people"])
        np.testing.assert_allclose(b.home["people"], a.home["people"])

    def test_the_fit_finds_the_falloff_its_rows_were_made_with(self):
        h = self.h
        x = {"log10_L": 2.4, "k": 0.3}
        pred = PF.predict(h, "outings", "exp", "power", x, rate=0.05)[0]
        rows = [{"id": f"t-{a}", "source": "t", "country": "US", "scope": "domestic", "modes": "all", "purpose": "outings",
                 "band": [a, b], "value": float(v), "bound": "within"} for (a, b), v in zip(PF.BANDS, pred["US"]) if v > 0]
        data = {"targets": [], "by_purpose": rows}
        r = PF.fit(h, "outings", "exp", "power", PF.purpose_rows("outings", countries=("US",), data=data))
        self.assertLess(r["rms"], 1e-3)
        self.assertAlmostEqual(r["falloff"], PF.falloff("exp", x), places=2)


    def test_the_fit_finds_the_bent_curve_its_rows_were_made_with(self):
        h = self.h
        x = {"a_far": 0.8, "a_gap": 1.2, "log10_stay": -0.5}
        pred = PF.predict(h, "social", "bent", "saturating", x, rate=0.05)[0]
        rows = [{"id": f"t-{a}", "source": "t", "country": c, "scope": "domestic", "modes": "all", "purpose": "social",
                 "band": [a, b], "value": float(v), "bound": "within"} for c in ("US", "FR") for (a, b), v in zip(PF.BANDS, pred[c]) if v > 0]
        r = PF.fit(h, "social", "bent", "saturating", PF.purpose_rows("social", countries=("US", "FR"), data={"targets": [], "by_purpose": rows}))
        self.assertLess(r["rms"], 1e-3)
        self.assertAlmostEqual(r["falloff"], PF.falloff("bent", x), places=2)


class Bent(unittest.TestCase):
    def test_its_log_slope_is_the_near_one_to_300_km_the_far_one_from_700_and_smooth_between(self):
        x = {"a_far": 0.7, "a_gap": 1.5}
        km = np.geomspace(60, 5000, 4001)
        slope = -np.gradient(np.log(PF.curve("bent", x, km, on=(0.0, 1e-9))), np.log(km))
        np.testing.assert_allclose(slope[km < 290], 2.2, atol=1e-6)
        np.testing.assert_allclose(slope[km > 720], 0.7, atol=1e-6)
        # flattening all the way, never a step: each step of the slope is as small as the grid's
        self.assertTrue(np.all(np.diff(slope) <= 1e-9))
        self.assertLess(np.abs(np.diff(slope)).max(), 0.01)


class Rows(unittest.TestCase):
    def test_a_folded_purpose_sums_its_parts_band_by_band(self):
        row = lambda p, a, b, v, n: {"id": f"us-t-{p}-{a}", "source": "t", "country": "US", "scope": "domestic", "modes": "all",
                                     "purpose": p, "band": [a, b], "value": v, "bound": "floor", "steps": f"{n:,} sample trips"}
        data = {"targets": [], "by_purpose": [row("social", 100, 150, 0.004, 1000), row("business", 100, 150, 0.001, 300),
                                              row("social", 150, 200, 0.002, 600)]}
        rs = PF.survey_rows("US", "social+business", data=data)
        # a band business lacks is left out, not counted as social alone
        self.assertEqual([r["band"] for r in rs], [[100, 150]])
        self.assertAlmostEqual(rs[0]["value"], 0.005)
        self.assertAlmostEqual(PF.sample_noise(rs[0]), 1 / 1300 ** 0.5)


    def test_shown_rows_weigh_nothing_and_countries_weigh_the_same(self):
        row = lambda c, a, b: {"id": f"{c}-{a}", "source": "t", "country": c, "scope": "domestic", "modes": "all",
                               "purpose": "outings", "band": [a, b], "value": 1e-3, "bound": "floor"}
        data = {"targets": [], "by_purpose": [row("US", 50, 100), row("US", 100, 150), row("US", 150, 200), row("US", 200, 300),
                                              row("US", 300, 500), row("FR", 100, 300)]}
        w = {r[5]: r[3] for r in PF.purpose_rows("outings", countries=("US", "FR"), data=data)}
        # under FROM_KM and the US's outings past 300 km are shown; the US's three fitted rows weigh as FR's one
        self.assertEqual((w["US-50"], w["US-300"]), (0.0, 0.0))
        self.assertAlmostEqual(w["US-100"] * 3, w["FR-100"])
        self.assertAlmostEqual(sum(w.values()), 4.0)
        w = {r[5]: r[3] for r in PF.purpose_rows("outings", countries=("US", "FR"), data=data, weigh="rows")}
        self.assertEqual((w["US-100"], w["FR-100"]), (1.0, 1.0))


class Draws(unittest.TestCase):
    def test_people_no_pack_holds_count_as_jobs_country_by_country(self):
        wf = SimpleNamespace(r5=SimpleNamespace(pop=np.array([100.0, 100.0, 50.0]), country=np.array([0, 0, 1])),
                             countries=[{}, {}])
        # country 0: its packs hold 160 people (120 in a cell the field gives 100) and 60 jobs, so 200 - 160 = 40
        # people outside packs, placed where the field has more people than the packs; country 1 has no pack: the
        # world's 60 / 160
        jobs = PF.jobs_r5(wf, np.array([120.0, 40.0, 0.0]), np.array([50.0, 10.0, 0.0]))
        np.testing.assert_allclose(jobs, [50.0, 10.0 + 40 * 60 / 160, 50 * 60 / 160])

    def test_a_cell_keeps_its_larger_visitor_figure(self):
        cells = [h3.latlng_to_cell(0.0, 0.0, 5), h3.latlng_to_cell(0.0, 1.0, 5)]
        ll = np.array([h3.cell_to_latlng(c) for c in cells])
        wf = SimpleNamespace(r5=SimpleNamespace(h=np.array([h3.str_to_int(c) for c in cells], np.uint64), pop=np.array([1000.0, 2000.0])))
        att = [[ll[0, 1], ll[0, 0], 365 * 50.0], [ll[1, 1], ll[1, 0], 365 * 300.0]]
        towns = [{"lon": ll[0, 1], "lat": ll[0, 0], "visitors": 365 * 200.0}]
        # the resort's own population is not the median's denominator: its cell's people are
        resorts = [{"lon": ll[1, 1], "lat": ll[1, 0], "pop": 1000.0}]
        vis, per = PF.visitors_r5(wf, att, towns, resorts)
        self.assertAlmostEqual(per, 0.2)
        np.testing.assert_allclose(vis, [200.0, 400.0])


if __name__ == "__main__":
    unittest.main()
