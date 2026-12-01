"""T-5058: cities over 1M by census (not only GHSL satellite count) are planned as metros, with no 1.5M zone cap."""
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point, box

import world_plan as wp

X0, Y0 = 3_000_000.0, 4_000_000.0  # Mollweide metres
KM = 1000.0


def cell(ax, ay, bx, by):
    return box(X0 + ax * KM, Y0 + ay * KM, X0 + bx * KM, Y0 + by * KM)


def make_unit(uid, name, geom, free_pop, pts=None):
    u = wp.Unit(uid, name, "TUR", geom, [])
    if pts is None:
        c = geom.centroid
        pts = ([c.x], [c.y], [float(free_pop)])
    u.px = (np.asarray(pts[0], float), np.asarray(pts[1], float), np.asarray(pts[2], np.float32))
    u.free = float(u.px[2].sum())
    u.pop = u.free
    return u


class FakePop:
    """In-memory population grid returning fixed (x, y, p) points inside each queried geometry."""

    def __init__(self, pts, census=True):
        self.x = np.asarray([t[0] for t in pts], float)
        self.y = np.asarray([t[1] for t in pts], float)
        self.p = np.asarray([t[2] for t in pts], np.float32)
        self.census = census

    def inside(self, geom):
        m = wp.contains_xy(geom, self.x, self.y)
        return self.x[m], self.y[m], self.p[m]


class FakeFrame:
    def __init__(self, rows):
        for k in rows:
            setattr(self, k, _Col(rows[k]))
        self._n = len(next(iter(rows.values())))

    def __len__(self):
        return self._n


class _Col(list):
    def to_numpy(self):
        return np.asarray(self)


class CensusMetros(unittest.TestCase):
    def test_ucdb_metros_uses_census_pop_for_census_country(self):
        # Adana-like centre: 800k in GHSL UCDB, 1.2M by census; small-town centre: 600k GHSL, 900k census
        g_adana = cell(0, 0, 20, 20)
        g_small = cell(100, 0, 120, 20)
        fua_adana = cell(-5, -5, 25, 25)
        uc = FakeFrame({
            "ID_UC_G0": [1, 2],
            "GC_UCN_MAI_2025": ["Adana", "Smalltown"],
            "GC_POP_TOT_2025": [800_000.0, 600_000.0],
            "geometry": [g_adana, g_small],
        })
        cen = {1: g_adana.centroid, 2: g_small.centroid}
        fua = FakeFrame({"eFUA_ID": [10], "eFUA_name": ["Adana"], "Cntry_ISO": ["TUR"], "FUA_p_2015": [850_000.0]})
        pop = FakePop([(g_adana.centroid.x, g_adana.centroid.y, 1_200_000.0),
                       (g_small.centroid.x, g_small.centroid.y, 900_000.0)], census=True)

        # Without census: neither passes 1M
        out_raw, ids_raw = wp.ucdb_metros(pop, uc, cen, ["TUR", "TUR"], fua, [fua_adana], isos={"TUR"}, census=set())
        self.assertEqual(out_raw, [])
        self.assertEqual(ids_raw, set())

        # With census: Adana passes 1M, Smalltown stays out
        out_cen, ids_cen = wp.ucdb_metros(pop, uc, cen, ["TUR", "TUR"], fua, [fua_adana], isos={"TUR"}, census={"TUR"})
        self.assertEqual([m["name"] for m in out_cen], ["Adana"])
        self.assertEqual(ids_cen, {1})
        self.assertEqual(out_cen[0]["source"], {"ucdb": [1], "fua": [10]})

    def test_fua_metros_lowers_prefilter_for_census_country(self):
        g = cell(0, 0, 20, 20)
        fua = FakeFrame({"eFUA_ID": [42], "eFUA_name": ["Undercount"], "Cntry_ISO": ["RUS"], "FUA_p_2015": [400_000.0]})
        pop = FakePop([(g.centroid.x, g.centroid.y, 1_100_000.0)], census=True)

        self.assertEqual(wp.fua_metros(pop, fua, [g], {"RUS"}, census=set()), [])
        got = wp.fua_metros(pop, fua, [g], {"RUS"}, census={"RUS"})
        self.assertEqual([m["name"] for m in got], ["Undercount"])

    def test_assign_free_metros_keeps_2m_city_whole_without_cap(self):
        area = cell(0, 0, 20, 20)
        m = {"key": "uc1", "name": "Adana", "area": area, "peak": Point(X0 + 5 * KM, Y0 + 5 * KM),
             "source": {"ucdb": [1], "fua": [10]}, "alt_names": [], "region": "world"}
        # Four urban districts totaling 2.0M (> 1.5M zone cap) plus one rural district outside the area
        u1 = make_unit("sey", "Seyhan", cell(0, 0, 10, 10), 800_000)
        u2 = make_unit("yur", "Yuregir", cell(10, 0, 20, 10), 450_000)
        u3 = make_unit("cuk", "Cukurova", cell(0, 10, 10, 20), 400_000)
        u4 = make_unit("sar", "Saricam", cell(10, 10, 20, 20), 350_000)
        u5 = make_unit("cey", "Ceyhan", cell(20, 0, 35, 20), 180_000)
        all_u = [u1, u2, u3, u4, u5]

        picked = wp.assign_free_metros([m], all_u, held_geoms=[], pk={}, all_units=all_u)
        self.assertEqual(len(picked), 1)
        _, us, total = picked[0]
        self.assertEqual({u.id for u in us}, {"sey", "yur", "cuk", "sar"})
        self.assertAlmostEqual(total, 2_000_000.0)

        # When the peak lies inside a held unit (already a metro or shipped zone without --replan), skip it
        skipped = wp.assign_free_metros([m], [u2, u3, u4, u5], held_geoms=[u1.geom], pk={}, all_units=all_u)
        self.assertEqual(skipped, [])

    def test_assign_free_metros_skips_under_1m(self):
        area = cell(0, 0, 20, 20)
        m = {"key": "uc2", "name": "Midtown", "area": area, "peak": Point(X0 + 5 * KM, Y0 + 5 * KM),
             "source": {"ucdb": [2], "fua": [20]}, "alt_names": [], "region": "world"}
        u1 = make_unit("a", "A", cell(0, 0, 10, 10), 600_000)
        u2 = make_unit("b", "B", cell(10, 0, 20, 10), 300_000)
        self.assertEqual(wp.assign_free_metros([m], [u1, u2], held_geoms=[], pk={}, all_units=[u1, u2]), [])

    def test_census_isos_includes_wrapper_modules_and_excludes_india(self):
        # T-5053 / T-5058: turkey wraps admin_totals.hook("TR") in plan_hooks; india returns {}
        fake_a2 = {"TUR": "TR", "IND": "IN", "IDN": "ID", "RUS": "RU", "FRA": "FR"}
        with patch("plan_sources.iso2s", return_value=fake_a2):
            got = wp.census_isos()
        self.assertEqual(got.get("TUR"), "TR")
        self.assertEqual(got.get("IDN"), "ID")
        self.assertEqual(got.get("RUS"), "RU")
        self.assertNotIn("IND", got)
        self.assertNotIn("FRA", got)


if __name__ == "__main__":
    unittest.main()
