"""T-7495: a guest country's published people and jobs lie on its own land, and its host's cells get what they would
get without it."""
import json
import os
import tempfile
import unittest
from unittest import mock

import h3
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box, mapping

import build_city as b
import enrich_airports as air
import england
import geofabrik
import guests
import osm_units as ou
import plan_config
import plan_sources
import tier0

HOST, GUEST = box(7.30, 43.70, 7.40, 43.80), box(7.40, 43.70, 7.44, 43.80)
TABLE = {"GGG": {"country": "Guestland", "people": {"North": 3000.0, "South": 1000.0}, "jobs": 6000.0, "source": "s", "url": "u"}}
UNITS = [("n", "North", box(7.40, 43.75, 7.44, 43.80), "x"), ("s", "South", box(7.40, 43.70, 7.44, 43.75), "x")]
AIRPORT = {"ident": "GGAP", "iata": "GAP", "name": "Guest airport", "lat": 43.72, "lon": 7.403}


def signals(geom, seed):
    """Made-up signals of the res-9 cells centred in geom."""
    cells = np.array(sorted(h3.str_to_int(c) for c in h3.geo_to_cells(geom, 9)), np.uint64)
    ll = np.array([h3.cell_to_latlng(h3.int_to_str(int(c))) for c in cells])
    r = np.random.default_rng(seed)
    pop = r.uniform(1, 100, len(cells))
    out = {"h3": cells, "lat": ll[:, 0], "lon": ll[:, 1], "pop": pop, "pop_ghsl": pop.copy(),
           "nres_v": r.uniform(0, 5e4, len(cells)), "nres_s": r.uniform(1e3, 5e3, len(cells))}
    return {**out, **{"osm_" + k: r.uniform(0, 5, len(cells)) for k in ("errand", "leisure", "job", "land")}}


class Base(unittest.TestCase):
    def setUp(self):
        self.host_sig, guest = signals(HOST, 1), signals(GUEST, 2)
        # the guest holds the biggest place and most of the volume, so any shared sum would move the host's shares
        guest["osm_job"][0] = 1e5
        guest["nres_v"] *= 50
        both = {k: np.concatenate([self.host_sig[k], guest[k]]) for k in guest}
        order = np.argsort(both["h3"])
        self.sig = {k: v[order] for k, v in both.items()}
        w0 = sum(self.host_sig["osm_" + k].sum() for k in ("errand", "leisure", "job", "land"))
        for s in (self.host_sig, self.sig):
            s["osm_w0"], s["osm_wcap"] = np.float64(w0), np.float64(w0)
        for p in (mock.patch.object(guests, "table", lambda: TABLE), mock.patch.object(ou, "plan_units", lambda row, src: UNITS),
                  mock.patch.object(tier0, "worldbank", lambda iso: (0.5, 0.2, 2024)),
                  mock.patch.object(tier0, "raw", lambda *a: os.path.join("no", "such", "file")),
                  mock.patch.object(air, "airports_in", lambda boundary, city: [dict(AIRPORT)]),
                  mock.patch.object(air, "airport_counts", lambda cfg, aps: {a["ident"]: (1e6, 2025, "test") for a in aps}),
                  mock.patch.object(air, "staff_of", lambda ap, n: (5e3, "test"))):
            p.start()
            self.addCleanup(p.stop)
        self.row = {"id": "hst", "units": {"HHH": ["h"], "GGG": ["n", "s"]}}

    def guests(self):
        return guests.of(self.row, {})

    def module_file(self, geom):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "own.geojson")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": mapping(geom)}]}, f)
        return path

    def run_both(self, **cfg):
        """(guest mask, with-guest people and jobs, host-alone people and jobs)."""
        base = {"iso2": "HH", **cfg}
        pop, jobs, *_ = tier0.people_and_jobs("hst", {**base, "guests": self.guests()}, None, dict(self.sig))
        # alone, the guest's airport is outside the outline
        with mock.patch.object(air, "airports_in", lambda boundary, city: []):
            pop0, jobs0, *_ = tier0.people_and_jobs("hst", base, None, dict(self.host_sig))
        return ~np.isin(self.sig["h3"], self.host_sig["h3"]), (pop, jobs), (pop0, jobs0)

    def check(self, **cfg):
        g, (pop, jobs), (pop0, jobs0) = self.run_both(**cfg)
        self.assertAlmostEqual(pop[g].sum(), 4000, places=6)
        self.assertAlmostEqual(jobs[g].sum(), 6000, places=6)
        north = g & (self.sig["lat"] > 43.75)
        self.assertAlmostEqual(pop[north].sum(), 3000, places=6)
        np.testing.assert_array_equal(pop[~g], pop0)
        np.testing.assert_array_equal(jobs[~g], jobs0)


class PeopleAndJobs(Base):
    def test_no_module(self):
        self.check()

    def test_module_hooks(self):
        units = [("H", HOST)]
        self.check(
            population=lambda city, bd, sig: (england.spread_totals(sig["lat"], sig["lon"], units, {"H": 5e4}, sig["pop_ghsl"]), "census"),
            jobs=lambda city, bd, sig, w: (england.spread_totals(sig["lat"], sig["lon"], units, {"H": 2e4}, w), "register"))

    def test_guest_airport_near_host_cells_takes_no_host_jobs(self):
        near = air.metres(AIRPORT["lat"], AIRPORT["lon"], self.host_sig["lat"], self.host_sig["lon"]) <= air.STAFF_RADIUS_M
        self.assertTrue(near.any())
        cfg = {"guests": self.guests()}
        jobs = np.full(len(self.host_sig["h3"]), 10.0)
        got, line = air.airport_staff("hst", cfg, None, self.host_sig, jobs)
        np.testing.assert_array_equal(got, jobs)
        self.assertEqual(line, "")
        moved, _ = air.airport_staff("hst", {}, None, self.host_sig, jobs)  # what the filter keeps from happening
        self.assertGreater(np.abs(moved - jobs).max(), 1)

    def test_cell_in_both_outlines_stays_the_hosts(self):
        held = self.guests()
        held.module_outline = lambda: self.module_file(box(7.30, 43.70, 7.41, 43.80))
        at = held.unit_at(np.array([43.76, 43.76, 43.72, 43.76]), np.array([7.405, 7.42, 7.42, 7.35]))
        self.assertEqual(at.tolist(), [-1, 0, 1, -1])

    def test_units_must_be_the_tables(self):
        with mock.patch.object(ou, "plan_units", lambda row, src: UNITS[:1]), self.assertRaises(SystemExit):
            self.guests().units


class Signals(Base):
    def test_place_cap_and_people_scale_are_the_hosts(self):
        """`signals` with and without the guest in the outline gives the host's cells the same people and places."""
        def run(boundary, cfg, sig):
            grid = {k: dict(zip(sig["h3"].tolist(), sig[k])) for k in ("nres_v", "nres_s", "pop_ghsl")}
            people = {c: v * (3 if lon > 7.40 else 1.2) for (c, v), lon in zip(grid["pop_ghsl"].items(), sig["lon"])}
            grids = iter([grid["nres_v"], [people, grid["pop_ghsl"], grid["pop_ghsl"]], grid["nres_s"]])
            places = pd.DataFrame([("job", la, lo, w, f"p{i}", "") for i, (la, lo, w) in
                                   enumerate(zip(sig["lat"], sig["lon"], sig["osm_job"]))],
                                  columns=["kind", "lat", "lon", "w", "ref", "name"])
            import canada
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(b, "WORK", tmp), \
                    mock.patch.object(tier0, "land_function", lambda m: None), \
                    mock.patch.object(tier0, "ghsl_window", lambda *a, **k: (np.zeros((1, 1), np.float32), 0, 0)), \
                    mock.patch.object(tier0, "bounded_population", lambda p, r: p), \
                    mock.patch.object(tier0, "grid_to_cells", lambda *a, **k: next(grids)), \
                    mock.patch.object(tier0, "sea_test", lambda bb: lambda lon, lat: np.zeros(len(lon), bool)), \
                    mock.patch.object(canada, "osm_places", lambda *a, **k: places):
                return tier0.signals("hst", {"origin": (7.3, 43.7), "extract": "x", **cfg}, boundary, None)
        self.host_sig["osm_job"][0] = 1e3  # over the cap, so the cap's own total shows
        self.sig["osm_job"][self.sig["h3"] == self.host_sig["h3"][0]] = 1e3
        got = run(box(7.30, 43.70, 7.44, 43.80), {"guests": self.guests()}, self.sig)
        want = run(HOST, {}, self.host_sig)
        host = np.isin(got["h3"], want["h3"])
        self.assertLess(want["osm_job"].max(), 1e3)
        np.testing.assert_allclose(got["pop"][host], want["pop"], rtol=1e-12)
        np.testing.assert_array_equal(got["osm_job"][host], want["osm_job"])
        self.assertEqual((got["osm_w0"], got["osm_wcap"]), (want["osm_w0"], want["osm_wcap"]))


class PackTotals(Base):
    def test_totals_and_commuters_count_the_guest(self):
        seen = {}
        cfg = {"iso2": "HH", "guests": self.guests(), "origin": (7.3, 43.7), "boundary_file": "x.geojson", "wfh": 0.1}
        with mock.patch.object(b, "CITIES", {"hst": cfg}), mock.patch.object(tier0, "build_boundary", lambda c, k: None), \
                mock.patch.object(tier0, "build_water", lambda k, bd: (None, {})), \
                mock.patch.object(tier0, "signals", lambda *a: dict(self.sig)), \
                mock.patch.object(tier0.os, "makedirs", lambda *a, **k: None), \
                mock.patch.object(tier0, "choose_curve", lambda *a: None), mock.patch.object(tier0, "finish", lambda *a: None), \
                mock.patch.object(b, "write_cells", lambda city, c, cells, totals, sources, *a: seen.update(
                    cells=cells, totals=totals, sources=sources)):
            tier0.main("hst")
        P = self.host_sig["pop"].sum() + 4000
        J = self.host_sig["pop"].sum() * 0.5 + 6000
        self.assertEqual(seen["totals"]["pop"], round(P))
        self.assertEqual(seen["totals"]["jobs"], round(J))
        self.assertEqual(seen["totals"]["commute_work"], round(0.9 * J))
        self.assertEqual(seen["totals"]["commute_home"], round(0.9 * J))
        self.assertIn("people and jobs of Guestland", [s["what"] for s in seen["sources"]])


class Outlines(Base):
    def test_units_are_as_drawn(self):
        """No Natural Earth land is added around a guest unit, as gb_units would."""
        fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"shapeID": "m", "shapeName": "M"},
                                                         "geometry": mapping(box(7.41, 43.73, 7.43, 43.75))}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = plan_sources.Path(tmp) / "MCO_ADM1.geojson"
            path.write_text(json.dumps(fc), encoding="utf-8")
            with mock.patch.object(plan_sources, "fetch", lambda *a, **k: path), \
                    mock.patch.object(plan_sources, "ne_cached", side_effect=lambda: ([("MCO", plan_sources.to_moll(box(7.3, 43.6, 7.5, 43.9)))],
                                                                                      shapely.STRtree([plan_sources.to_moll(box(7.3, 43.6, 7.5, 43.9))]))), \
                    mock.patch.object(plan_sources, "fill_gaps", side_effect=AssertionError("a guest's gaps were filled")):
                [(uid, name, g)] = ou._country_units("MCO", {"MCO": {"kind": ou.AS_DRAWN, "urls": {"ADM1": "u"}}})
        self.assertEqual((uid, name), ("m", "M"))
        self.assertAlmostEqual(plan_sources.to_ll(g).symmetric_difference(box(7.41, 43.73, 7.43, 43.75)).area, 0, places=9)

    def test_module_outline_takes_the_guest_and_fills_the_gaps_between_them(self):
        own_hole, gap, pack = box(7.33, 43.74, 7.34, 43.75), box(7.399, 43.74, 7.40, 43.76), box(7.43, 43.70, 7.50, 43.80)
        pack_gap = box(7.399, 43.77, 7.40, 43.78)  # another pack's land between the two
        own = shapely.difference(box(7.30, 43.70, 7.40, 43.80), shapely.union_all([own_hole, gap, pack_gap]))
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "packs"))
            with open(os.path.join(tmp, "packs", "nbr.boundary.geojson"), "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": {}, "geometry": mapping(shapely.union_all([pack, pack_gap]))}]}, f)
            with mock.patch.object(b, "WORK", tmp), mock.patch.object(ou, "PACKS", os.path.join(tmp, "packs")), \
                    mock.patch.object(ou, "BOXES", os.path.join(tmp, "boxes.json")), \
                    mock.patch.object(ou, "sea_union", lambda bounds, lat0: box(7.0, 43.0, 8.0, 43.71)), \
                    mock.patch.object(plan_config, "country_hooks", lambda row: {"boundary_file": lambda: self.module_file(own)}):
                cfg = plan_config.with_country_keys({"plan_row": self.row, "guests": self.guests(), "latin_names": None})
                with open(cfg["boundary_file"](), encoding="utf-8") as f:
                    got = shapely.geometry.shape(json.load(f)["features"][0]["geometry"])
        want = shapely.union_all([own, gap, box(7.40, 43.71, 7.43, 43.80)])
        self.assertAlmostEqual(got.symmetric_difference(want).area, 0, places=12)


class Table(unittest.TestCase):
    def test_rows_without_a_guest_are_untouched(self):
        self.assertIsNone(guests.of({"id": "lom", "units": {"TGO": ["a"], "GHA": ["b"]}}, {}))
        rows, sources = plan_config.load()
        for r in rows:
            if r["id"] in ("lom", "ndj"):
                self.assertNotIn("guests", plan_config.global_config(r, sources))

    def test_shipped_table(self):
        t = guests.table()
        self.assertEqual({c: (sum(v["people"].values()), v["jobs"]) for c, v in t.items()},
                         {"MCO": (38857, 65117), "LIE": (41237, 43441), "GIB": (37936, 31634), "SMR": (34172, 24467), "AND": (89058, 49409)})
        self.assertTrue(all(v["source"] and v["url"].startswith("https://") for v in t.values()))

    def test_extract_hosted_elsewhere(self):
        with mock.patch.object(geofabrik, "_memo", {}), mock.patch.object(geofabrik, "_head", lambda u: (200, u)):
            self.assertEqual(geofabrik.url("europe/san-marino"),
                             "https://download.openstreetmap.fr/extracts/europe/san_marino-latest.osm.pbf")


if __name__ == "__main__":
    unittest.main()
