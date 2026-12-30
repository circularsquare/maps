"""docs/country-data.md "Jobs" and docs/world-run.md, the joint solve."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

import h3
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools"), str(HERE.parent / "checks")]

import enrich_airports as air  # noqa: E402
import market_drives  # noqa: E402
import merge_cells  # noqa: E402
import pack_gate  # noqa: E402
import packio  # noqa: E402
import read_pack  # noqa: E402
import testroot  # noqa: E402
import tier0  # noqa: E402


def signals():
    return dict(lat=np.zeros(2), lon=np.array([0., 0.1]), pop=np.array([9000., 1000.]),
                nres_v=np.array([100., 100.]), nres_s=np.ones(2) * 10,
                osm_job=np.ones(2), osm_land=np.zeros(2), osm_errand=np.zeros(2), osm_leisure=np.zeros(2))


class Density(unittest.TestCase):
    def test_tainan_pack_cell_outside_simplified_outline(self):
        edge = "894bb1b6217ffff"
        lat, lon = h3.cell_to_latlng(edge)
        boundary = shapely.box(lon + .0002, lat - .01, lon + .02, lat + .01)
        outside = h3.str_to_int(edge)
        inside = h3.str_to_int(h3.latlng_to_cell(lat, lon + .01, 9))
        neighbor = h3.str_to_int(h3.latlng_to_cell(lat, lon - .003, 9))
        grid = {inside: 1., outside: 2., neighbor: 3.}

        def dry(x, y):
            return np.zeros(len(x), bool)

        cells, _, _ = tier0.gather_cells(list(grid), boundary, [grid], dry)
        np.testing.assert_array_equal(cells, [inside])
        own = np.array([inside, outside], np.uint64)
        cells, _, (values,) = tier0.gather_cells(list(grid), boundary, [grid], dry, own=own)
        self.assertEqual(dict(zip(cells, values)), {inside: 1., outside: 2.})

    def test_lethbridge_west_edge(self):
        cell = h3.str_to_int("8912c46052bffff")
        sites = np.array([[-306040.66040888, 280692.09979766]])
        header = dict(zones=1, gravity=dict(grid_origin_m=[-306040.65625, -76439.6015625], zone_m=2000))
        a = dict(h3=[cell], zone=[0], zone_gx=[0], zone_gy=[178])
        np.testing.assert_array_equal(tier0.signal_targets(header, a, a, sites, sites.astype(np.float32)), [0])

    def test_equal_places_keep_their_combined_share_after_the_place_cap(self):
        s = signals()
        s["osm_w0"] = 4
        _, osm, _ = tier0.job_shares(s, tier0.JOB_BLEND, capped=True, total=1000)
        self.assertGreater(osm[0], osm[1])
        self.assertAlmostEqual(osm.sum(), 0.25)
        s["pop"][:] = 5000
        _, osm, _ = tier0.job_shares(s, tier0.JOB_BLEND, capped=True, total=1000)
        np.testing.assert_allclose(osm, [0.125, 0.125])

    def test_cell_cap(self):
        n, o, p = tier0.job_shares(signals(), tier0.JOB_BLEND, capped=True, total=100000)
        np.testing.assert_allclose((n + o) * 100000, tier0.cell_job_cap(100000))
        self.assertAlmostEqual((n + o + p).sum(), 1)

    def test_published(self):
        s = signals()
        parts = dict(nres=tier0.nres_signal(s), osm=s["osm_job"], pop=s["pop"])
        old = 9876 * sum(v * parts[k] / parts[k].sum() for k, v in tier0.JOB_BLEND.items())
        self.assertEqual(tier0.jobs_from(s, 9876).tobytes(), old.tobytes())


class Rewrite(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.stem = str(self.root / "abc")
        Path(self.stem + ".bin").touch()
        parent = h3.latlng_to_cell(0, 0, 8)
        self.parent = h3.str_to_int(parent)
        self.header = dict(format=1, cells=3, zones=3, arrays=[], h3_res=9, city="abc",
                           origin=dict(lat=0, lon=0), merged=dict(cells=3, parents=2),
                           commute=dict(region_share=0.2), totals=dict(jobs=1100, commute_work=880),
                           sources=[dict(what="jobs", name="tier 0 proxy, spread by test")],
                           gravity=dict(zone_m=2000, grid_origin_m=[-2000, -1000], grid=[5, 1]))
        self.arrays = dict(h3=([self.parent, self.parent, h3.str_to_int(h3.latlng_to_cell(0, .06, 9))], "u64", "cell"),
                           zone=([0, 1, 2], "u32", "cell"), zone_gx=([0, 1, 4], "u32", "zone"),
                           zone_gy=([0, 0, 0], "u32", "zone"), zone_col=([1.] * 3, "f64", "zone"),
                           zone_work=([10.] * 3, "f64", "zone"), zone_row=([1.] * 3, "f64", "zone"))
        for name, vals in dict(x_m=[-100, 100, 6700], y_m=[0]*3, jobs=[450, 550, 100], pop=[500, 500, 100],
                               commute_home=[400, 400, 80], commute_work=[360, 440, 80],
                               errand_jobs=[1]*3, leisure_jobs=[1]*3).items():
            self.arrays[name] = (vals, "f32", "cell")
        packio.put_arrays(self.stem, self.header, self.arrays)
        s = signals()
        s.update(h3=np.array([h3.str_to_int(h3.cell_to_children(parent, 9)[0]),
                              h3.str_to_int(h3.latlng_to_cell(0, .012, 9))], np.uint64),
                 lon=np.array([-.001, .012]), osm_job=np.array([.8, 1.2]))
        guests = mock.Mock()
        guests.unit_at.side_effect = lambda lat, lon: np.where(np.asarray(lon) > .05, 0, -1)
        for ctx in (mock.patch.object(tier0.b, "PACKS", str(self.root)), mock.patch.object(tier0.b, "WORK", str(self.root)),
                    mock.patch.object(tier0.b, "CITIES", {"abc": {"guests": guests}}),
                    mock.patch.object(tier0, "pack_outline"), mock.patch.object(tier0, "signal_cells", return_value=s),
                    mock.patch.object(air, "airports_in", return_value=[])):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_uncached_airport_stops_before_download_or_write(self):
        ap = dict(ident="IN-0276", iata="NMI", lat=0, lon=0)
        with mock.patch.object(air, "airports_in", return_value=[ap]), \
                mock.patch.object(tier0.netget, "request") as request, mock.patch.object(packio, "put_arrays") as write:
            with self.assertRaisesRegex(SystemExit, "abc: missing .*wikidata_boardings.*NMI"):
                tier0.update_jobs("abc")
        request.assert_not_called()
        write.assert_not_called()

    def test_merged_requires_osm_weights(self):
        with self.assertRaisesRegex(AssertionError, "everyday attraction is set on the res-9 pack"):
            tier0.everyday_pack("abc")

    def test_merged_without_cache(self):
        with mock.patch.object(tier0, "nearby_jobs", return_value=0):
            tier0.update_jobs("abc")
        _, a = read_pack.load_pack("abc", self.root)
        np.testing.assert_array_equal(a["jobs"], [450, 550, 100])

    def test_airport_and_guests(self):
        _, old = read_pack.load_pack("abc", self.root)
        ap = dict(ident="XYZ", iata="XYZ", lat=0, lon=-.027)
        with mock.patch.object(air, "airports_in", return_value=[ap]), mock.patch.object(
                air, "airport_counts", return_value={"XYZ": (375000, "", "")}):
            tier0.update_jobs("abc")
        h, a = read_pack.load_pack("abc", self.root)
        self.assertGreaterEqual(a["jobs"][0], 600)
        self.assertEqual(a["jobs"][2].tobytes(), old["jobs"][2].tobytes())
        self.assertAlmostEqual(a["jobs"].sum(), 1100)
        np.testing.assert_allclose(a["commute_work"], a["jobs"] * .8)
        self.assertEqual(h["totals"]["commute_work"], 880)
        for k in old.keys() - {"jobs", "commute_work", "leisure_jobs", "errand_jobs"}:
            self.assertEqual(a[k].tobytes(), old[k].tobytes())
        files = [Path(self.stem + e) for e in (".bin", ".json")]
        before = [p.read_bytes() for p in files]
        tier0.update_jobs("abc")
        self.assertEqual(before, [p.read_bytes() for p in files])

    def test_refuse_published(self):
        self.header["sources"][0]["name"] = "census"
        packio.put_arrays(self.stem, self.header, self.arrays)
        with self.assertRaises(ValueError):
            tier0.update_jobs("abc")

    def test_joint_gate(self):
        self.arrays["jobs"] = ([85000, 100000, 10], "f32", "cell")
        packio.put_arrays(self.stem, self.header, self.arrays)
        with mock.patch.object(pack_gate, "PACKS", str(self.root)), mock.patch.object(pack_gate, "plan_row", return_value=None), \
                mock.patch.object(pack_gate, "fig_read_pack", return_value=dict(read_pack=dict(ok=True, detail=""), mean_commute_km=5)):
            f, _ = pack_gate.joint_figures("abc", {})
        checks = pack_gate.joint_checks_of("abc", f, [], pack_gate.skip("joint_borders", ""), None)
        self.assertEqual(next(c["status"] for c in checks if c["name"] == "top_cell_jobs"), "FAIL")

    def test_only_unsolved_merge_accepts_bad_balance(self):
        cell = h3.latlng_to_cell(0, 0, 9)
        lat, lon = h3.cell_to_latlng(cell)
        h = dict(format=1, city="abc", cells=1, zones=1, h3_res=9, arrays=[], origin=dict(lat=lat, lon=lon),
                 totals=dict(pop=2000, jobs=1000), gravity=dict(zone_m=2000, grid_origin_m=[-1000, -1000],
                 grid=[1, 1], decay="exp", decay_km=1, intrazonal_km=1, trips=1000, mean_trip_km=1))
        packio.put_arrays(self.stem, h, dict(h3=([h3.str_to_int(cell)], "u64", "cell"), zone=([0], "u32", "cell"),
                          **{k: ([v], "f32", "cell") for k, v in dict(x_m=0, y_m=0, pop=2000, jobs=1000).items()},
                          **{k: ([0], "u32", "zone") for k in ("zone_gx", "zone_gy")},
                          **{k: ([1.], "f64", "zone") for k in ("zone_row", "zone_col")}))
        with mock.patch.object(merge_cells, "PACKS", str(self.root)), mock.patch.object(merge_cells, "write_stamp"), \
                mock.patch.object(merge_cells.built_dirs, "res9", return_value=self.root / "fine"):
            with self.assertRaisesRegex(SystemExit, "factors do not balance"):
                merge_cells.run("abc")
            merge_cells.run("abc", unsolved=True)


class Drives(unittest.TestCase):
    def test_routes_from_stored_centres(self):
        m = market_drives
        d = testroot.make(self)
        (d / "sources").mkdir()
        for f in (m.WATER_FILE, "grip4.npz", "ferries.npy"):
            (d / f).touch()
        recipe = m.RECIPE + " ferries " + m.hashlib.md5(b"").hexdigest()[:10]
        args = SimpleNamespace(work=d, packs=d, rows=d / "rows.json", jobs=1, out=d / "table", zone_q=m.ZONE_Q_MIN)
        for k, t in (("a", "b"), ("b", "a")):
            record = dict(recipe=recipe, lon=0, lat=0, res={t: [1, 1, 0, 0, "stored", []]})
            (d / "sources" / f"{k}.json").write_text(json.dumps(record), encoding="utf-8")
        previous = dict(lon=[0], lat=[0], hash="stored", key=[])
        cache = d / "zones.json"
        cache.write_text(json.dumps(dict.fromkeys("ab", previous)), encoding="utf-8")
        for own, zone, count, route in ((.9, .9, 1, False), (1.1, .9, 1, True), (.9, 1.1, 1, True), (.9, .9, 2, True)):
            rows = {}
            for k in "ab":
                n = count if k == "a" else 1
                rows[k] = dict(lon=np.degrees(own / m.R_KM) if k == "a" else 0, lat=0, country="ES", road=1, zones=n)
                data = dict(frame=dict(kind="equirect", lon=0, lat=0), zones=[{}]*n,
                            sites=[[zone * 1000 if k == "a" else 0, 0, 10, 10, i] for i in range(n)])
                (d / f"{k}.market.json").write_text(json.dumps(data), encoding="utf-8")
            args.rows.write_text(json.dumps(rows), encoding="utf-8")
            with mock.patch.object(m, "ProcessPoolExecutor", ThreadPoolExecutor), mock.patch.object(m, "make_slope"), \
                    mock.patch.object(m, "ferry_cells", return_value=d / "ferries.npy"), mock.patch.object(m, "write_table") as write, \
                    mock.patch.object(m, "route_tile", side_effect=RuntimeError("routing")):
                if route:
                    with self.assertRaisesRegex(RuntimeError, "routing"):
                        m.build(args)
                else:
                    m.build(args)
                    self.assertEqual(write.call_args.args[0]["a"]["lon"], 0)
                    saved = json.loads(cache.read_text(encoding="utf-8"))["a"]
                    self.assertEqual(saved["hash"], "stored")
                    self.assertTrue(saved["key"])
