"""Tests for T-8110: running the airports step on merged packs with no res-9 copy
(docs/world-run.md "The light pass").
"""
import gzip
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import h3
import numpy as np
from shapely.geometry import box, mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import built_dirs  # noqa: E402
import enrich_airports as air  # noqa: E402
import light_pass  # noqa: E402
import merge_cells  # noqa: E402
import packio  # noqa: E402
import build_city as b  # noqa: E402
import campus_pools  # noqa: E402
import england  # noqa: E402
import japan  # noqa: E402
import netget  # noqa: E402
import outlines  # noqa: E402
import routes  # noqa: E402
import run_redirect  # noqa: E402
import tier0  # noqa: E402


def _make_pack(stem, cells, merged=False, extra_arrays=None, origin=None, gravity=None):
    buf = bytearray()
    arrays = []
    def add(name, arr, dtype, per="cell"):
        nonlocal buf
        buf += b"\0" * (-len(buf) % 8)
        arrays.append({"name": name, "dtype": dtype, "per": per, "offset": len(buf), "count": len(arr)})
        buf += np.asarray(arr).tobytes()
    add("h3", np.asarray(cells, dtype="<u8"), "u64")
    add("pop", np.full(len(cells), 100.0, dtype="<f4"), "f32")
    add("airport_trips", np.zeros(len(cells), dtype="<f4"), "f32")
    for name, (arr, dtype, per) in (extra_arrays or {}).items():
        add(name, arr, dtype, per)
    header = {"city": Path(stem).name, "cells": len(cells), "arrays": arrays}
    if merged:
        header["merged"] = {"cells_before": len(cells) * 7, "cells": len(cells), "parents": len(cells)}
    if origin is not None:
        header["origin"] = origin
    if gravity is not None:
        header["gravity"] = gravity
    packio.write(str(stem), header, bytes(buf))
    return header, bytes(buf)


class PackUpdateTests(unittest.TestCase):
    """docs/world-run.md, The light pass (T-3244)."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        packs, work, raw = (root / name for name in ("packs", "work", "raw"))
        for folder in (packs, work, raw / "tier0"):
            folder.mkdir(parents=True)
        stack.enter_context(mock.patch.multiple(b, PACKS=str(packs), WORK=str(work), RAW=str(raw),
                                                CITIES={"dub": {"iso2": "XX", "extract": "test"}}))
        stack.enter_context(mock.patch.object(outlines, "PACKS", packs))
        stack.enter_context(mock.patch.object(routes, "OSM", str(raw / "osm")))
        stack.enter_context(mock.patch.object(sys, "argv", []))
        for target in ("tier0.build_boundary", "geofabrik.url", "requests.sessions.Session.request",
                       "subprocess.run", "time.sleep"):
            stack.enter_context(mock.patch(target, side_effect=AssertionError(target)))
        self.shipped = packs / "dub.boundary.geojson"
        self.work = work / "dub.outline.geojson"
        self.shape = box(-6.3, 53.4, -6.2, 53.5)
        self.shipped.write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": mapping(box(x, 53.4, y, 53.5))}
            for x, y in [(-6.3, -6.25), (-6.25, -6.2)]]}))
        self.stem = packs / "dub"
        _make_pack(self.stem, [h3.str_to_int(h3.latlng_to_cell(53.42, -6.27, 9))])

    def test_split_parent_destinations(self):
        import enrich_medical as med
        import pandas as pd
        parent = h3.latlng_to_cell(53.42, -6.27, 8)
        lat, lon = h3.cell_to_latlng(parent)
        extra = {k: (np.array(v, "<f4"), "f32", "cell") for k, v in {
            "x_m": [0, 2000], "y_m": [0, 0], "university_adults": [80, 70],
            "school_children": [20, 30], "university_enrollment": [0, 0], "medical_visits": [0, 0]}.items()}
        header, buf = _make_pack(self.stem, [h3.str_to_int(parent)] * 2, True, extra, dict(lat=lat, lon=lon))
        header["university"] = dict(adult_origin="kept", adult_weight=150)
        packio.write(str(self.stem), header, buf)

        def arrays():
            h = json.loads(self.stem.with_suffix(".json").read_text())
            data = self.stem.with_suffix(".bin").read_bytes()
            return {a["name"]: data[a["offset"]:a["offset"] + a["count"] * packio.SIZES[a["dtype"]]]
                    for a in h["arrays"]}

        def official(boundary, index, n, locate, **kw):
            cells, shares = locate(lat, lon)
            weights = np.zeros(n, "<f4")
            weights[cells] = shares * 10
            return weights, dict(coverage="", sources=[], enrolled=10), {}, ""

        b.CITIES["dub"]["universities"] = official
        ed = pd.DataFrame([dict(kind="college", name="Test College", m2=30000, lat=lat, lon=lon,
                                wkt=box(lon-.001, lat-.001, lon+.001, lat+.001).wkt)])
        before = arrays()
        with mock.patch.object(tier0, "osm_education", return_value=ed), mock.patch.object(tier0, "worldbank", side_effect=AssertionError):
            tier0.update_pack("dub", education=False, air=False, universities=True)
        after = arrays()
        self.assertEqual([k for k in before if before[k] != after[k]], ["university_enrollment"])
        self.assertEqual(np.frombuffer(after["university_enrollment"], "<f4").tolist(), [10, 0])
        self.assertEqual(json.loads(self.stem.with_suffix(".json").read_text())["university"]["adult_origin"], "kept")
        clinic = dict(kind="clinic", lat=lat, lon=lon, name="clinic")
        with (mock.patch.object(med, "require_caches"), mock.patch.object(med, "facilities", return_value=([clinic], 0)),
              mock.patch.object(med.osm_elements, "source", return_value="cache")):
            med.update_pack("dub")
        updated = arrays()
        self.assertEqual([k for k in after if after[k] != updated[k]], ["medical_visits"])
        self.assertGreater(np.frombuffer(updated["medical_visits"], "<f4")[0], 0)

    def test_flags_use_one_shipped_outline_with_or_without_work(self):
        original = self.shipped.read_bytes()
        for work in (None, json.dumps(mapping(box(1, 2, 3, 4))).encode()):
            if work:
                self.work.write_bytes(work)
            for flags in (["--education"], ["--airports"], ["--airports", "--education"]):
                with self.subTest(flags=flags, work=bool(work)), \
                        mock.patch.object(tier0, "pack_outline", wraps=tier0.pack_outline) as read, \
                        mock.patch.object(tier0, "worldbank", return_value=(0, .2, 2020)), \
                        mock.patch.object(tier0, "education_osm") as edu, mock.patch.object(tier0, "airports") as ap:
                    run_redirect.run_main("tier0", ["dub", *flags])
                    read.assert_called_once_with("dub")
                    self.assertEqual(edu.call_count, int("--education" in flags))
                    self.assertEqual(ap.call_count, int("--airports" in flags))
                    shapes = [fn.call_args.args[1] for fn in (edu, ap) if fn.called]
                    self.assertTrue(shapes[0].equals(self.shape))
                    self.assertIs(shapes[0], shapes[-1])
                    self.assertEqual(self.shipped.read_bytes(), original)
                    self.assertEqual(self.work.read_bytes() if self.work.exists() else None, work)

    def test_missing_outline_stops_before_either_step(self):
        self.shipped.unlink()
        with mock.patch.object(tier0, "education_osm") as edu, mock.patch.object(tier0, "airports") as ap:
            with self.assertRaisesRegex(FileNotFoundError, "dub: missing pack outline"):
                tier0.update_pack("dub", education=True, air=True)
            edu.assert_not_called()
            ap.assert_not_called()
        self.assertFalse(self.shipped.exists())
        self.assertFalse(self.work.exists())

    def test_warm_updates_write_pack_and_audits(self):
        with gzip.open(tier0.raw(tier0.row_caches.OSM_EDUCATION.format("dub")), "wt") as f:
            f.write("kind,name,lat,lon,m2,wikidata,wkt\nschool,Test,53.42,-6.27,100,,\n")
        with mock.patch.object(tier0, "worldbank", return_value=(0, .2, 2020)), \
                mock.patch.object(tier0, "tertiary_share", return_value=(None, None)), \
                mock.patch.object(campus_pools, "load", return_value={}), \
                mock.patch.object(air, "airports_in", return_value=[]), \
                mock.patch.object(tier0, "ghsl_window", return_value=(np.zeros((10, 10)), 0, 0)):
            tier0.update_pack("dub", education=True, air=True)
        header = json.loads(self.stem.with_suffix(".json").read_text())
        self.assertEqual(header["school"]["matched_buildings"], 1)
        self.assertEqual(header["airport"]["airports"], 0)
        for kind in ("universities", "airports"):
            self.assertTrue((Path(b.WORK) / f"dub.{kind}.audit.json").exists())
        self.check_build_request()

    def check_build_request(self):
        with mock.patch("requests.request") as request:
            netget.request("https://example.test")
            request.assert_called_once()

    def test_missing_inputs_stop_before_transport_and_restore_builds(self):
        url = "https://example.test/records"
        for education, name, source in [(True, "worldbank_XX.json", "worldbank.org"),
                                        (False, "ourairports-airports.csv", air.OURAIRPORTS)]:
            with self.subTest(name=name), self.assertRaises(SystemExit) as error:
                tier0.update_pack("dub", education=education, air=not education)
            self.check_missing(error.exception, name, source)
        for call, name, source in [
            (lambda: tier0.wikidata_students(["Q1"]), "wikidata_students.json", netget.WIKIDATA),
            (lambda: tier0.wikidata_parents(["Q1"]), "wikidata_parents.json", netget.WIKIDATA),
            (lambda: tier0._tile_path("pop", 2020, 8, 17), "R8_C17.zip", "jeodpp"),
            (lambda: air.fill_wikidata_boardings(["AAA"]), air.BOARDINGS_CACHE, netget.WIKIDATA),
            (lambda: routes.download("europe/test"), "europe_test.osm.pbf", "download.geofabrik.de"),
            (lambda: england._get(url, england.raw("gias.csv")), "gias.csv", url),
            (lambda: japan._get(url, japan.raw("p29.zip")), "p29.zip", url),
            (lambda: japan.mesh_table(japan.POP_MESH, ["5339"]), "5339.zip", "e-stat.go.jp"),
        ]:
            with self.subTest(name=name), netget.cached_only("dub"), self.assertRaises(SystemExit) as error:
                call()
            self.check_missing(error.exception, name, source)
        self.assertFalse(list(self.stem.parent.parent.rglob("*.part")))

    def check_missing(self, error, name, source):
        for part in ("dub", name, source, "size unknown", "approval", "python -c"):
            self.assertIn(part, str(error))
        self.check_build_request()

    def test_cached_absence_is_an_answer(self):
        Path(air._cache_path()).write_text('{"AAA":[null,null]}')
        tile = Path(tier0.raw("ghsl", "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_R8_C17.zip.none"))
        tile.parent.mkdir()
        tile.touch()
        mesh = Path(japan.raw("mesh", f"{japan.POP_MESH}_5339.zip.none"))
        mesh.parent.mkdir(parents=True)
        mesh.touch()
        with netget.cached_only("dub"):
            self.assertEqual(air.wikidata_boardings("AAA"), (None, None))
            self.assertIsNone(tier0._tile_path("pop", 2020, 8, 17))
            self.assertIsNone(japan._mesh_path(japan.POP_MESH, "5339"))


class ReplaceCellArraysTests(unittest.TestCase):
    def test_refuses_merged_without_keyword_and_keeps_other_arrays_with_it(self):
        c8 = h3.str_to_int(h3.latlng_to_cell(53.42, -6.27, 8))
        c9 = h3.str_to_int(h3.latlng_to_cell(53.43, -6.25, 9))
        with tempfile.TemporaryDirectory() as td:
            stem = Path(td) / "data/packs/dub"
            stem.parent.mkdir(parents=True)
            header, buf = _make_pack(stem, [c8, c9], merged=True)
            with self.assertRaises(SystemExit) as ctx:
                packio.replace_cell_arrays(json.loads(json.dumps(header)), buf,
                                           {"airport_trips": np.array([10.0, 20.0], "<f4")})
            self.assertIn("T-1261", str(ctx.exception))

            h2 = json.loads(json.dumps(header))
            out = packio.replace_cell_arrays(h2, buf, {"airport_trips": np.array([12.5, 34.0], "<f4")}, merged_ok=True)
            self.assertEqual(h2["merged"], header["merged"])
            by_old = {a["name"]: a for a in header["arrays"]}
            by_new = {a["name"]: a for a in h2["arrays"]}
            for name in ("h3", "pop"):
                o, n = by_old[name], by_new[name]
                sz = packio.SIZES[o["dtype"]]
                self.assertEqual(buf[o["offset"]:o["offset"] + o["count"] * sz],
                                 out[n["offset"]:n["offset"] + n["count"] * sz])
            at = by_new["airport_trips"]
            np.testing.assert_allclose(np.frombuffer(out, "<f4", at["count"], at["offset"]), [12.5, 34.0])

    def test_res9_copy_checks_only_its_own_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stem = root / "data/packs/dub"
            stem.parent.mkdir(parents=True)
            header = {"city": "dub", "merged": {}}
            self.assertIsNone(packio.res9_copy(str(stem), header))
            res9 = built_dirs.res9(root)
            res9.mkdir(parents=True)
            packio.write(str(res9 / "dub"), {"city": "dub", "arrays": []}, b"")
            self.assertEqual(packio.res9_copy(str(stem), header), str(res9 / "dub"))
            self.assertIsNone(packio.res9_copy(str(stem), {"city": "dub"}))


class CellOfTests(unittest.TestCase):
    def test_res8_holding_beside_res9_and_res9_only_unchanged(self):
        lat, lon = 53.4213, -6.2701
        c9 = h3.latlng_to_cell(lat, lon, 9)
        c8 = h3.cell_to_parent(c9, 8)
        nb9 = next(c for c in h3.grid_ring(c9, 1) if h3.cell_to_parent(c, 8) == c8)

        # Point in a res-8 cell, beside a res-9 cell: res-8 holding wins at 0 m
        idx_mixed = {h3.str_to_int(c8): 0, h3.str_to_int(nb9): 1}
        self.assertEqual(air.cell_of(idx_mixed, lat, lon, 4000.0), (0, 0.0))

        # Point in a res-9 cell that is present alongside its res-8 parent: res-9 wins at 0 m
        idx_both = {h3.str_to_int(c8): 0, h3.str_to_int(c9): 2}
        self.assertEqual(air.cell_of(idx_both, lat, lon, 4000.0), (2, 0.0))

        # Index with res-9 cells only: snaps to nb9 with the exact same distance as before
        idx_res9 = {h3.str_to_int(nb9): 7}
        cell, snap = air.cell_of(idx_res9, lat, lon, 4000.0)
        la, lo = h3.cell_to_latlng(nb9)
        self.assertEqual(cell, 7)
        self.assertAlmostEqual(snap, float(air.metres(lat, lon, la, lo)), places=6)

        # Point outside any holding cell: snaps to the nearest cell of either size within limit
        far_c8 = next(c for c in h3.grid_ring(c8, 1))
        idx_far8 = {h3.str_to_int(far_c8): 5}
        cell, snap = air.cell_of(idx_far8, lat, lon, 4000.0)
        la8, lo8 = h3.cell_to_latlng(far_c8)
        self.assertEqual(cell, 5)
        self.assertAlmostEqual(snap, float(air.metres(lat, lon, la8, lo8)), places=6)

    def test_split_res8_parent_picks_zone_or_nearest_xy(self):
        lat0, lon0 = 53.42, -6.27
        c8 = h3.latlng_to_cell(lat0, lon0, 8)
        c8_int = h3.str_to_int(c8)
        # Two cells sharing the same res-8 id, in zone 0 (x in [0, 2000)) and zone 1 (x in [2000, 4000))
        with tempfile.TemporaryDirectory() as td:
            stem = Path(td) / "data/packs/tst"
            stem.parent.mkdir(parents=True)
            header, buf = _make_pack(
                stem, [c8_int, c8_int], merged=True,
                origin={"lat": lat0, "lon": lon0},
                gravity={"zone_m": 2000.0, "grid_origin_m": [0.0, -1000.0]},
                extra_arrays={
                    "x_m": (np.array([200.0, 2200.0], "<f4"), "f32", "cell"),
                    "y_m": (np.array([0.0, 0.0], "<f4"), "f32", "cell"),
                    "zone": (np.array([0, 1], "<u4"), "u32", "cell"),
                    "zone_gx": (np.array([0, 1], "<u4"), "u32", "zone"),
                    "zone_gy": (np.array([0, 0], "<u4"), "u32", "zone"),
                },
            )
            cells = np.array([c8_int, c8_int], "<u8")
            index = air.cell_index(header, buf, cells)
            # Point at x ~ 100 m is in zone 0 -> picks cell 0, NOT cell 1 (last written)
            cell, snap = air.cell_of(index, lat0, lon0 + 0.001, 4000.0)
            self.assertEqual((cell, snap), (0, 0.0))

            # Without gravity/zones, falls back to nearest by x_m/y_m (still cell 0, not last written)
            header.pop("gravity")
            index_no_g = air.cell_index(header, buf, cells)
            cell, snap = air.cell_of(index_no_g, lat0, lon0 + 0.001, 4000.0)
            self.assertEqual((cell, snap), (0, 0.0))


class LightPassTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        (self.root / "data/work").mkdir(parents=True)
        (self.root / "data/packs").mkdir(parents=True)
        self.res9 = built_dirs.res9(self.root)
        self.res9.mkdir(parents=True)
        self.reg = self.root / "registry.json"
        self.plan = self.root / "world_plan.json"
        self.reg.write_text(json.dumps({"cities": [{"id": "dub"}, {"id": "isl"}, {"id": "raw"}]}), encoding="utf-8")
        self.plan.write_text(json.dumps({"metros": [
            {"id": "dub", "units": ["ie"], "status": "shipped"},
            {"id": "isl", "units": ["pk"], "status": "shipped"},
            {"id": "raw", "units": ["xx"], "status": "built"},
        ]}), encoding="utf-8")
        # isl has a res-9 copy and an airport audit; dub has neither
        (self.res9 / "isl.bin").write_bytes(b"")
        (self.root / "data/work/isl.airports.audit.json").write_text(json.dumps([{"ident": "OPIS"}]), encoding="utf-8")
        for attr, val in (("REG", self.reg), ("PLAN", self.plan), ("WORK", self.root / "data/work"),
                          ("MAPS", self.root), ("TW", self.root)):
            p = mock.patch.object(light_pass, attr, val)
            p.start()
            self.addCleanup(p.stop)
        p_res9 = mock.patch.object(built_dirs, "res9", lambda root=None: self.res9)
        p_res9.start()
        self.addCleanup(p_res9.stop)

    def test_id_lists_airports_only_vs_default_and_unknown_id(self):
        # --airports-only with --ids includes dub even with no res-9 copy and no airport audit
        air_ids, rest, omitted = light_pass.id_lists(only={"dub", "isl"}, airports_only=True)
        self.assertEqual(air_ids, ["dub", "isl"])
        self.assertEqual(rest, [])
        self.assertEqual(omitted, 0)

        with self.assertRaisesRegex(SystemExit, "dub"):
            light_pass.id_lists(only={"dub", "isl"}, airports_only=False)

        # Unknown or unshipped id stops the pass and is named
        with self.assertRaises(SystemExit) as ctx:
            light_pass.id_lists(only={"dub", "raw", "zzz"}, airports_only=True)
        self.assertIn("raw", str(ctx.exception))
        self.assertIn("zzz", str(ctx.exception))

    def test_plan_writes_nothing_and_preserves_existing_batch_logs(self):
        existing = self.root / "artifacts/trainworld/light_pass/keepme"
        existing.mkdir(parents=True)
        marker = existing / "done.json"
        marker.write_text("{}", encoding="utf-8")
        r = light_pass.Run(["plan", "--batch", "keepme", "--airports-only"])
        self.assertEqual(r.logs, existing)
        self.assertTrue(marker.exists())

        fresh = self.root / "artifacts/trainworld/light_pass/fresh"
        r2 = light_pass.Run(["plan", "--batch", "fresh", "--airports-only"])
        self.assertFalse(r2.logs.exists())
        self.assertFalse(fresh.exists())

    def test_through_failure_recovery_airports_only_and_with(self):
        # Plan row dub (no res-9 copy, no audit) via --ids + hand-made --with lon both fail
        ids_file = self.root / "ids.txt"
        ids_file.write_text("dub isl\n", encoding="utf-8")
        r = light_pass.Run(["run", "--jobs", "6", "--batch", "b1", "--backup", "pre-x",
                            "--airports-only", "--ids", str(ids_file), "--with", "lon"])
        r.logs.mkdir(parents=True, exist_ok=True)
        def fake_step(name, cmd, env=None, check=True):
            (r.logs / f"{name}.log").write_text(
                "FAILED dub 1s merged\nDONE isl 1s\nFAILED lon 1s merged\n", encoding="utf-8")
            return 1
        with mock.patch.object(r, "step", side_effect=fake_step):
            with self.assertRaises(SystemExit) as ctx:
                r.through()
        msg = str(ctx.exception)
        self.assertEqual((r.logs / "failed.txt").read_text(encoding="utf-8"), "dub")
        first_cmd, second_cmd = msg.split("; rerun with ", 1)[1].split(", then ", 1)
        for piece in ("--jobs 6", "--backup pre-x", "--airports-only", "--from through",
                      f"--ids {r.logs / 'failed.txt'}", "--with lon"):
            self.assertIn(piece, first_cmd)
        self.assertIn("stayed merged in data/packs", msg)
        # Second command carries the original ids file and --with, not failed.txt
        for piece in ("--jobs 6", "--backup pre-x", "--airports-only", f"--ids {ids_file}",
                      "--with lon", "--from cross"):
            self.assertIn(piece, second_cmd)
        self.assertNotIn("failed.txt", second_cmd)
        # Re-running with the printed flags selects dub+lon for through, cross and market
        r2 = light_pass.Run(["run", "--batch", "b1", "--from", "through", "--airports-only",
                             "--ids", str(r.logs / "failed.txt"), "--with", "lon"])
        self.assertEqual(r2.air, ["dub", "lon"])
        seen = {}
        with mock.patch.object(r2, "step", side_effect=lambda name, cmd, **kw: seen.setdefault(name, cmd)):
            r2.cross()
            r2.market()
        self.assertEqual(seen["cross"][-2:], ["dub", "lon"])
        self.assertEqual(seen["market"][seen["market"].index("market_zones") + 1:seen["market"].index("--workers")],
                         ["dub", "lon"])

        # Lone failed hand-made pack: failed.txt is empty; rerun runs lon alone in through, cross and market
        r3 = light_pass.Run(["run", "--batch", "b2", "--airports-only", "--ids", str(ids_file), "--with", "lon"])
        r3.logs.mkdir(parents=True, exist_ok=True)
        def fake_step_with_only(name, cmd, env=None, check=True):
            (r3.logs / f"{name}.log").write_text("DONE dub 1s\nDONE isl 1s\nFAILED lon 1s merged\n", encoding="utf-8")
            return 1
        with mock.patch.object(r3, "step", side_effect=fake_step_with_only):
            with self.assertRaises(SystemExit) as ctx3:
                r3.through()
        self.assertEqual((r3.logs / "failed.txt").read_text(encoding="utf-8"), "")
        self.assertIn("--with lon", str(ctx3.exception))
        r4 = light_pass.Run(["run", "--batch", "b2", "--from", "through", "--airports-only",
                             "--ids", str(r3.logs / "failed.txt"), "--with", "lon"])
        self.assertEqual(r4.air, ["lon"])
        seen4 = {}
        with mock.patch.object(r4, "step", side_effect=lambda name, cmd, **kw: seen4.setdefault(name, cmd)):
            r4.cross()
            r4.market()
        self.assertEqual(seen4["cross"][-2:], ["auto", "lon"])
        self.assertEqual(seen4["market"][seen4["market"].index("market_zones") + 1:seen4["market"].index("--workers")],
                         ["lon"])

        # Empty --ids with no --with: cross and market run nothing (never every zone)
        r_empty = light_pass.Run(["run", "--batch", "b2", "--ids", str(r3.logs / "failed.txt")])
        called = []
        with mock.patch.object(r_empty, "step", side_effect=lambda *a, **kw: called.append(a[0])):
            r_empty.cross()
            r_empty.market()
        self.assertEqual(called, [])

        # --through with spaces is preserved and quoted, and stale-copy FAILED state is read from the log (not guessed)
        r5 = light_pass.Run(["run", "--batch", "b3", "--through", "tier0 {id} --everyday"])
        r5.logs.mkdir(parents=True, exist_ok=True)
        def fake_step_stale(name, cmd, env=None, check=True):
            # isl has a res-9 copy in self.res9, yet FAILED says merged (e.g. stale --undo refusal)
            (r5.logs / f"{name}.log").write_text("FAILED isl 1s merged\n", encoding="utf-8")
            return 1
        with mock.patch.object(r5, "step", side_effect=fake_step_stale):
            with self.assertRaises(SystemExit) as ctx5:
                r5.through()
        msg5 = str(ctx5.exception)
        self.assertIn('--through "tier0 {id} --everyday"', msg5)
        self.assertIn("stayed merged in data/packs", msg5)
        self.assertNotIn("left res-9", msg5)

    def test_from_works_with_steps_and_omits_second_command_when_nothing_follows_through(self):
        r = light_pass.Run(["run", "--batch", "b4", "--steps", "through,cross"])
        self.assertEqual(r.todo_steps(None), ["through", "cross"])
        self.assertEqual(r.todo_steps("through"), ["through", "cross"])
        self.assertEqual(r.todo_steps("cross"), ["cross"])

        # --steps through alone prints no second command on failure
        r_only = light_pass.Run(["run", "--batch", "b5", "--airports-only", "--steps", "through"])
        r_only.logs.mkdir(parents=True, exist_ok=True)
        def fake_step(name, cmd, env=None, check=True):
            (r_only.logs / f"{name}.log").write_text("FAILED isl 1s res9\n", encoding="utf-8")
            return 1
        with mock.patch.object(r_only, "step", side_effect=fake_step):
            with self.assertRaises(SystemExit) as ctx:
                r_only.through()
        msg = str(ctx.exception)
        self.assertIn("--steps through --from through", msg)
        self.assertNotIn(", then ", msg)
        self.assertNotIn("--from cross", msg)

    def test_market_region_and_resume_without_fine_copies(self):
        ids = self.root / "ids"
        ids.write_text("dub")
        pairs = built_dirs.pairs(self.root)
        pairs.mkdir(parents=True)
        solved = ["dub", "isl", "old"]
        (pairs / "a.cross_everyday.json").write_text(json.dumps(dict(solved=solved, packs=solved, home_pack=[])))
        for args in (["--from", "cross"], ["--steps", "cross,market,trips,gate,freeze"]):
            run = light_pass.Run(["run", "--ids", str(ids), *args])
            self.assertEqual(run.air + run.rest, ["dub"])
            with mock.patch.object(run, "step") as step:
                run.market()
            self.assertEqual(step.call_args.args[1][-4:-2], ["dub", "isl"])

    def test_preflight_before_backup(self):
        ids = self.root / "ids"
        ids.write_text("dub isl")
        packs = self.root / "data/packs"
        for cid in ("dub", "isl"):
            _make_pack(packs / cid, [1], merged=True)
            (packs / f"{cid}.boundary.geojson").write_text("{}")
        (self.res9 / "isl.json").write_text("{}")
        (self.res9 / "isl.merged.json").write_text(json.dumps(merge_cells.stamp(packs, "isl")))
        run = light_pass.Run(["run", "--ids", str(ids), "--steps", "backup,through"])
        with (mock.patch.object(light_pass, "PACKS", packs), mock.patch.object(b, "RAW", str(self.root)),
              mock.patch.dict(os.environ, TW_CORES="1"), mock.patch("shared_lock.held"),
              mock.patch.object(run, "backup") as backup, self.assertRaises(SystemExit) as error):
            run.go()
        self.assertIn("dub: no complete res-9 copy", str(error.exception))
        self.assertIn("isl: missing education cache", str(error.exception))
        backup.assert_not_called()

    def test_merge_cells_through_in_place_templates(self):
        with mock.patch.object(merge_cells, "PACKS", str(self.root / "data/packs")):
            stem = self.root / "data/packs/dub"
            _make_pack(stem, [h3.str_to_int(h3.latlng_to_cell(53.42, -6.27, 8))], merged=True)
            self.assertTrue(merge_cells._in_place_merged("dub"))

            # Airports-only template runs in place: no --undo, no merge_cells dub
            seen_air = []
            def fake_run_ok(cmd, **kw):
                seen_air.append(cmd[cmd.index("step") + 1:])
                return mock.Mock(returncode=0, stdout="", stderr="")
            with mock.patch("subprocess.run", side_effect=fake_run_ok):
                failed = merge_cells.through(["dub"], "tier0 {id} --airports")
            self.assertEqual(failed, [])
            self.assertEqual(seen_air, [["tier0", "dub", "--airports"]])

            for tmpl in ("tier0 {id} --universities", "enrich_medical {id}"):
                seen_air.clear()
                with mock.patch("subprocess.run", side_effect=fake_run_ok):
                    self.assertEqual(merge_cells.through(["dub"], tmpl), [])
                self.assertEqual(seen_air, [tmpl.format(id="dub").split()])

            for tmpl in ("work_from_home {id}", "tier0 {id} --education", "tier0 {id} --education --airports"):
                seen_other = []
                def fake_run_undo_refuses(cmd, **kw):
                    step = cmd[cmd.index("step") + 1:]
                    seen_other.append(step)
                    return mock.Mock(returncode=1 if "--undo" in step else 0, stdout="", stderr="no res-9 copy")
                with mock.patch("subprocess.run", side_effect=fake_run_undo_refuses):
                    failed = merge_cells.through(["dub"], tmpl)
                self.assertEqual(failed, ["dub"])
                self.assertEqual(seen_other, [["merge_cells", "dub", "--undo"]])

            # Once a res-9 copy exists, even the airports template is not in place
            packio.write(str(self.res9 / "dub"), {"city": "dub", "arrays": []}, struct.pack("<Q", 0))
            self.assertFalse(merge_cells._in_place_merged("dub"))


if __name__ == "__main__":
    unittest.main()
