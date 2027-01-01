"""T-5931: a parked row keeps its pack, built_sha and built_on; after a relax or gate/code fix it re-gates without
rebuilding or downloading, and rebuilds only when its pack or build inputs changed.

    venv\\Scripts\\python.exe -m unittest trainworld/pipeline/test_parked_keeps_pack.py
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import shapely

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools", HERE.parent / "tools" / "country", HERE.parent / "checks"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import gate_record  # noqa: E402
import osm_sweep  # noqa: E402
import pack_gate  # noqa: E402
import setbuilt  # noqa: E402
import simbin  # noqa: E402
import testroot  # noqa: E402
import world_run  # noqa: E402
from gate_record import pack_sha  # noqa: E402


def make_pack(packs, cid, body="built"):
    raw = f"{body} {cid}".encode("utf-8")
    (packs / f"{cid}.json").write_text(
        json.dumps({"arrays": [{"name": "pop", "dtype": "u8", "offset": 0, "count": len(raw)}], "gravity": {}}),
        encoding="utf-8",
    )
    (packs / f"{cid}.bin").write_bytes(raw)
    for ext in (".boundary.geojson", ".places.json", ".market.json"):
        (packs / f"{cid}{ext}").write_text("{}", encoding="utf-8")


class ParkedKeepsPack(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        for d in ("pipeline", "app/src/game", "data/packs", "data/work", "osm"):
            (self.root / d).mkdir(parents=True)
        self.packs = self.root / "data/packs"
        self.plan = self.root / "pipeline/world_plan.json"
        self.reg = self.root / "app/src/game/registry.json"
        (self.root / "pipeline/borders.json").write_text("{}", encoding="utf-8")
        self.reg.write_text(json.dumps({"cities": []}), encoding="utf-8")

    def write_plan(self, rows):
        self.plan.write_text(json.dumps({"metros": rows}), encoding="utf-8")

    def named(self, names, task):
        run = world_run.Run(dict(kind="rebuild", task=task, jobs=1, root=self.root))
        run.places = world_run.places("rebuild", names, self.root)
        return run

    def make_row(self, cid, status="planned", order=1, **extra):
        r = {"id": cid, "name": cid.upper(), "iso2": "ZZ", "status": status, "order": order,
             "units": {"u": [1]}, "origin": [0, 0], "people": 1e5, "archetype": "x",
             "extracts": ["test/tiny"], "run": {}}
        r.update(extra)
        return r

    def row_of(self, cid):
        return next(r for r in json.loads(self.plan.read_text(encoding="utf-8"))["metros"] if r["id"] == cid)

    def test_restart_keeps_parked_neighbour_and_rebuilds_move_pair(self):
        make_pack(self.packs, "a")
        a = self.make_row("a", "parked")
        a["run"] = gate_record.built_record(self.packs, a)
        b = self.make_row("b", order=2)
        for moved in (False, True):
            with self.subTest(moved=moved), mock.patch.object(simbin, "code_on", return_value="old"), \
                    mock.patch.object(simbin, "unchanged", return_value=True):
                if moved:
                    a["run"]["moves"] = b["run"]["moves"] = [{"from": "a", "to": "b", "at": [1, 1]}]
                self.write_plan([a, b])
                run = self.named("a,b", "T-1")
                rows = run.select()
                self.assertEqual([r["id"] for r in rows], ["a", "b"] if moved else ["b"])
                if moved:
                    self.assertTrue(run.resets(rows[0]))
                with mock.patch.object(world_run, "REAL", self.root), mock.patch.object(run, "downloads", return_value={}), \
                        mock.patch.object(run, "step", return_value=(True, 0, [])), mock.patch.object(run, "made"):
                    run.prepare(run.claim(rows))
                spec = json.loads((run.logs / "borders.json").read_text(encoding="utf-8"))
                self.assertEqual(spec, [["a", "b"], []] if moved else [["b"], ["a"]])

    def test_stop_after_read_records_only_new_caches(self):
        row = self.make_row("a", extracts=["first", "next"])
        self.write_plan([row])
        run = self.named("a", "T-1")
        osm = self.root / "osm"
        old, new = osm_sweep.CACHES[:2]
        (osm / ("first" + old)).touch()

        def read(name, args, *a, **kw):
            self.assertEqual((name, args[0]), ("@read_extract", "first"))
            (osm / ("first" + new)).touch()
            run.stopping = True
            return True, 0, []

        with mock.patch.object(world_run, "REAL", self.root), mock.patch.object(world_run, "OSM", osm), \
                mock.patch.object(run, "downloads", return_value={}), mock.patch.object(run, "step", side_effect=read):
            run.prepare([row])
            self.assertEqual(run.made(), {"first": [new]})

    def test_stop_between_downloads(self):
        self.write_plan([self.make_row("a")])
        run = self.named("a", "T-1")
        with mock.patch.object(world_run, "OSM", self.root / "osm"), \
                mock.patch.object(world_run.geofabrik, "url", return_value="local") as url, \
                mock.patch.object(world_run, "requests") as http:
            http.get.return_value.__enter__.return_value.iter_content.return_value = [b"test"]
            run.stop_asked = lambda: (self.root / "osm/first.osm.pbf").exists()
            run.downloads(["first", "next"], set())
            url.assert_called_once_with("first")

    def _run_region_once(self, run, rows, gate_verdict="ship"):
        calls = []

        def fake_step(name, args, log, **kw):
            calls.append((name, list(args)))
            if name == "merge_cells":
                make_pack(self.packs, args[0], body=f"built-{len(calls)}")
            elif name == "pack_gate" and "--out" in args:
                gd = Path(args[args.index("--out") + 1])
                gd.mkdir(parents=True, exist_ok=True)
                for i in [a for a in args if a in {r["id"] for r in rows}]:
                    fail = gate_verdict == "park"
                    (gd / f"{i}.json").write_text(json.dumps({
                        "city": i, "verdict": gate_verdict, "gated": "2026-12-09T00:00:00",
                        "checks": [{"name": "pop_vs_fua", "status": "FAIL", "value": 2.0}] if fail else [],
                    }), encoding="utf-8")
            return True, 0, [] if name == "@borders" else "ok"

        downloads_called = []

        def fake_downloads(exs, admin):
            downloads_called.append(list(exs))
            return {}

        with mock.patch.object(world_run, "REAL", self.root), \
                mock.patch.object(run, "step", side_effect=fake_step), \
                mock.patch.object(run, "downloads", side_effect=fake_downloads), \
                mock.patch.object(run, "made", return_value={}), \
                mock.patch.object(run, "reused_caches", return_value=[]), \
                mock.patch.object(run, "clear_row_caches") as clear_caches, \
                mock.patch.object(run, "unregister"), \
                contextlib.redirect_stdout(io.StringIO()):
            run.prepare(rows)
            shipped = run.run_regions([rows])
        return shipped, calls, downloads_called, clear_caches.call_count

    def test_parked_then_relaxed_regates_without_build_or_download(self):
        self.write_plan([self.make_row("a", "planned")])
        r1 = self.named("a", "T-1")
        r1.code = "code-v1"
        shipped, calls1, dl1, cleared1 = self._run_region_once(r1, r1.rows(), gate_verdict="park")
        self.assertEqual(shipped, [])
        self.assertEqual(len(dl1), 1)
        self.assertEqual(cleared1, 1)
        row = self.row_of("a")
        self.assertEqual(row["status"], "parked")
        self.assertEqual(row["run"]["built_sha"], pack_sha(self.packs, "a"))
        self.assertEqual(row["run"]["built_on"], simbin.row_inputs(row))
        self.assertTrue(r1.built_ok("a"))

        # Unchanged parked row is skipped (T-5719)
        r2 = self.named("a", "T-1")
        with mock.patch.object(simbin, "code_on", return_value="code-v1"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(r2.select(), [])

        # Relax with setbuilt.apply: status stays parked, gate_relax added
        doc = json.loads(self.plan.read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            setbuilt.apply(doc, {"a"}, ["pop_vs_fua", "whole district"], str(self.root))
        self.plan.write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(self.row_of("a")["status"], "parked")
        self.assertEqual(self.row_of("a")["gate_relax"]["pop_vs_fua"], "whole district")

        # Next run selects it, needs no build / disk_cap / country_inputs / download, and re-gates directly
        r3 = self.named("a", "T-1")
        with mock.patch.object(simbin, "code_on", return_value="code-v1"), contextlib.redirect_stdout(io.StringIO()):
            picked = r3.select()
        self.assertEqual([r["id"] for r in picked], ["a"])
        self.assertFalse(r3.needs_build(picked[0]))
        self.assertIsNone(r3.disk_cap(picked, []))
        with mock.patch.object(r3, "step") as step_mock:
            r3.country_inputs(picked)
        step_mock.assert_not_called()

        shipped3, calls3, dl3, cleared3 = self._run_region_once(r3, picked, gate_verdict="ship")
        self.assertEqual(shipped3, ["a"])
        self.assertEqual(dl3, [])
        self.assertEqual(cleared3, 0)
        step_names = [name for name, _ in calls3]
        self.assertNotIn("@read_extract", step_names)
        self.assertNotIn("build_city", step_names)
        self.assertNotIn("merge_cells", step_names)
        self.assertIn("pack_gate", step_names)
        row3 = self.row_of("a")
        self.assertEqual(row3["status"], "gated")
        self.assertNotIn("reason", row3["run"])
        self.assertNotIn("parked", row3["run"])
        self.assertEqual(row3["run"]["built_sha"], pack_sha(self.packs, "a"))

    def test_code_fix_regates_parked_row_without_build(self):
        make_pack(self.packs, "a")
        row = self.make_row("a", "built")
        self.write_plan([row])
        r1 = self.named("a", "T-1")
        r1.code = "code-v1"
        with contextlib.redirect_stdout(io.StringIO()):
            r1.park("a", "gate: pop_vs_fua 2.0", streak=False)

        r2 = self.named("a", "T-1")
        with mock.patch.object(simbin, "code_on", return_value="code-v2"), contextlib.redirect_stdout(io.StringIO()):
            picked = r2.select()
        self.assertEqual([r["id"] for r in picked], ["a"])
        self.assertFalse(r2.needs_build(picked[0]))

    def test_changed_inputs_or_changed_pack_rebuilds_parked_row(self):
        make_pack(self.packs, "a")
        row = self.make_row("a", "built")
        self.write_plan([row])
        r1 = self.named("a", "T-1")
        r1.code = "code-v1"
        with contextlib.redirect_stdout(io.StringIO()):
            r1.park("a", "gate: pop_vs_fua 2.0", streak=False)

        # Change origin (a build input) -> must rebuild and clear caches
        doc = json.loads(self.plan.read_text(encoding="utf-8"))
        doc["metros"][0]["origin"] = [1.5, 2.5]
        self.plan.write_text(json.dumps(doc), encoding="utf-8")

        r2 = self.named("a", "T-1")
        with mock.patch.object(simbin, "code_on", return_value="code-v1"), contextlib.redirect_stdout(io.StringIO()):
            picked = r2.select()
        self.assertEqual([r["id"] for r in picked], ["a"])
        self.assertTrue(r2.needs_build(picked[0]))
        shipped, calls, dl, cleared = self._run_region_once(r2, picked, gate_verdict="ship")
        self.assertEqual(shipped, ["a"])
        self.assertEqual(len(dl), 1)
        self.assertEqual(cleared, 1)
        self.assertIn("build_city", [name for name, _ in calls])

        # Mutated pack on disk goes to gate (does not rebuild); missing pack -> rebuilds
        with contextlib.redirect_stdout(io.StringIO()):
            r2.park("a", "gate: pop_vs_fua 2.0", streak=False)
        self.assertFalse(r2.needs_build(self.row_of("a")))
        (self.packs / "a.bin").write_bytes(b"repaired")
        self.assertFalse(r2.needs_build(self.row_of("a")))
        (self.packs / "a.bin").unlink()
        self.assertTrue(r2.needs_build(self.row_of("a")))

    def test_rebuild_retry_keeps_parked_row_already_rebuilt_for_task(self):
        make_pack(self.packs, "a")
        row = self.make_row("a", "parked", source={"rebuilt_for": "T-5931"}, gate_relax={"pop_vs_fua": "ok"})
        row["run"] = {"built_sha": pack_sha(self.packs, "a"), "built_on": simbin.row_inputs(row), "ran_on": "old"}
        self.write_plan([row])

        # Same task retry: kept parked, not reset, not backed up
        r = self.named("a", "T-5931")
        with mock.patch.object(r, "registry", return_value={"cities": []}), contextlib.redirect_stdout(io.StringIO()):
            picked = r.rebuild_rows(r.rows(), {})
        self.assertEqual([x["id"] for x in picked], ["a"])
        self.assertTrue(r.rebuilt_already(picked[0]))
        self.assertFalse(r.resets(picked[0]))

        # An intact pack survives a change of task.
        r_new = self.named("a", "T-9999")
        with mock.patch.object(r_new, "registry", return_value={"cities": []}), contextlib.redirect_stdout(io.StringIO()):
            picked2 = r_new.rebuild_rows(r_new.rows(), {})
        self.assertFalse(r_new.rebuilt_already(picked2[0]))
        self.assertFalse(r_new.resets(picked2[0]))

    def test_mixed_region_only_downloads_and_reads_todo_extracts(self):
        make_pack(self.packs, "b")
        ra = self.make_row("a", "planned", order=1, extracts=["e1", "e2"])
        rb = self.make_row("b", "parked", order=2, extracts=["e2", "e3"])
        rb["run"] = gate_record.built_record(self.packs, rb)
        self.write_plan([ra, rb])
        r = self.named("a,b", "T-1")
        shipped, calls, dl, _ = self._run_region_once(r, r.rows(), gate_verdict="ship")
        self.assertEqual(shipped, ["a", "b"])
        self.assertEqual(dl, [["e1", "e2"]])  # e3 (only used by no-build parked row b) never downloaded
        read_exs = [args[0] for name, args in calls if name == "@read_extract"]
        self.assertEqual(read_exs, ["e1", "e2"])

    def test_water_points_file_prevents_skip_and_missing_fails_parked_row(self):
        class FakeMask:
            def at(self, x, y):
                return pack_gate.np.array([True, True, False][:len(x)])

        hdr = {"origin": {"lon": 0.0, "lat": 0.0}, "water": {"extracts": ["test/tiny"]}}
        with mock.patch.object(pack_gate, "WORK", str(self.root / "data/work")), \
                mock.patch.object(pack_gate, "water_polygons", return_value=(None, ["test/tiny"])):
            # Legacy parked row with neither water_points.json nor .water.fgb -> FAIL, never SKIP
            res_missing = pack_gate.water_points(hdr, FakeMask(), None, city="a", row={"status": "parked"})
            self.assertIn("fail", res_missing)
            fig = {"read_pack": {"ok": True, "detail": "ok"}, "water": res_missing, "osm_mask": True,
                   "pop": 1000, "fua": None, "ghsl_pop": True, "ghsl": 1000, "kind": "zone", "area_km2": 100.0,
                   "jobs_per_resident": 0.4, "top_cell_jobs": 100, "top_cell_at": "0,0", "proxy_jobs": False,
                   "top_cell_jobs_share": 0.1, "top_zone_jobs_share": 0.1, "top_zone_at": "0,0",
                   "mean_commute_km": 10.0, "hospital": {"skip": "none"}, "osm": {"skip": "none"}}
            checks = pack_gate.checks_of("a", fig, None, None)
            wchk = next(c for c in checks if c["name"] == "water_points_in_water")
            self.assertEqual(wchk["status"], "FAIL")

            # With data/work/a.water_points.json on disk, water check runs even without .water.fgb
            (self.root / "data/work/a.water_points.json").write_text(
                json.dumps({"city": "a", "extracts": ["test/tiny"], "points": [[0.0, 0.0, 100.0], [0.01, 0.0, 100.0], [0.0, 0.01, 100.0]]}),
                encoding="utf-8",
            )
            res_ok = pack_gate.water_points(hdr, FakeMask(), None, city="a", row={"status": "parked"})
            self.assertAlmostEqual(res_ok["value"], 2 / 3)
            self.assertEqual(res_ok["n"], 3)

    def test_water_narrower_than_the_mask_keeps_is_not_asked_for(self):
        """docs/adding-a-city-by-hand.md "5. Check each pack": a 50 m mask drops water under 100 m wide."""
        class DryMask:
            def at(self, x, y):
                return pack_gate.np.zeros(len(x), bool)

        hdr = {"origin": {"lon": 0.0, "lat": 0.0}, "water": {"cell_m": 50.0, "min_width_m": 100.0}}
        k = pack_gate.math.degrees(1 / pack_gate.R_EARTH)
        widths = [90, 110, 110, 110]
        stored = {"points": [[2000 * i * k, 0.0, w / 2] for i, w in enumerate(widths)]}
        rivers = [shapely.box(2000 * i * k, 0, (2000 * i + w) * k, 1000 * k) for i, w in enumerate(widths)]
        with mock.patch.object(pack_gate, "WORK", str(self.root / "data/work")), \
                mock.patch.object(pack_gate, "water_polygons", return_value=(rivers, [])):
            for source in ("sampled", "stored"):
                if source == "stored":
                    (self.root / "data/work/a.water_points.json").write_text(json.dumps(stored), encoding="utf-8")
                with self.subTest(source=source):
                    res = pack_gate.water_points(hdr, DryMask(), None, city="a")
                    self.assertEqual([round(2 * r, -1) for r in res["points"][:, 2]], [110] * 3)
                    wide = pack_gate.water_points({**hdr, "water": {"min_width_m": 120.0}}, DryMask(), None, city="a")
                    self.assertEqual(wide, {"skip": "0 water polygons 120 m across in the outline"})
                    old = pack_gate.water_points({**hdr, "water": {}}, DryMask(), None, city="a")
                    self.assertEqual(old["n"], 4)

    def test_osm_sweep_finished_uses_needs_build(self):
        make_pack(self.packs, "a")
        make_pack(self.packs, "d")
        ra = self.make_row("a", "parked", extracts=["e_intact"])
        ra["run"] = gate_record.built_record(self.packs, ra)
        rb = self.make_row("b", "parked", extracts=["e_nopack"])
        rc = self.make_row("c", "planned", extracts=["e_failed"], run={"failed": {"stage": "build:routes"}})
        rd = self.make_row("d", "parked", extracts=["e_changed"])
        rd["run"] = gate_record.built_record(self.packs, rd)
        rd["origin"] = [9.0, 9.0]  # inputs changed since built_on -> still needs build
        rows = [ra, rb, rc, rd]
        with mock.patch.object(osm_sweep, "queue", return_value=([], {})):
            self.assertEqual(osm_sweep.finished(rows, rows, None, packs=self.packs), ["e_intact"])

    def test_setbuilt_bare_stamps_legacy_parked(self):
        make_pack(self.packs, "a")
        row = self.make_row("a", "parked")
        self.write_plan([row])
        doc = json.loads(self.plan.read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            changed = setbuilt.apply(doc, {"a"}, None, str(self.root))
        self.assertEqual(changed, 1)
        self.assertEqual(doc["metros"][0]["status"], "parked")
        self.assertEqual(doc["metros"][0]["run"]["built_sha"], pack_sha(self.packs, "a"))
        self.assertFalse(gate_record.needs_build(doc["metros"][0], self.packs))

    def test_needs_build_does_not_rehash_pack_and_ignores_order_and_hold_reason(self):
        make_pack(self.packs, "a")
        row = self.make_row("a", "parked")
        row["run"] = gate_record.built_record(self.packs, row)
        row["order"] = 99
        row["hold_reason"] = "note"
        with mock.patch.object(gate_record, "pack_sha", side_effect=AssertionError("must not hash")):
            self.assertFalse(gate_record.needs_build(row, self.packs))


if __name__ == "__main__":
    unittest.main()
