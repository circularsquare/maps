"""T-5932: a gate fault costs one small chunk, not a region.

Invariants:
- Gate chunks are capped at GATE_CHUNK (>= 1) even after builds end (when all rows are already built).
- Because pack_gate writes verdict files only at the end (after other_packs_changed), a gate fault
  costs at most one chunk: earlier chunks stay gated, and the next run gates only the remaining rows.
  As a cheap guard if pack_gate dies during its write loop, gate_held still applies any complete
  verdict files already on disk and leaves missing or truncated ones built.
- A Vite or busy-port failure mid-gate unregisters the chunk and raises RunFault (so the run
  writes a report) instead of leaving rows registered or dying on SystemExit.

    venv\\Scripts\\python.exe -m unittest trainworld/pipeline/test_gate_chunks.py
"""
import contextlib
import io
import json
import socket
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools", HERE.parent / "checks"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import gate_record  # noqa: E402
import pack_gate  # noqa: E402
import testroot  # noqa: E402
import world_run  # noqa: E402


def make_pack(packs, cid, body="built"):
    raw = f"{body} {cid}".encode("utf-8")
    (packs / f"{cid}.json").write_text(
        json.dumps({"arrays": [{"name": "pop", "dtype": "u8", "offset": 0, "count": len(raw)}], "gravity": {}}),
        encoding="utf-8",
    )
    (packs / f"{cid}.bin").write_bytes(raw)
    for ext in (".boundary.geojson", ".places.json", ".market.json"):
        (packs / f"{cid}{ext}").write_text("{}", encoding="utf-8")


def write_verdict(gd, cid, verdict="ship", browser=None, fails=None):
    gd.mkdir(parents=True, exist_ok=True)
    checks = list(fails or [])
    if verdict == "park" and not checks:
        checks = [{"name": "pop_vs_fua", "status": "FAIL", "value": 2.0}]
    doc = {"city": cid, "verdict": verdict, "gated": "2026-12-09T00:00:00", "checks": checks}
    if browser is not None:
        doc["browser"] = browser
    (gd / f"{cid}.json").write_text(json.dumps(doc), encoding="utf-8")


class GateChunksTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        for d in ("pipeline", "app/src/game", "data/packs", "data/work", "osm"):
            (self.root / d).mkdir(parents=True)
        self.packs = self.root / "data/packs"
        self.plan = self.root / "pipeline/world_plan.json"
        self.reg = self.root / "app/src/game/registry.json"
        (self.root / "pipeline/borders.json").write_text(json.dumps({"seamless": []}), encoding="utf-8")
        self.reg.write_text(json.dumps({"cities": []}), encoding="utf-8")

    def setup_built_rows(self, n):
        rows = []
        for k in range(n):
            cid = f"r{k:02d}"
            make_pack(self.packs, cid)
            row = {"id": cid, "name": cid.upper(), "iso2": "ZZ", "status": "built", "order": k + 1,
                   "units": {"u": [k + 1]}, "origin": [0, 0], "people": 1e5, "archetype": "x",
                   "extracts": ["test/tiny"], "run": {}}
            row["run"] = gate_record.built_record(self.packs, row)
            rows.append(row)
        self.plan.write_text(json.dumps({"metros": rows}), encoding="utf-8")
        return rows

    def statuses(self):
        return {r["id"]: r["status"] for r in json.loads(self.plan.read_text(encoding="utf-8"))["metros"]}

    def registered(self):
        return [c["id"] for c in json.loads(self.reg.read_text(encoding="utf-8"))["cities"]]

    def _register_ids(self, ids):
        doc = json.loads(self.reg.read_text(encoding="utf-8"))
        have = {c["id"] for c in doc["cities"]}
        for i in ids:
            if i not in have:
                doc["cities"].append({"id": i})
                have.add(i)
        self.reg.write_text(json.dumps(doc), encoding="utf-8")

    def _unregister_ids(self, ids):
        drop = set(ids)
        doc = json.loads(self.reg.read_text(encoding="utf-8"))
        doc["cities"] = [c for c in doc["cities"] if c["id"] not in drop]
        self.reg.write_text(json.dumps(doc), encoding="utf-8")

    def test_named_build_keeps_intact_packs_for_gating(self):
        rows = self.setup_built_rows(3)
        rows[1]["status"], rows[2]["status"] = "parked", "gated"
        self.plan.write_text(json.dumps(dict(metros=rows)))
        run = world_run.Run(dict(kind="build", root=self.root, rebuild="T-6646", rows="r00,r01,r02"))
        run.places = {r["id"]: r for r in rows}
        kept = run.claim(run.select())
        self.assertEqual([r["status"] for r in kept], ["built", "parked", "gated"])
        self.assertFalse(any(run.needs_build(r) for r in kept))

    def test_c1_already_built_region_gates_in_fixed_chunks(self):
        self.setup_built_rows(12)
        run = world_run.Run({"jobs": 1, "root": str(self.root), "no_join": True})
        chunks = []

        def fake_gate(ids, L):
            chunks.append(list(ids))
            return list(ids)

        with mock.patch.object(world_run, "GATE_CHUNK", 5), \
                mock.patch.object(world_run, "REAL", self.root), \
                mock.patch.object(run, "gate", side_effect=fake_gate), \
                contextlib.redirect_stdout(io.StringIO()):
            shipped = run.run_regions([run.rows()])
        self.assertEqual([len(c) for c in chunks], [5, 5, 2])
        self.assertEqual(shipped, [f"r{k:02d}" for k in range(12)])

    def test_c2_fault_costs_one_chunk_and_rerun_gates_only_the_rest(self):
        self.setup_built_rows(12)
        all_ids = [f"r{k:02d}" for k in range(12)]
        gated_chunks_run1 = []

        def make_run(no_join=True):
            r = world_run.Run({"jobs": 1, "root": str(self.root), "countries": "ZZ", "limit": 100, "no_join": no_join})
            r.code = "code-v1"
            return r

        # Run 1: chunk 1 (r00..r04) completes (4 ship, 1 park); chunk 2 (r05..r09) crashes mid-gate
        # before pack_gate reaches its write loop, so zero verdict files exist for chunk 2.
        r1 = make_run()

        def fake_step_run1(name, args, log, **kw):
            if name == "register":
                self._register_ids([a for a in args if a in all_ids])
                return True, 0, "ok"
            if name == "pack_gate" and "--out" in args:
                gd = Path(args[args.index("--out") + 1])
                chunk = [a for a in args if a in all_ids]
                gated_chunks_run1.append(chunk)
                if len(gated_chunks_run1) == 1:
                    for cid in chunk[:-1]:
                        write_verdict(gd, cid, "ship")
                    write_verdict(gd, chunk[-1], "park")
                    return True, 0, "ok"
                return False, 1, "killed mid-gate"
            return True, 0, "ok"

        with mock.patch.object(world_run, "GATE_CHUNK", 5), \
                mock.patch.object(world_run, "REAL", self.root), \
                mock.patch.object(r1, "freeze_sim"), \
                mock.patch.object(r1, "build_everyday", return_value=None), \
                mock.patch.object(r1, "country_inputs"), \
                mock.patch.object(r1, "check_sim"), \
                mock.patch.object(r1, "step", side_effect=fake_step_run1), \
                mock.patch.object(r1, "unregister", side_effect=self._unregister_ids), \
                mock.patch.object(r1, "write_report") as wr1, \
                contextlib.redirect_stdout(io.StringIO()):
            r1.run_rows(r1.rows())

        self.assertEqual(gated_chunks_run1, [all_ids[:5], all_ids[5:10]])
        self.assertIn("fault", r1.report)
        self.assertIn("r05 r06 r07 r08 r09", r1.report["fault"])
        wr1.assert_called_once()

        st1 = self.statuses()
        for cid in all_ids[:4]:
            self.assertEqual(st1[cid], "gated", cid)
        self.assertEqual(st1["r04"], "parked")
        for cid in all_ids[5:]:
            self.assertEqual(st1[cid], "built", cid)
        self.assertEqual(sorted(self.registered()), all_ids[:4])

        # Run 2: gates ONLY the remaining 7 built rows (r05..r11) in chunks of [5, 2], never r00..r04
        r2 = make_run()
        gated_chunks_run2 = []

        def fake_step_run2(name, args, log, **kw):
            if name == "register":
                self._register_ids([a for a in args if a in all_ids])
                return True, 0, "ok"
            if name == "pack_gate" and "--out" in args:
                gd = Path(args[args.index("--out") + 1])
                chunk = [a for a in args if a in all_ids]
                gated_chunks_run2.append(chunk)
                for cid in chunk:
                    write_verdict(gd, cid, "ship")
                return True, 0, "ok"
            return True, 0, "ok"

        with mock.patch.object(world_run, "GATE_CHUNK", 5), \
                mock.patch.object(world_run, "REAL", self.root), \
                mock.patch.object(world_run, "simbin_mod") as sbm, \
                mock.patch.object(r2, "freeze_sim"), \
                mock.patch.object(r2, "build_everyday", return_value=None), \
                mock.patch.object(r2, "country_inputs"), \
                mock.patch.object(r2, "check_sim"), \
                mock.patch.object(r2, "step", side_effect=fake_step_run2), \
                mock.patch.object(r2, "unregister", side_effect=self._unregister_ids), \
                mock.patch.object(r2, "write_report"), \
                contextlib.redirect_stdout(io.StringIO()):
            sbm.return_value.code_on.return_value = "code-v1"
            picked = r2.select()
            r2.run_rows(picked)

        self.assertEqual(gated_chunks_run2, [all_ids[5:10], all_ids[10:12]])
        self.assertNotIn("fault", r2.report)
        st2 = self.statuses()
        for cid in all_ids[:4] + all_ids[5:]:
            self.assertEqual(st2[cid], "gated", cid)
        self.assertEqual(st2["r04"], "parked")
        self.assertEqual(sorted(self.registered()), all_ids[:4] + all_ids[5:])

    def test_partial_write_guard_applies_complete_verdicts_only(self):
        self.setup_built_rows(4)
        ids = ["r00", "r01", "r02", "r03"]
        run = world_run.Run({"jobs": 1, "root": str(self.root)})

        def fake_step(name, args, log, **kw):
            if name == "register":
                self._register_ids(ids)
                return True, 0, "ok"
            if name == "pack_gate" and "--out" in args:
                gd = Path(args[args.index("--out") + 1])
                write_verdict(gd, "r00", "ship")
                write_verdict(gd, "r01", "park")
                (gd / "r02.json").write_text('{"city": "r02", "verdict":', encoding="utf-8")  # truncated
                return False, 1, "died writing verdicts"
            return True, 0, "ok"

        with mock.patch.object(run, "check_sim"), \
                mock.patch.object(run, "step", side_effect=fake_step), \
                mock.patch.object(run, "unregister", side_effect=self._unregister_ids), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault) as ctx:
                run.gate_held(ids, self.root / "L")
        self.assertIn("r02 r03", str(ctx.exception))
        self.assertEqual(self.statuses(), {"r00": "gated", "r01": "parked", "r02": "built", "r03": "built"})
        self.assertEqual(self.registered(), ["r00"])

    def test_browser_fault_unregisters_all_and_parks_none_even_with_missing_result(self):
        self.setup_built_rows(4)
        ids = ["r00", "r01", "r02", "r03"]
        run = world_run.Run({"jobs": 1, "root": str(self.root)})
        run.browser = True

        def fake_step(name, args, log, **kw):
            if name == "register":
                self._register_ids(ids)
                return True, 0, "ok"
            if name == "pack_gate" and "--out" in args:
                gd = Path(args[args.index("--out") + 1])
                for cid in ids[:3]:
                    write_verdict(gd, cid, "park", browser={"pass": False, "sig": "blank map"})
                # r03 has no result file
                return False, 1, "browser died"
            return True, 0, "ok"

        with mock.patch.object(run, "check_sim"), \
                mock.patch.object(run, "start_vite", return_value="http://localhost:6199"), \
                mock.patch.object(run, "stop_vite"), \
                mock.patch.object(run, "vite_error", return_value=None), \
                mock.patch.object(run, "step", side_effect=fake_step), \
                mock.patch.object(run, "unregister", side_effect=self._unregister_ids), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault) as ctx:
                run.gate_held(ids, self.root / "L")
        self.assertIn("browser check failed the same way", str(ctx.exception))
        self.assertEqual(self.statuses(), {i: "built" for i in ids})
        self.assertEqual(self.registered(), [])

    def test_c4_vite_start_and_busy_port_mid_gate_unregister_and_raise_runfault(self):
        self.setup_built_rows(2)
        ids = ["r00", "r01"]

        # 1) Busy port during start_vite raises RunFault (not SystemExit) and unregisters the chunk
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        port = srv.getsockname()[1]
        try:
            run = world_run.Run({"jobs": 1, "root": str(self.root), "port": port})
            run.browser = True
            # Startup check_port() still raises SystemExit
            with self.assertRaises(SystemExit):
                run.check_port()

            def fake_step(name, args, log, **kw):
                if name == "register":
                    self._register_ids(ids)
                return True, 0, "ok"

            with mock.patch.object(run, "check_sim"), \
                    mock.patch.object(run, "step", side_effect=fake_step), \
                    mock.patch.object(run, "unregister", side_effect=self._unregister_ids), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(world_run.RunFault) as ctx:
                    run.gate_held(ids, self.root / "L")
            self.assertIn("already taken", str(ctx.exception))
            self.assertEqual(self.statuses(), {"r00": "built", "r01": "built"})
            self.assertEqual(self.registered(), [])

            # 2) Any other start_vite RunFault also unregisters the chunk and lets run_rows write a report
            run2 = world_run.Run({"jobs": 1, "root": str(self.root), "port": port, "no_join": True})
            run2.browser = True
            with mock.patch.object(world_run, "REAL", self.root), \
                    mock.patch.object(run2, "freeze_sim"), \
                    mock.patch.object(run2, "freeze_app"), \
                    mock.patch.object(run2, "build_everyday", return_value=None), \
                    mock.patch.object(run2, "country_inputs"), \
                    mock.patch.object(run2, "check_sim"), \
                    mock.patch.object(run2, "start_vite", side_effect=world_run.RunFault("Vite did not start")), \
                    mock.patch.object(run2, "step", side_effect=fake_step), \
                    mock.patch.object(run2, "unregister", side_effect=self._unregister_ids), \
                    mock.patch.object(run2, "write_report") as wr, \
                    contextlib.redirect_stdout(io.StringIO()):
                run2.run_rows(run2.rows())
            wr.assert_called_once()
            self.assertIn("Vite did not start", run2.report.get("fault", ""))
            self.assertEqual(self.registered(), [])
            self.assertEqual(self.statuses(), {"r00": "built", "r01": "built"})
        finally:
            srv.close()

    def test_pack_gate_writes_verdict_atomically(self):
        make_pack(self.packs, "a")
        out_dir = self.root / "gate"
        reg = {"a": {"id": "a"}}
        with mock.patch.object(pack_gate, "PACKS", str(self.packs)), \
                mock.patch.object(pack_gate, "registry", return_value=reg), \
                mock.patch.object(pack_gate, "run", return_value={"city": "a", "verdict": "ship", "checks": []}), \
                contextlib.redirect_stdout(io.StringIO()):
            pack_gate.main(["a", "--no-rust", "--out", str(out_dir)])
        self.assertTrue((out_dir / "a.json").exists())
        self.assertFalse((out_dir / "a.json.part").exists())
        self.assertEqual(json.loads((out_dir / "a.json").read_text(encoding="utf-8"))["verdict"], "ship")


if __name__ == "__main__":
    unittest.main()
