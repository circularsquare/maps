"""T-5930: a run step failing never parks rows; parked is set only by a gate or re-gate FAIL on the row's own checks.

    venv\\Scripts\\python.exe -m unittest trainworld/pipeline/test_run_no_park.py
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools", HERE.parent / "checks"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import built_dirs  # noqa: E402
import merge_cells  # noqa: E402
import pack_gate  # noqa: E402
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


class RunNoPark(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        for d in ("pipeline", "app/src/game", "data/packs", "data/work", "osm"):
            (self.root / d).mkdir(parents=True)
        self.packs = self.root / "data/packs"
        self.plan = self.root / "pipeline/world_plan.json"
        self.reg = self.root / "app/src/game/registry.json"
        (self.root / "pipeline/borders.json").write_text(json.dumps({"seamless": []}), encoding="utf-8")

    def setup_rows(self, specs):
        rows, cities = [], []
        for n, (cid, status) in enumerate(specs, 1):
            make_pack(self.packs, cid)
            run = {"gate_sha": pack_sha(self.packs, cid), "gated": "2026-12-09T00:00:00"} if status == "gated" else {}
            rows.append({"id": cid, "name": cid.upper(), "iso2": "ZZ", "status": status, "order": n,
                         "units": {"u": [1]}, "origin": [0, 0], "people": 1e5, "archetype": "x",
                         "extracts": ["test/tiny"], "run": run})
            if status in ("gated", "shipped"):
                cities.append({"id": cid})
        self.plan.write_text(json.dumps({"metros": rows}), encoding="utf-8")
        self.reg.write_text(json.dumps({"cities": cities}), encoding="utf-8")
        return world_run.Run({"jobs": 1, "root": str(self.root)})

    def statuses(self):
        return {r["id"]: r["status"] for r in json.loads(self.plan.read_text(encoding="utf-8"))["metros"]}

    def row_of(self, cid):
        return next(r for r in json.loads(self.plan.read_text(encoding="utf-8"))["metros"] if r["id"] == cid)

    def test_a1_merge_cells_fail_in_solve_faults_and_leaves_all_three_gated(self):
        r = self.setup_rows([("a", "gated"), ("b", "gated"), ("c", "gated")])
        res9 = built_dirs.res9(self.root)
        res9.mkdir(parents=True)
        for cid in "abc":
            make_pack(res9, cid)

        def fake_step(name, args, log, **kw):
            if name == "merge_cells" and "--undo" not in args:
                return False, 1, "merge_cells merge: 1 of 3 failed (b): assert"
            return True, 0, "ok"

        with mock.patch.object(r, "step", side_effect=fake_step), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault) as ctx:
                r.solve({"name": "u1", "members": ["a", "b", "c"], "fixed": []}, ["a", "b", "c"], self.root / "L")
        self.assertIn("merge_cells failed", str(ctx.exception))
        self.assertEqual(self.statuses(), {"a": "gated", "b": "gated", "c": "gated"})

    def test_a3_own_regate_fail_parks_only_that_member_and_older_fail_holds(self):
        r = self.setup_rows([("a", "gated"), ("b", "gated"), ("c", "gated"), ("old", "shipped")])

        def regate_step(bad_ids):
            def fake_step(name, args, log, **kw):
                if name == "pack_gate" and "--out" in args:
                    gd = Path(args[args.index("--out") + 1])
                    gd.mkdir(parents=True, exist_ok=True)
                    for i in [x for x in args if x in ("a", "b", "c", "old")]:
                        fail = i in bad_ids
                        (gd / f"{i}.json").write_text(json.dumps({
                            "city": i, "verdict": "park" if fail else "ship",
                            "checks": [{"name": "mean_commute_km", "status": "FAIL", "value": 99}] if fail else [],
                        }), encoding="utf-8")
                return True, 0, "ok"
            return fake_step

        # Only b fails its own re-gate check -> only b parks, a and c returned as retry
        with mock.patch.object(r, "step", side_effect=regate_step({"b"})), \
                mock.patch.object(r, "unregister") as unreg, contextlib.redirect_stdout(io.StringIO()):
            parked, retry, held = r.solve({"name": "u1", "members": ["a", "b", "c"], "fixed": []}, ["a", "b", "c"], self.root / "L")
        self.assertEqual((parked, retry, held), (["b"], ["a", "c"], []))
        unreg.assert_called_once_with(["b"])
        self.assertEqual(self.statuses()["b"], "parked")
        self.assertEqual((self.statuses()["a"], self.statuses()["c"]), ("gated", "gated"))

        # Older member fails -> held (not RunFault, not parked), problem recorded
        with mock.patch.object(r, "step", side_effect=regate_step({"old"})), \
                mock.patch.object(r, "unregister") as unreg, contextlib.redirect_stdout(io.StringIO()):
            parked, retry, held = r.solve({"name": "u1", "members": ["a", "c", "old"], "fixed": []}, ["a", "c"], self.root / "L")
        self.assertEqual((parked, retry, held), ([], [], ["a", "c"]))
        unreg.assert_not_called()
        self.assertEqual((self.statuses()["a"], self.statuses()["c"]), ("gated", "gated"))
        self.assertEqual(len(r.report.get("problems", [])), 1)

        # Second solve fails on a -> only a parks, c held (not RunFault, not parked)
        with mock.patch.object(r, "step", side_effect=regate_step({"a"})), \
                mock.patch.object(r, "unregister") as unreg, contextlib.redirect_stdout(io.StringIO()):
            parked, retry, held = r.solve({"name": "u1", "members": ["a", "c"], "fixed": []}, ["a", "c"], self.root / "L", again=True)
        self.assertEqual((parked, retry, held), (["a"], [], ["c"]))
        unreg.assert_called_once_with(["a"])
        self.assertEqual((self.statuses()["a"], self.statuses()["c"]), ("parked", "gated"))
        self.assertEqual(len(r.report.get("problems", [])), 2)

    def test_f1_missing_vite_file_at_join_unregisters_and_reverts_to_built(self):
        r = self.setup_rows([("t9a", "gated")])
        (self.packs / "t9a.market.json").unlink()
        with mock.patch.object(r, "seams", return_value=[]), \
                mock.patch.object(r, "step", return_value=(True, 0, [])), \
                mock.patch.object(r, "market_step"), \
                mock.patch.object(r, "unregister") as unreg, contextlib.redirect_stdout(io.StringIO()):
            r.join(["t9a"], self.root / "L")
        unreg.assert_called_once_with(["t9a"])
        self.assertEqual(self.statuses()["t9a"], "built")
        self.assertEqual(self.row_of("t9a")["run"]["failed"]["stage"], "join")

    def test_presolve_rates_failure_raises_runfault_and_drops_the_stage(self):
        r = self.setup_rows([("t9a", "gated")])
        r.everyday = Path("fake_everyday.exe")

        def fake_step(name, args, log, **kw):
            if name == "pack_gate" and args[0] == "rates":
                return False, 1, "rates timed out"
            return True, 0, []

        with mock.patch.object(r, "step", side_effect=fake_step), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault) as ctx:
                r.solve({"name": "u1", "members": ["t9a"], "fixed": []}, ["t9a"], self.root / "L")
        self.assertIn("pre-solve rates failed", str(ctx.exception))
        self.assertFalse(world_run.solve_stage.path(self.root, "u1").exists())
        self.assertEqual(self.statuses()["t9a"], "gated")

    def test_a4_a5_groups_snapshot_register_fail_raise_runfault_no_park(self):
        r = self.setup_rows([("a", "gated"), ("b", "built")])
        with mock.patch.object(r, "step", return_value=(False, 1, "boom")), \
                mock.patch.object(r, "seams", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault):
                r.join(["a"], self.root / "L")
        self.assertEqual(self.statuses()["a"], "gated")

        # A5 snapshot fail
        with mock.patch.object(r, "step", return_value=(False, 1, "snap err")), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault):
                r.gate_held(["b"], self.root / "L")
        self.assertEqual(self.statuses()["b"], "built")

        # A5 register fail
        calls = [(True, 0, "ok"), (False, 1, "reg err")]
        with mock.patch.object(r, "step", side_effect=calls), \
                mock.patch.object(r, "unregister") as unreg, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault):
                r.gate_held(["b"], self.root / "L")
        unreg.assert_called_once_with(["b"])
        self.assertEqual(self.statuses()["b"], "built")

        # register_gated non-compile fail raises RunFault and keeps row gated
        self.reg.write_text(json.dumps({"cities": []}), encoding="utf-8")
        with mock.patch.object(r, "step", return_value=(False, 1, "missing world_field.npz")), \
                mock.patch.object(r, "unregister") as unreg, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault) as ctx:
                r.register_gated(["a"], self.root / "L")
        self.assertIn("register failed", str(ctx.exception))
        unreg.assert_called_once_with(["a"])
        self.assertEqual(self.statuses()["a"], "gated")

    def test_a7_build_failure_records_run_failed_keeps_status_and_triggers_streak_and_skip_unchanged(self):
        r = self.setup_rows([("t9a", "planned"), ("t9b", "planned"), ("t9c", "planned")])
        r.o["rows"] = "t9a,t9b,t9c"
        with mock.patch.object(r, "step", return_value=(False, 1, "KeyError: 42")), \
                mock.patch.object(world_run.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            for row in r.rows():
                r.build_row(row)
        self.assertEqual(self.statuses(), {"t9a": "planned", "t9b": "planned", "t9c": "planned"})
        self.assertEqual(self.row_of("t9a")["run"]["failed"]["stage"], "build:build")
        self.assertIn("ran_on", self.row_of("t9a")["run"]["failed"])
        self.assertTrue(r.stopping)  # T-775 three in a row still stops
        # T-5719: unchanged failed rows are skipped in --rows, --countries and --limit until --retry-unchanged
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(r.select(), [])
            r.o.pop("rows")
            r.o["countries"] = "ZZ"
            self.assertEqual(r.select(), [])
            r.o.pop("countries")
            r.o["limit"] = 10
            self.assertEqual(r.select(), [])

    def test_merge_cells_run_many_keeps_going_and_names_all_failed(self):
        ran = []

        def fake_run(cid, **kw):
            ran.append(cid)
            if cid in ("b", "d"):
                raise AssertionError(f"bad {cid}")

        out = io.StringIO()
        with mock.patch.object(merge_cells, "run", side_effect=fake_run), contextlib.redirect_stdout(out):
            failed = merge_cells.run_many(["a", "b", "c", "d"])
        self.assertEqual(ran, ["a", "b", "c", "d"])
        self.assertEqual(list(failed), ["b", "d"])
        self.assertIn("2 of 4 failed (b d)", out.getvalue())

    def test_a2_other_packs_changed_ends_gate_with_no_verdict(self):
        make_pack(self.packs, "newp")
        make_pack(self.packs, "fixp")
        snap = self.root / "snap.json"
        out_dir = self.root / "gate"
        reg = {"newp": {"id": "newp"}, "fixp": {"id": "fixp"}}
        with mock.patch.object(pack_gate, "PACKS", str(self.packs)), \
                mock.patch.object(pack_gate, "registry", return_value=reg), \
                mock.patch.object(pack_gate, "run", return_value={"city": "newp", "verdict": "ship", "checks": []}), \
                contextlib.redirect_stdout(io.StringIO()):
            pack_gate._hashes.clear()
            pack_gate.snapshot(str(snap))
            # Mutate the fixed pack outside the gated ids
            (self.packs / "fixp.bin").write_text("tampered", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                pack_gate.main(["newp", "--no-rust", "--since", str(snap), "--out", str(out_dir)])
        self.assertIn("other packs changed since snapshot, no verdict", str(ctx.exception))
        self.assertIn("fixp", str(ctx.exception))
        self.assertFalse((out_dir / "newp.json").exists())

    def test_first_short_row_sends_once_across_park_and_fail(self):
        """T-6037: a park then a fail send only one 'first row short' message."""
        import inbox
        import twpaths
        r = self.setup_rows([("a", "built"), ("b", "planned")])
        r.scratch = False
        sent = []
        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(inbox, "send", side_effect=sent.append), contextlib.redirect_stdout(io.StringIO()):
            r.park("a", "gate: mean_commute_km FAIL")
            r.fail_row("b", "build:routes", "KeyError: 42")
        self.assertEqual(len(sent), 1)
        self.assertIn("first row short: a PARKED: gate: mean_commute_km FAIL", sent[0])

    def test_concurrent_short_row_sends_once_and_outside_lock(self):
        """T-6037 check fix 1: concurrent park/fail_row check-and-set under self.lock and send outside it."""
        import inbox
        import threading
        import twpaths
        r = self.setup_rows([("a", "built"), ("b", "planned")])
        r.scratch = False
        sent, lock_free_in_send = [], []
        barrier = threading.Barrier(2)

        def fake_send(msg, **kw):
            free = r.lock.acquire(blocking=False)
            if free:
                r.lock.release()
            lock_free_in_send.append(free)
            sent.append(msg)

        def worker(cid, word):
            barrier.wait()
            r.short_row(cid, word, f"reason {cid}")

        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(inbox, "send", side_effect=fake_send), contextlib.redirect_stdout(io.StringIO()):
            t1 = threading.Thread(target=worker, args=("a", "PARKED"))
            t2 = threading.Thread(target=worker, args=("b", "FAILED (build)"))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        self.assertEqual(len(sent), 1)
        self.assertEqual(lock_free_in_send, [True])


if __name__ == "__main__":
    unittest.main()
