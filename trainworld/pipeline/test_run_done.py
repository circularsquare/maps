"""A run exits 0 only when it did what it was asked (T-5736: Uzbekistan's 36 rows and the Kurils' khd all parked, the run
exited 0 and the queue recorded both done); pack_gate exits 1 when a pack asked for parks.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_run_done.py
"""
import contextlib
import io
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools", HERE.parent / "checks"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import testroot  # noqa: E402
import world_run  # noqa: E402


def row(i, status, order):
    return {"id": i, "name": i.upper(), "status": status, "order": order, "units": {"x": [1]}, "origin": [0, 0]}


class RunEnd(unittest.TestCase):
    def setUp(self):
        root = testroot.make(self)
        (root / "pipeline").mkdir()
        rows = [row("tas", "shipped", 1), row("srv", "parked", 2), row("khd", "gated", 3), row("adj", "built", 4)]
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": rows}), encoding="utf-8")
        self.run = world_run.Run({"jobs": 1, "root": str(root)})

    def end(self, *a, **k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                self.run.end(*a, **k)
                code = 0
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    def test_forced_stop_recognizes_only_world_jobs(self):
        report = world_run.run_report
        for cmd in (*world_run.KINDS, "status"):
            with self.subTest(cmd=cmd), mock.patch.object(report.subprocess, "run") as invoke:
                invoke.return_value.stdout = json.dumps(dict(Name="python.exe", started="2026-12-14",
                                                            CommandLine=f"python.exe -I world_run.py {cmd} T-1 aa"))
                if cmd == "status":
                    with self.assertRaises(SystemExit):
                        report.kill_tree(100, "2026-12-15")
                    invoke.assert_called_once()
                    self.assertIn("New-Object Text.UTF8Encoding $false", invoke.call_args.args[0][-1])
                    self.assertEqual(invoke.call_args.kwargs.get("encoding"), "utf-8")
                else:
                    report.kill_tree(100, "2026-12-15")
                    self.assertEqual(invoke.call_args_list[0].kwargs.get("encoding"), "utf-8")
                    self.assertIn("New-Object Text.UTF8Encoding $false", invoke.call_args_list[0].args[0][-1])
                    self.assertEqual(invoke.call_args.args[0], ["taskkill", "/PID", "100", "/T", "/F"])

    def test_stop_between_solve_units_skips_market_and_freeze(self):
        run = self.run
        run.places = dict.fromkeys(("khd", "adj"))
        run.registry = lambda: {"cities": []}
        units = [{"members": [i]} for i in run.places]

        def solve(*args):
            world_run.run_report.stop([run.batch, "--root", str(run.root)], world_run.REAL)
            return True

        with run.start(), \
                mock.patch.object(run, "groups", return_value=units), \
                mock.patch.object(run, "live_unit", side_effect=lambda u: u), \
                mock.patch.object(run, "solve", side_effect=solve) as solved, \
                mock.patch.object(run, "market_step") as market, mock.patch.object(run, "step") as step:
            run.solve_places(["khd", "adj"], run.logs / "join")
            run.freeze()
            run.write_report(time.time())
        solved.assert_called_once()
        market.assert_not_called()
        step.assert_not_called()
        self.assertEqual(self.end(["khd"])[0], world_run.STOPPED)
        self.assertIn("stopped by ", (run.logs / "report.txt").read_text(encoding="utf-8"))

    def test_stop_between_fit_countries(self):
        import fit_board
        run = self.run

        def measure(cc, root):
            run.logs.mkdir(parents=True)
            (run.logs / "STOP").write_text("operator", encoding="utf-8")
            return {"country": cc}

        with mock.patch.dict(fit_board.os.environ, TW_BATCH_STOP=str(run.logs / "STOP")), \
                mock.patch.object(fit_board, "records", return_value=[]), \
                mock.patch.object(fit_board, "measure", side_effect=measure) as measured, \
                self.assertRaises(SystemExit) as exc:
            fit_board.measure_stale(run.root, only={"IT", "JP"})
        measured.assert_called_once_with("IT", run.root)
        self.assertEqual(exc.exception.code, world_run.STOPPED)

    def test_stop_at_start(self):
        self.run.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.run.stop_file.write_text("operator", encoding="utf-8")
        with self.assertRaises(SystemExit) as exc:
            self.run.may_start()
        self.assertEqual(exc.exception.code, world_run.STOPPED)
        self.assertIn("stopped by operator", world_run.run_report.end_body(self.run.report, self.run.logs, exc.exception.code))

    def test_every_row_asked_shipped_is_done(self):
        self.run.problem("a sim copy unlike HEAD", note=True)
        self.assertEqual(self.end(["tas"]), (0, ""))

    def test_a_parked_row_is_not_done(self):
        code, out = self.end(["tas", "srv"])
        self.assertEqual(code, 1)
        self.assertIn("not done: not shipped: srv parked", out)

    def test_a_problem_is_not_done_though_every_row_shipped(self):
        self.run.problem("routed drives not rebuilt")
        code, out = self.end(["tas"])
        self.assertEqual(code, 1)
        self.assertIn("1 problems", out)

    def test_a_failed_step_after_the_join_is_not_done_and_the_later_steps_run(self):
        def step(name, args, log):
            return name != "zone_outlines", 1, "bad shape"

        with mock.patch.object(self.run, "market_step", return_value=True), \
                mock.patch.object(self.run, "step", side_effect=step) as steps:
            self.run.publish([], [], self.run.logs / "join")
        self.assertEqual([c.args[0] for c in steps.call_args_list], ["realms", "zone_outlines", "zone_aliases", "place_index"])
        self.assertEqual(self.run.report["problems"],
                         ["coarse zone outlines not rebuilt (again: world_run.py step zone_outlines --jobs 1): bad shape"])
        self.assertEqual(self.end(["tas"])[0], 1)

    def test_build_wants_gated_or_further(self):
        self.assertEqual(self.end(["tas", "khd"], "gated")[0], 0)
        self.assertEqual(self.end(["khd", "adj"], "gated")[0], 1)

    def test_a_fault_exits_2_and_a_rebuild_left_short_3(self):
        code, out = self.end(["srv"], undo="restore.py T123 b --go")
        self.assertEqual(code, 3)
        self.assertIn("restore.py T123 b --go", out)
        self.run.report["fault"] = "the gate died"
        self.assertEqual(self.end(["tas"])[0], 2)

    def test_a_row_asked_for_that_is_not_a_plan_row_is_not_done(self):
        self.assertEqual(self.end(["zzz"])[0], 1)

    def test_light_pass_forwards_only_its_fit_step(self):
        import light_pass
        run = light_pass.Run.__new__(light_pass.Run)
        run.logs, run.jobs = self.run.root, 1
        before = run.logs / "fit-before.json"
        before.write_text("{}")
        log = run.logs / "fit.log"
        log.write_text(world_run.run_report.fit_line(["CH"]) + "\n", encoding="utf-8")

        def step(name, cmd, env=None):
            self.assertEqual(name, "fit")
            self.assertIn("settle", cmd)
            with log.open("a", encoding="utf-8") as f:
                print('RESULT {"fit_measured": ["IT"], "fit_held_job": ["IT"]}', file=f)

        with mock.patch.object(run, "step", side_effect=step), contextlib.redirect_stdout(io.StringIO()) as out:
            run.fit(before)
        self.assertFalse(before.exists())
        self.assertEqual(out.getvalue().strip(), world_run.run_report.fit_line(["IT"]))

    def test_tunisia_ships_while_switzerland_and_luxembourg_wait(self):
        with mock.patch.object(self.run, "commit_outputs"), \
                mock.patch.object(self.run, "step", return_value=(True, 1, {"fit_held_job": []})), \
                mock.patch.object(self.run, "rows", return_value=[row("tun", "shipped", 1)]):
            self.run.freeze()
            self.assertEqual(self.end(["tun"], undo="restore.py T1 b --go")[0], 0)
            self.assertNotIn("fit_held", self.run.report)

    def test_settle_reports_a_hold_even_if_another_run_delays_freeze(self):
        import freeze
        with mock.patch.object(freeze, "live_runs", return_value=["batch-other"]), \
                mock.patch.object(self.run, "step", return_value=(True, 1, {"fit_held_job": ["IT"]})) as step, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.run.freeze()
        step.assert_called_once()
        self.assertEqual(step.call_args.args[0], "fit_board")
        self.assertEqual(self.run.report["fit_held"], ["IT"])
        self.assertEqual(self.end(["tas"]), (0, ""))
        self.assertEqual(out.getvalue().count(world_run.run_report.fit_line(["IT"])), 1)
        self.assertIn("fit held: IT", world_run.run_report.end_body(self.run.report, self.run.logs))
        self.assertIn("undo", self.end(["tas"], undo="undo")[1])

    def test_failed_market_skips_both_and_failed_settle_skips_freeze(self):
        with mock.patch.object(self.run, "step", return_value=(False, 1, "broken")) as step:
            self.run.freeze()
            step.assert_called_once()
            self.assertEqual(self.end(["tas"])[0], 1)
            self.run.problem("market step failed")
            self.run.freeze()
            step.assert_called_once()

    def test_a_freeze_carrying_zones_is_a_note(self):
        mock.patch.object(self.run, "commit_outputs").start()
        mock.patch.object(self.run, "step", side_effect=[(True, 1, {"fit_held_job": []}), (True, 1, {"fit_held": []}),
                                                              (True, 1, {"carried": "carried 2 (oldest 0 days)"})]).start()
        self.addCleanup(mock.patch.stopall)
        with contextlib.redirect_stdout(io.StringIO()):
            self.run.freeze()
        self.assertEqual((self.end(["tas"])[0], len(self.run.report["notes"])), (0, 1))

    def test_stale_countries_are_refreshed_outside_the_freeze_step(self):
        with mock.patch.object(self.run, "step", side_effect=[(True, 1, {"fit_held_job": []}),
                                                              (False, 7200, "stopped after 120 minutes")]) as step:
            self.run.freeze()
        self.assertEqual([c.args[:2] for c in step.call_args_list], [("fit_board", step.call_args_list[0].args[1]),
                                                                     ("fit_board", ["refresh"])])
        self.assertIn("fit refresh failed", self.run.report["problems"][-1])

    def test_a_failed_step_never_takes_an_earlier_steps_result_from_a_shared_log(self):
        log = self.run.logs / "shared.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('RESULT {"fit_held_job": []}\n', encoding="utf-8")

        def crash(timeout=None):
            with log.open("a", encoding="utf-8") as f:
                f.write("Traceback (most recent call last):\nValueError: boom\n")
            return 1
        child = mock.Mock(wait=mock.Mock(side_effect=crash))
        with mock.patch.object(world_run.subprocess, "Popen", return_value=child), \
                contextlib.redirect_stdout(io.StringIO()):
            ok, _, res = self.run.step("fit_board", ["refresh"], log)
        self.assertFalse(ok)
        self.assertIn("ValueError: boom", res)



class RunTellEnd(unittest.TestCase):
    """T-6037: run end messages via inbox.send (every kind once; skipped for REBUILDQ_JOB, --dry, --root)."""

    def setUp(self):
        self.root = testroot.make(self)
        (self.root / "pipeline").mkdir()
        (self.root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": []}), encoding="utf-8")

    def _run(self, **opts):
        r = world_run.Run({"jobs": 1, "root": str(self.root), **opts})
        r.scratch = False  # simulate a live run while keeping paths inside self.root
        return r

    def test_tell_end_all_outcomes_and_skips(self):
        import inbox
        import twpaths
        sent = []
        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(inbox, "send", side_effect=sent.append), \
                mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("REBUILDQ_JOB", None)

            # done
            r = self._run()
            r.rec("tas", result="shipped")
            r.logs.mkdir(parents=True, exist_ok=True)
            (r.logs / "report.txt").write_text("ok\n", encoding="utf-8")
            r.tell_end(0)
            self.assertEqual(len(sent), 1)
            self.assertIn("done (1 shipped, 0 parked, 0 failed)", sent[-1])
            self.assertIn("report.txt", sent[-1])

            # not done (exit 1)
            r = self._run()
            r.rec("srv", result="parked")
            r.problem("routed drives not rebuilt")
            r.tell_end(1)
            self.assertEqual(len(sent), 2)
            self.assertIn("not done (exit 1; 0 shipped, 1 parked, 0 failed)", sent[-1])
            self.assertIn("routed drives not rebuilt", sent[-1])

            # refusal (SystemExit text)
            r = self._run()
            r.tell_end("refused, nothing changed: over disk cap")
            self.assertEqual(len(sent), 3)
            self.assertIn("refused: refused, nothing changed: over disk cap", sent[-1])

            # run fault (exit 2)
            r = self._run()
            r.report["fault"] = "the gate died"
            r.tell_end(2)
            self.assertEqual(len(sent), 4)
            self.assertIn("run fault (0 shipped, 0 parked, 0 failed): the gate died", sent[-1])

            # crash
            r = self._run()
            r.tell_end(None, RuntimeError("boom\nsecond line"))
            self.assertEqual(len(sent), 5)
            self.assertIn("crashed: RuntimeError: boom second line", sent[-1])
            self.assertNotIn("\n", sent[-1])

            # skipped when REBUILDQ_JOB is set
            with mock.patch.dict("os.environ", {"REBUILDQ_JOB": "job-1"}):
                self._run().tell_end(0)
            self.assertEqual(len(sent), 5)

            # skipped for scratch (--root) runs
            scratch_run = world_run.Run({"jobs": 1, "root": str(self.root)})
            self.assertTrue(scratch_run.scratch)
            scratch_run.tell_end(0)
            self.assertEqual(len(sent), 5)

            # skipped for non-main trees even when not scratch (review fix 2)
            with mock.patch.object(twpaths, "is_main", return_value=False):
                self._run().tell_end(0)
            self.assertEqual(len(sent), 5)

    def test_queue_gate_fault_alerts_before_region_join(self):
        import inbox
        import twpaths
        r = self._run()
        done = threading.Event()
        done.set()
        fault = world_run.RunFault("no result for Kauai\ngate crashed")
        with mock.patch.dict("os.environ", {"REBUILDQ_JOB": "job-1"}), \
                mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(inbox, "send") as send, \
                mock.patch.object(r, "gate", side_effect=fault), \
                self.assertRaises(world_run.RunFault) as caught:
            r.gate_chunks(3, ["kauai"], ["kauai"], done, threading.Event(), {"seconds": {}})
        self.assertIs(caught.exception, fault)
        self.assertTrue(r.stopping)
        send.assert_called_once_with(f"[world_run, automatic] batch {r.batch} (rq job-1): "
                                     f"region 3 gate fault: no result for Kauai gate crashed | logs {r.logs}")

    def test_queue_refusal_prints_its_own_end(self):
        r = self._run()
        with mock.patch.dict("os.environ", {"REBUILDQ_JOB": "job-1"}), \
                mock.patch.object(world_run, "Run", return_value=r), \
                mock.patch.object(r, "named", side_effect=SystemExit("unknown place")), \
                mock.patch.object(r, "tell") as tell, contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit):
                world_run.run_cli(r.o)
        tell.assert_not_called()
        self.assertEqual(world_run.run_report.last_end(out.getvalue().splitlines()), "refused: unknown place")

    def test_dry_run_sends_no_end_message(self):
        import inbox
        import twpaths
        sent = []
        r = self._run(kind="solve", dry=True)
        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(inbox, "send", side_effect=sent.append), \
                mock.patch.object(world_run, "Run", return_value=r), \
                mock.patch.object(r, "named", return_value=None), \
                mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("REBUILDQ_JOB", None)
            world_run.run_cli(r.o)
        self.assertEqual(sent, [])

    def test_early_refusal_calls_shared_before_inbox_import(self):
        """Check fix 4: Run.tell calls shared() before importing inbox so an early refusal reaches inbox.send."""
        import inbox
        import twpaths
        order = []
        orig_shared = world_run.shared

        def track_shared():
            order.append("shared")
            return orig_shared()

        def track_send(msg, **kw):
            order.append(("send", msg))

        r = self._run(kind="build")
        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(world_run, "shared", side_effect=track_shared), \
                mock.patch.object(inbox, "send", side_effect=track_send), \
                mock.patch.object(world_run, "Run", return_value=r), \
                mock.patch.object(r, "named", side_effect=SystemExit("unknown place")), \
                mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("REBUILDQ_JOB", None)
            with self.assertRaises(SystemExit):
                world_run.run_cli(r.o)
        self.assertEqual(len(order), 2)
        self.assertEqual(order[0], "shared")
        self.assertEqual(order[1][0], "send")
        self.assertIn("refused: unknown place", order[1][1])

    def test_messaging_error_never_masks_exit_code(self):
        """Review fix 1: a raising formatter or inbox import in tell_end prints to stderr and keeps the run's exit code."""
        import twpaths
        r = self._run()
        err_io = io.StringIO()
        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(world_run.run_report, "end_body", side_effect=RuntimeError("fmt broke")), \
                mock.patch.object(world_run, "Run", return_value=r), \
                mock.patch.object(r, "named", return_value=None), \
                mock.patch.dict("os.environ", {}, clear=False), \
                contextlib.redirect_stderr(err_io):
            import os
            os.environ.pop("REBUILDQ_JOB", None)
            world_run.run_cli(r.o)
        self.assertIn("world_run.tell_end failed", err_io.getvalue())

        err_io2 = io.StringIO()
        with mock.patch.object(twpaths, "is_main", return_value=True), \
                mock.patch.object(world_run.run_report, "end_body", side_effect=RuntimeError("fmt broke")), \
                mock.patch.object(world_run, "Run", return_value=r), \
                mock.patch.object(r, "named", side_effect=SystemExit(2)), \
                mock.patch.dict("os.environ", {}, clear=False), \
                contextlib.redirect_stderr(err_io2):
            with self.assertRaises(SystemExit) as ctx:
                world_run.run_cli(r.o)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("world_run.tell_end failed", err_io2.getvalue())


class GateExit(unittest.TestCase):
    def setUp(self):
        self.out = testroot.make(self) / "gate"
        import pack_gate
        self.pg = pack_gate
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(pack_gate, "registry", return_value={"tas": {}, "srv": {}}).start()
        verdict = {"tas": "ship", "srv": "park"}
        mock.patch.object(pack_gate, "run", side_effect=lambda c, *a: {"city": c, "verdict": verdict[c], "checks": []}).start()
        mock.patch.object(pack_gate, "summary", side_effect=lambda r: r["city"]).start()

    def gate(self, *ids):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                self.pg.main([*ids, "--no-rust", "--out", str(self.out)])
                return 0
            except SystemExit as e:
                return e.code

    def test_ship_passes_and_park_or_unregistered_fails(self):
        self.assertEqual(self.gate("tas"), 0)
        self.assertEqual(self.gate("tas", "srv"), 1)
        self.assertEqual(self.gate("tas", "zzz"), 1)
        self.assertTrue((self.out / "srv.json").exists())  # the verdict file is written whatever the exit


if __name__ == "__main__":
    unittest.main()
