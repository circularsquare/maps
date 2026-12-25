"""T-5500: agent run lists (gemini_agent.run_rows / list_runs) and handoff.py's runs, landing, 8800 and --wake lines.
    python -m unittest trainworld/tools/test_orch_status.py"""
import contextlib
import http.server
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gemini_agent  # noqa: E402
import handoff  # noqa: E402

NOW = time.mktime(time.strptime("2026-12-05 12:00:00", "%Y-%m-%d %H:%M:%S"))


def stamp(hours_ago):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(NOW - hours_ago * 3600))


class RunsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, name, status, hours_ago, pid):
        d = self.dir / f"{name}-run"
        d.mkdir()
        (d / "state.json").write_text(json.dumps({"name": name, "status": status, "started": stamp(hours_ago),
                                                  "pid": pid, "tree": name, "task": "T-1"}), encoding="utf-8")


class RunRowsTest(RunsCase):
    def setUp(self):
        super().setUp()
        self.add("live-old", "running", 50, 11)       # alive, started long ago: shown
        self.add("ghost-old", "running", 50, 12)      # dead runner, long ago: left out by default
        self.add("ghost-new", "running", 2, 13)       # dead runner, recent: shown as dead?
        self.add("done-new", "done", 1, 14)
        self.add("done-old", "done", 30, 15)
        self.alive = mock.patch.object(gemini_agent.run_history, "same_process", side_effect=lambda pid, *_: int(pid) == 11)
        self.alive.start()

    def tearDown(self):
        self.alive.stop()
        super().tearDown()

    def test_default_is_live_plus_last_day_in_start_order(self):
        rows, left = gemini_agent.run_rows(self.dir, now_t=NOW)
        self.assertEqual([r["name"] for r in rows], ["live-old", "ghost-new", "done-new"])
        self.assertEqual([r["state"] for r in rows], ["running", "dead?", "done"])
        self.assertEqual(left, 2)

    def test_all_keeps_everything_and_marks_dead_runners(self):
        rows, left = gemini_agent.run_rows(self.dir, all_=True, now_t=NOW)
        self.assertEqual(left, 0)
        self.assertEqual({r["name"]: r["state"] for r in rows}["ghost-old"], "dead?")
        self.assertEqual(len(rows), 5)

    def test_list_caps_lines_and_says_how_many_are_hidden(self):
        with mock.patch.object(gemini_agent, "LIST_CAP", 2), \
                mock.patch.object(gemini_agent, "run_rows", return_value=gemini_agent.run_rows(self.dir, now_t=NOW)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                gemini_agent.list_runs(self.dir)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("ghost-new"))
        self.assertEqual(lines[-1], "3 older run(s) not shown: list --all")

    def test_unreadable_start_is_kept_only_while_live(self):
        (self.dir / "x").mkdir()
        (self.dir / "x" / "state.json").write_text(json.dumps({"name": "x", "status": "done"}), encoding="utf-8")
        rows, _ = gemini_agent.run_rows(self.dir, now_t=NOW)
        self.assertNotIn("x", [r["name"] for r in rows])


class WorkerLinesTest(unittest.TestCase):
    ROWS = [("gemini", {"name": "w1", "task": "T-1", "tree": "w1", "pid": 100, "state": "running", "t": NOW - 600}),
            ("claude", {"name": "w2", "task": None, "tree": "w2", "pid": 200, "state": "dead?", "t": NOW - 60})]

    def test_twin_pids_and_dead_runner(self):
        procs = ["99 c:/maps/venv/scripts/python.exe trainworld/tools/gemini_agent.py run w1 --brief b",
                 "100 c:/python/python.exe trainworld/tools/gemini_agent.py run w1 --brief b",
                 "300 c:/maps/venv/scripts/python.exe trainworld/tools/claude_audit.py --diff a.patch",
                 "301 c:/python/python.exe trainworld/tools/claude_audit.py --diff a.patch"]
        out = handoff.worker_lines(self.ROWS, procs, NOW)
        self.assertEqual(out[0], "  gemini w1 T-1 (tree w1) 10 min, pid 100/99")
        self.assertIn("pid 200 gone, state.json still says running", out[1])
        self.assertEqual(out[2], "  claude_audit.py: 1 running (pids 300/301)")

    def test_no_process_list_says_unknown_not_none(self):
        out = handoff.worker_lines([], None, NOW)
        self.assertEqual(out, ["  audits: unknown (no process list; a sandboxed shell can't read it)"])
        self.assertEqual(handoff.worker_lines([], [], NOW), ["  none running"])

    def test_failed_process_scan_is_none(self):
        with mock.patch.object(handoff, "run", return_value=None):
            self.assertIsNone(handoff.process_lines())


class LandingLineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.alive = mock.patch.object(handoff.run_history, "lock_owner_alive", side_effect=lambda path, pid: int(pid) == 7)
        self.alive.start()

    def tearDown(self):
        self.alive.stop()
        self.tmp.cleanup()

    def lock(self, body):
        (self.work / "landing.lock").write_text(json.dumps(body), encoding="utf-8")

    def test_free(self):
        self.assertEqual(handoff.landing_line(str(self.work)), "landing: landing.lock free; no WASM rebuild owed")

    def test_live_and_dead_holders_and_markers(self):
        self.lock({"pid": 7, "since": "12:00"})
        (self.work / "wasm-rebuild").mkdir()
        (self.work / "wasm-rebuild" / "7.json").write_text("{}", encoding="utf-8")
        (self.work / "wasm-rebuild" / "8.json").write_text("{}", encoding="utf-8")
        self.assertEqual(handoff.landing_line(str(self.work)),
                         "landing: landing.lock held by pid 7 since 12:00; WASM rebuild owed by pid 7, pid 8 (gone)")
        self.lock({"pid": 9, "since": "11:00"})
        self.assertIn("left by pid 9 (gone)", handoff.landing_line(str(self.work)))

    def test_merge_window(self):
        self.lock({"tree": "t1", "until": "2026-12-05T14:30:00Z", "why": "long merge"})
        self.assertIn("merge window for t1 until 14:30 UTC (long merge)", handoff.landing_line(str(self.work)))


class Http8800Test(unittest.TestCase):
    def test_up(self):
        srv = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
        srv.RequestHandlerClass.log_message = lambda *a: None
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            got = handoff.http_8800(f"http://127.0.0.1:{srv.server_port}/no-such-file")
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(got, "up (HTTP 404)")

    def test_down_only_when_refused(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertEqual(handoff.http_8800(f"http://127.0.0.1:{port}/"), "down (connection refused)")

    def test_sandbox_block_is_unknown(self):
        with mock.patch.object(handoff.urllib.request, "urlopen", side_effect=PermissionError(10013, "forbidden")):
            self.assertTrue(handoff.http_8800().startswith("unknown (PermissionError"))


class ChangesLineTest(unittest.TestCase):
    def test_changes(self):
        prev = {"at": NOW - 600, "head": "a", "runs": ["gemini w1", "claude w2"], "unread": ["r1"], "landing": "x"}
        cur = {"at": NOW, "head": "b", "runs": ["claude w2", "gemini w3"], "unread": ["r1", "r2"], "landing": "y"}
        self.assertEqual(handoff.changes_line(prev, cur),
                         "changes since the status 10 min ago: master a -> b; runs ended: gemini w1; "
                         "runs begun: gemini w3; 1 new unread report(s); landing changed")
        self.assertTrue(handoff.changes_line(cur, cur).endswith(": none"))
        self.assertEqual(handoff.changes_line(None, cur), "changes: no earlier status to compare with")


class WatchLineTest(unittest.TestCase):
    def test_fresh_stale_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notes = root / "notes"
            notes.mkdir()

            # Missing watch-state.json: shown in both full and --wake modes.
            out_full, out_wake = [], []
            handoff.section_watch(str(root), out_full, now=NOW)
            handoff.section_watch(str(root), out_wake, now=NOW, stale_only=True)
            self.assertEqual(out_full, out_wake)
            self.assertIn("restart_serve.py", out_full[0])

            # Fresh tick (2 min ago): shown in full mode, omitted in --wake.
            (notes / "watch-state.json").write_text(json.dumps({"at": NOW - 120}), encoding="utf-8")
            out_full, out_wake = [], []
            handoff.section_watch(str(root), out_full, now=NOW)
            handoff.section_watch(str(root), out_wake, now=NOW, stale_only=True)
            self.assertEqual(out_full, ["watch: last look 2 min ago"])
            self.assertEqual(out_wake, [])

            # Stale tick (25 min ago): shown in both full and --wake with restart hint.
            (notes / "watch-state.json").write_text(json.dumps({"at": NOW - 25 * 60}), encoding="utf-8")
            out_full, out_wake = [], []
            handoff.section_watch(str(root), out_full, now=NOW)
            handoff.section_watch(str(root), out_wake, now=NOW, stale_only=True)
            self.assertEqual(out_full, ["watch: no look for 25 min; serve.py runs it, restart 8800 with tools/ops/restart_serve.py"])
            self.assertEqual(out_wake, out_full)

    def test_register_session_only_for_trainworld_orchestrator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notes = root / "notes"
            notes.mkdir()
            main_sid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
            world_sid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
            (notes / "handoff.md").write_text(f"Orchestrator: session {main_sid}, name main-orch\n", encoding="utf-8")
            (notes / "handoff-world.md").write_text(f"Orchestrator: session {world_sid}, name world-orch\n", encoding="utf-8")
            import reports
            with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": world_sid}):
                handoff._register_session(str(root))
            self.assertFalse(reports.Box(str(root)).accepts(world_sid))
            with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": main_sid}):
                handoff._register_session(str(root))
            self.assertTrue(reports.Box(str(root)).accepts(main_sid))


class WorldStatusTest(unittest.TestCase):
    def test_stop_held_job_live_lock_parked_end_raising_source_and_position_12_fail(self):
        import testroot
        tw = testroot.make(self)
        maps = tw.parent
        (tw / "TASKS.md").write_text("# Tasks\n- T-9001 [P2] {L:world-rebuild} Held country\n", encoding="utf-8")
        held_jobs = [
            {"id": f"held-{i:02d}", "task": "T-9001", "what": f"Rebuild city {i}", "cmd": ["x"], "cores": 4,
             "hold": {"her": {"on": "2026-12-01", "words": "wait for check"}}}
            for i in range(1, 12)
        ]
        failed_job = {"id": "fail-12", "task": "T-9001", "what": "Rebuild twelfth", "cmd": ["x"], "cores": 4}
        (tw / "notes" / "rebuildq.json").write_text(json.dumps({
            "world_cores": 6, "jobs": [*held_jobs, failed_job],
        }), encoding="utf-8")
        rq_dir = tw / "data" / "work" / "rebuildq"
        rq_dir.mkdir(parents=True, exist_ok=True)
        (rq_dir / "STOP").write_text("paused for check", encoding="utf-8")
        (rq_dir / "state.json").write_text(json.dumps({
            "jobs": {"fail-12": {"status": "failed", "why": "exit 1", "ended": "2026-12-05T11:00:00"}},
        }), encoding="utf-8")

        pipeline = str(Path(__file__).resolve().parents[1] / "pipeline")
        if pipeline not in sys.path:
            sys.path.insert(0, pipeline)
        import fit_board
        import run_report
        import shared_lock
        import stalled
        import world_run

        # Parked batch written through tell_end shows its true end text, never "done".
        wr_logs = maps / "artifacts" / "trainworld" / "world_run"
        batch_dir = wr_logs / "20261205-100000"
        batch_dir.mkdir(parents=True)
        r = world_run.Run.__new__(world_run.Run)
        r.o = {"dry": True}
        r.logs = batch_dir
        r.report = {"batch": batch_dir.name, "rows": {"ktm": {"result": "parked"}}}
        with contextlib.redirect_stdout(io.StringIO()):
            r.tell_end(1)

        with shared_lock.held("packs", "joint solve test", root=tw), \
                mock.patch.object(fit_board, "records", side_effect=RuntimeError("boom")):
            lines = handoff.world_status(str(tw), str(maps), backup_dest=maps / "backup", now=NOW)
        text = "\n".join(lines)
        self.assertIn("held-01 [waits] Rebuild city 1 -- her 12-01: wait for check", text)
        self.assertIn("fail-12 [failed] Rebuild twelfth", text)
        self.assertIn("+4 more (4 waits; rebuildq.py status)", text)
        self.assertIn("STOP (rebuildq): paused for check", text)
        self.assertIn("lock packs: pid ", text)
        self.assertIn("(joint solve test)", text)
        self.assertIn("last world run: 20261205-100000: not done (exit 1; 0 shipped, 1 parked, 0 failed)", text)
        self.assertIn("fit board holds: unknown (RuntimeError: boom)", text)
        for absent in ("stalled asks:", "newest freeze:"):
            self.assertNotIn(absent, text)
        self.assertFalse(Path(handoff.snapshot_path(str(maps))).exists())

        # Newer batch folder without end.txt: live lock -> running; pre-change report -> end not recorded; else ended without a report.
        newer = wr_logs / "20261205-110000"
        newer.mkdir()
        with shared_lock.held(f"batch-{newer.name}", "world_run", root=tw):
            self.assertEqual(run_report.last_run_line(wr_logs, root=tw), f"{newer.name}: running")
        self.assertEqual(run_report.last_run_line(wr_logs, root=tw), f"{newer.name}: ended without a report")
        (newer / "report.json").write_text("{}", encoding="utf-8")
        self.assertEqual(run_report.last_run_line(wr_logs, root=tw), f"{newer.name}: end not recorded")

        # Stalled ask jobs cap at 3 with "+N more".
        ask = {"on": "2026-12-01", "words": "rebuild all", "waited_d": 4,
               "jobs": [(f"job {i}", "held") for i in range(5)], "failed": False}
        fl = stalled.format_lines([ask], cap=3, jobs_cap=3)
        self.assertIn("    +2 more", fl)

        # --world records inbox and prints any unsent backlog lines.
        buf = io.StringIO()
        with mock.patch.object(handoff, "_record_inbox", return_value=["missed alert"]) as rec, \
                mock.patch.object(handoff, "world_status", return_value=["world status ok"]), \
                contextlib.redirect_stdout(buf):
            handoff.main(["status", "--world"])
        rec.assert_called_once()
        self.assertIn("unsent messages:\n  missed alert", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
