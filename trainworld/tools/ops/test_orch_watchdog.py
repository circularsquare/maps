"""Unit tests for orch_watchdog.py (Claude + Antigravity stall detection) and next_gemini_orch.py LS cache (T-5308).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/ops/test_orch_watchdog.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

OPS = Path(__file__).resolve().parent
MAPS = OPS.parents[2]
for p in (str(OPS), str(MAPS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import claude2  # noqa: E402
import next_gemini_orch  # noqa: E402
import orch_watchdog  # noqa: E402

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 3, 14, 0, 0, tzinfo=UTC)
NOW_ISO = "2026-12-03T14:00:00Z"


def _iso_before(minutes):
    return (NOW - dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _set_mtime_before(path, minutes):
    ts = (NOW - dt.timedelta(minutes=minutes)).timestamp()
    os.utime(path, (ts, ts))


class _Fixture:
    def __init__(self, tmp):
        self.root = Path(tmp)
        self.tw = self.root / "trainworld"
        self.notes = self.tw / "notes"
        self.reports = self.notes / "agent-reports"
        self.agy_brain = self.root / "agy-brain"
        self.claude_acct1 = self.root / "acct1"
        self.claude_proj1 = self.claude_acct1 / "projects"
        self.claude_acct2 = self.root / "acct2"
        self.claude_proj2 = self.claude_acct2 / "projects"
        for d in (self.notes, self.reports, self.agy_brain, self.claude_proj1 / "maps", self.claude_proj2 / "maps"):
            d.mkdir(parents=True, exist_ok=True)
        self.handoff = self.notes / "handoff.md"
        self.log = self.notes / "handoff-log.md"
        self.board = self.notes / "board-live.json"
        self.state = self.root / "watchdog.json"
        self.log.write_text("# Handoff log\n", encoding="utf-8")
        self.set_board()

    def set_handoff(self, text):
        self.handoff.write_text(text, encoding="utf-8")

    def set_board(self, agents=None, runs=None):
        self.board.write_text(json.dumps({"agents": agents or [], "runs": runs or []}), encoding="utf-8")

    def add_unread_report(self, rid="r-deadbeef"):
        p = self.reports / f"{rid}.json"
        p.write_text(json.dumps({"id": rid, "name": "worker-1"}), encoding="utf-8")
        return p

    def add_live_landing_lock(self):
        work = self.tw / "data" / "work"
        work.mkdir(parents=True, exist_ok=True)
        lock = work / "landing.lock"
        lock.write_text(json.dumps({"pid": os.getpid(), "since": NOW_ISO}), encoding="utf-8")
        return lock

    def write_agy_transcript(self, sid, entries, mtime_ago_min=1):
        p = self.agy_brain / sid / ".system_generated" / "logs" / "transcript.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in entries) + "\n", encoding="utf-8")
        _set_mtime_before(p, mtime_ago_min)
        return p

    def write_claude_transcript(self, sid, entries, acct=1, mtime_ago_min=1):
        proj = self.claude_proj1 if acct == 1 else self.claude_proj2
        p = proj / "maps" / f"{sid}.jsonl"
        p.write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in entries) + "\n", encoding="utf-8")
        _set_mtime_before(p, mtime_ago_min)
        return p

    def argv(self, now_iso=NOW_ISO, dry_run=False):
        args = [
            "--now", now_iso,
            "--notes", str(self.notes),
            "--board", str(self.board),
            "--log", str(self.log),
            "--projects", str(self.claude_proj1),
            "--projects", str(self.claude_proj2),
            "--agy-brain", str(self.agy_brain),
            "--reports", str(self.reports),
            "--tw-root", str(self.tw),
            "--state", str(self.state),
        ]
        if dry_run:
            args.append("--dry-run")
        return args


class AntigravityWatchdogTests(unittest.TestCase):
    def test_unanswered_bypass_sandbox_tool_call_stalls_after_15m(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "9ba7935d-00a8-4d4e-acaf-bd53a5f3ad9f"
            fx.set_handoff(f"# Handoff\n\nOrchestrator: session {sid}, name gemini-orch, started 2026-12-03 12:00 UTC\n")
            fx.write_agy_transcript(
                sid,
                [
                    {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": _iso_before(60)},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": _iso_before(18),
                        "tool_calls": [
                            {
                                "name": "run_command",
                                "args": {
                                    "CommandLine": '"node trainworld/checks/agent-tree.mjs finish foo \\"land foo\\""',
                                    "BypassSandbox": "true",
                                },
                            }
                        ],
                    },
                ],
                mtime_ago_min=18,
            )
            fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="created conversation: new-1\n", stderr=""))
            with mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertIn(f"started a Gemini successor for {sid}", stamp)
            self.assertEqual(fake_run.call_count, 1)
            cmd = fake_run.call_args.args[0]
            self.assertTrue(cmd[1].endswith("next_gemini_orch.py"))
            self.assertEqual(cmd[2:], ["trainworld"])
            hand = fx.handoff.read_text(encoding="utf-8")
            self.assertIn(f"Stalled: session {sid}, name gemini-orch, unanswered tool call for 18 minutes:", hand)
            self.assertIn("run_command (BypassSandbox): node trainworld/checks/agent-tree.mjs finish foo", hand)
            self.assertIn("Stalled: session " + sid, fx.log.read_text(encoding="utf-8"))
            st = json.loads(fx.state.read_text(encoding="utf-8"))
            self.assertEqual(st["started_for"], sid)
            self.assertEqual(st["last_start"], NOW_ISO)

    def test_unanswered_second_tool_call_and_system_message_after_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "11111111-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name gemini-orch, started 2026-12-03 12:00 UTC\n")
            fx.write_agy_transcript(
                sid,
                [
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": _iso_before(20),
                        "tool_calls": [
                            {"name": "read_file", "args": {"Path": '"a.md"'}},
                            {"name": "run_command", "args": {"CommandLine": '"venv\\\\Scripts\\\\python.exe trainworld/tools/ops/next_gemini_orch.py trainworld"', "BypassSandbox": True}},
                        ],
                    },
                    {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": _iso_before(20), "content": "ok"},
                    {"step_index": 3, "type": "SYSTEM_MESSAGE", "status": "DONE", "created_at": _iso_before(2), "content": "bg done"},
                ],
                mtime_ago_min=2,
            )
            fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
            with mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertIn(f"started a Gemini successor for {sid}", stamp)
            hand = fx.handoff.read_text(encoding="utf-8")
            self.assertIn("run_command (BypassSandbox):", hand)
            self.assertIn("next_gemini_orch.py trainworld", hand)

    def test_unanswered_tool_call_under_15m_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "22222222-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name gemini-orch\n")
            fx.write_agy_transcript(
                sid,
                [
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": _iso_before(10),
                        "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"git status"'}}],
                    },
                ],
                mtime_ago_min=10,
            )
            fake_run = mock.Mock()
            with mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertTrue(stamp.endswith(" ok"))
            fake_run.assert_not_called()

    def test_background_running_tool_result_counts_as_answered(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "33333333-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name gemini-orch\n")
            fx.write_agy_transcript(
                sid,
                [
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": _iso_before(20),
                        "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"gemini_agent.py run w1"'}}],
                    },
                    {"step_index": 2, "type": "GENERIC", "status": "RUNNING", "created_at": _iso_before(20), "content": "Tool is running as a background task"},
                ],
                mtime_ago_min=20,
            )
            fake_run = mock.Mock()
            with mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertTrue(stamp.endswith(" ok"))
            fake_run.assert_not_called()

    def test_quiet_over_25m_with_active_agents_reports_or_landing(self):
        cases = [
            ("agents", lambda fx: fx.set_board(agents=[{"name": "w1"}, {"name": "w2"}]), "2 agents active"),
            ("reports", lambda fx: fx.add_unread_report("r-11223344"), "1 unread report active"),
            ("landing", lambda fx: fx.add_live_landing_lock(), "landing active"),
        ]
        for label, setup_active, expected_frag in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                fx = _Fixture(tmp)
                sid = f"aaaa0000-0000-0000-0000-{label.ljust(12, '0')[:12]}"
                fx.set_handoff(f"Orchestrator: session {sid}, name gemini-orch\n")
                setup_active(fx)
                fx.write_agy_transcript(
                    sid,
                    [{"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": _iso_before(30)}],
                    mtime_ago_min=30,
                )
                fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
                with mock.patch.object(subprocess, "run", fake_run):
                    stamp = orch_watchdog.main(fx.argv())

                self.assertIn(f"started a Gemini successor for {sid}", stamp)
                self.assertEqual(fake_run.call_count, 1)
                self.assertIn(expected_frag, fx.handoff.read_text(encoding="utf-8"))

    def test_quiet_over_25m_when_idle_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "44444444-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name gemini-orch\n")
            fx.write_agy_transcript(
                sid,
                [{"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": _iso_before(45)}],
                mtime_ago_min=45,
            )
            fake_run = mock.Mock()
            with mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertTrue(stamp.endswith(" ok"))
            fake_run.assert_not_called()

    def test_dedup_cooldown_and_failed_retry_without_duplicate_stalled_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid1 = "55555555-0000-0000-0000-000000000001"
            sid2 = "55555555-0000-0000-0000-000000000002"
            fx.set_handoff(f"Orchestrator: session {sid1}, name gemini-orch\n")
            fx.set_board(agents=[{"name": "w1"}])
            fx.write_agy_transcript(
                sid1,
                [{"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": _iso_before(40)}],
                mtime_ago_min=40,
            )

            # 1. Failed spawn writes Stalled: once and does not set started_for.
            fail_run = mock.Mock(return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="connection refused"))
            with mock.patch.object(subprocess, "run", fail_run):
                s1 = orch_watchdog.main(fx.argv())
            self.assertIn("start failed: connection refused", s1)
            self.assertEqual(fx.handoff.read_text(encoding="utf-8").count(f"Stalled: session {sid1},"), 1)

            # 2. Retry succeeds without duplicating Stalled:.
            ok_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="ok", stderr=""))
            with mock.patch.object(subprocess, "run", ok_run):
                s2 = orch_watchdog.main(fx.argv())
            self.assertIn(f"started a Gemini successor for {sid1}", s2)
            self.assertEqual(fx.handoff.read_text(encoding="utf-8").count(f"Stalled: session {sid1},"), 1)

            # 3. Same sid again -> deduped.
            noop_run = mock.Mock()
            with mock.patch.object(subprocess, "run", noop_run):
                s3 = orch_watchdog.main(fx.argv())
            self.assertIn(f"already started a successor for {sid1}", s3)
            noop_run.assert_not_called()

            # 4. Different sid within MIN_GAP_H -> skipped by cooldown.
            fx.set_handoff(f"Orchestrator: session {sid2}, name gemini-orch\n")
            fx.write_agy_transcript(
                sid2,
                [{"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": _iso_before(40)}],
                mtime_ago_min=40,
            )
            later = (NOW + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            with mock.patch.object(subprocess, "run", noop_run):
                s4 = orch_watchdog.main(fx.argv(now_iso=later))
            self.assertIn("skipped, last start 1.0 h ago", s4)
            noop_run.assert_not_called()

    def test_dry_run_makes_no_writes_and_no_spawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "66666666-2222-3333-4444-555555555555"
            orig = f"Orchestrator: session {sid}, name gemini-orch\n"
            fx.set_handoff(orig)
            fx.set_board(agents=[{"name": "w1"}])
            fx.write_agy_transcript(
                sid,
                [{"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": _iso_before(35)}],
                mtime_ago_min=35,
            )
            fake_run = mock.Mock()
            with mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv(dry_run=True))

            self.assertIn("dry run: stalled", stamp)
            self.assertEqual(fx.handoff.read_text(encoding="utf-8"), orig)
            self.assertFalse(fx.state.exists())
            fake_run.assert_not_called()


class WakeDryRunTests(unittest.TestCase):
    AFTER_WAKE = (NOW + dt.timedelta(seconds=orch_watchdog.WAKE_SECONDS)).isoformat()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fx = fx = _Fixture(tmp.name)
        self.sid = "aaaa0001-2222-3333-4444-555555555555"
        fx.set_handoff(f"Orchestrator: session {self.sid}, name maps-c9, account 1\n")
        fx.set_board(agents=[{"name": "w1"}])
        fx.write_claude_transcript(self.sid, [], mtime_ago_min=250)
        fx.state.write_text(json.dumps({"app_last_run": _iso_before(250)}))
        self.argv = fx.argv(dry_run=True) + ["--place", "app"]
        for obj, name in [(orch_watchdog.inbox, "send"), (subprocess, "run"), (orch_watchdog.time, "sleep")]:
            guard = mock.patch.object(obj, name, side_effect=AssertionError(name))
            guard.start()
            self.addCleanup(guard.stop)

    def test_both_runs_offer_a_wake_before_replacement(self):
        before = self.fx.state.read_bytes()
        for extra in ([], ["--app"]):
            stamp = orch_watchdog.main(self.argv + extra)
            self.assertIn(f"would message {self.sid}", stamp)
            self.assertNotIn(orch_watchdog.TAKE_OVER, stamp)
        self.assertEqual(self.fx.state.read_bytes(), before)
        self.assertNotIn("Stalled:", self.fx.handoff.read_text())

    def test_subagent_resumes(self):
        def resume(a):
            folder = self.fx.claude_proj1 / "maps" / self.sid / "subagents"
            folder.mkdir(parents=True)
            path = folder / "worker.jsonl"
            path.touch()
            _set_mtime_before(path, -1)
            a.now = self.AFTER_WAKE
            return True
        with mock.patch.object(orch_watchdog, "_wait_for_resume", resume):
            self.assertIn("transcript changed", orch_watchdog.main(self.argv + ["--app"]))

    def test_windows_yields_to_returning_app(self):
        def app_returns(a):
            self.assertFalse(Path(a.state + ".lock").exists())
            self.fx.state.write_text(json.dumps({"app_last_run": NOW_ISO}))
            a.now = self.AFTER_WAKE
            return True
        with mock.patch.object(orch_watchdog, "_wait_for_resume", app_returns):
            self.assertIn("left to the app watchdog", orch_watchdog.main(self.argv))

    def test_unchanged_session_would_be_replaced(self):
        def still_quiet(a):
            a.now = self.AFTER_WAKE
            return True
        with mock.patch.object(orch_watchdog, "_wait_for_resume", still_quiet):
            self.assertIn("dry run: stalled", orch_watchdog.main(self.argv))
            self.assertIn("would take over now", orch_watchdog.main(self.argv + ["--app"]))

    def test_world_wake_shared_but_fresh_grace_after_restart(self):
        fx = self.fx
        (fx.tw / "TASKS.md").write_text("- T-1 [P1] {L:world-rebuild} A world job (taking)\n")
        fx.set_board(agents=[{"task": "T-1"}])
        (fx.notes / "handoff-world.md").write_text(fx.handoff.read_text())
        fx.set_handoff("")
        for age, status in [(1, "already messaged"), (2, "would message"), (250, "would message")]:
            fx.state.write_text(json.dumps({"world_wake": {"sid": self.sid, "at": _iso_before(age)}}))
            for extra in ([], ["--app"]):
                line = orch_watchdog.main(self.argv + extra).splitlines()[-1]
                self.assertIn("world:", line)
                self.assertIn(status, line)
                self.assertIn(f"recheck in {orch_watchdog.WAKE_SECONDS} seconds", line)


class ClaudeFixtureTests(unittest.TestCase):
    def setUp(self):
        for obj, name, result in [(orch_watchdog.inbox, "send", None), (orch_watchdog, "_wait_for_resume", True)]:
            patch = mock.patch.object(obj, name, return_value=result)
            patch.start()
            self.addCleanup(patch.stop)


class ClaudeWatchdogRegressionTests(ClaudeFixtureTests):
    def test_claude_limit_error_switches_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "cccc1111-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name maps-c9, account 1, started 2026-12-03 10:00 UTC\n")
            fx.write_claude_transcript(
                sid,
                [
                    {
                        "type": "assistant",
                        "timestamp": _iso_before(5),
                        "isApiErrorMessage": True,
                        "message": {"content": [{"type": "text", "text": "You've hit your usage limit; resets 5pm (America/New_York)"}]},
                    }
                ],
                acct=1,
                mtime_ago_min=5,
            )
            fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
            with mock.patch.object(claude2, "ACCOUNTS", [str(fx.claude_acct1), str(fx.claude_acct2)]), \
                    mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertIn(f"started a successor on account 2 for {sid}", stamp)
            cmd = fake_run.call_args.args[0]
            self.assertTrue(cmd[1].endswith("next_orchestrator.py"))
            self.assertEqual(cmd[2:], ["trainworld", "--role", "main", "--advisor", "fable", "--account", "2",
                                       "--place", "terminal"])

    def test_claude_quiet_60m_with_agents_stalls_same_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "cccc2222-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name maps-c9, account 1, started 2026-12-03 10:00 UTC\n")
            fx.set_board(agents=[{"name": "w1"}])
            fx.write_claude_transcript(
                sid,
                [
                    {
                        "type": "assistant",
                        "timestamp": _iso_before(65),
                        "message": {"content": [{"type": "text", "text": "Working."}]},
                    }
                ],
                acct=1,
                mtime_ago_min=65,
            )
            fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
            with mock.patch.object(claude2, "ACCOUNTS", [str(fx.claude_acct1), str(fx.claude_acct2)]), \
                    mock.patch.object(subprocess, "run", fake_run):
                stamp = orch_watchdog.main(fx.argv())

            self.assertIn(f"started a successor on account 1 for {sid}", stamp)
            cmd = fake_run.call_args.args[0]
            self.assertEqual(cmd[2:], ["trainworld", "--role", "main", "--advisor", "fable", "--account", "1",
                                       "--place", "terminal"])


class AppWatchdogTests(ClaudeFixtureTests):
    """PLACE "app" (her 12-08): the app's hourly run takes over app stalls itself; the Windows task keeps the rest."""

    def _run(self, fx, *extra, state=None):
        if state is not None:
            fx.state.write_text(json.dumps(state), encoding="utf-8")
        fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
        with mock.patch.object(claude2, "ACCOUNTS", [str(fx.claude_acct1), str(fx.claude_acct2)]), \
                mock.patch.object(orch_watchdog.next_orchestrator, "APP_ACCOUNT", 1), \
                mock.patch.object(subprocess, "run", fake_run):
            stamp = orch_watchdog.main(fx.argv() + ["--place", "app"] + list(extra))
        return stamp, fake_run

    def _quiet(self, fx, sid, acct=1):
        fx.set_handoff(f"# Handoff\n\nOrchestrator: session {sid}, name maps-c9, account {acct}, since 2026-12-03 10:00\n")
        fx.set_board(agents=[{"name": "w1"}])
        fx.write_claude_transcript(sid, [{"type": "assistant", "timestamp": _iso_before(65),
                                          "message": {"content": [{"type": "text", "text": "Working."}]}}],
                                   acct=acct, mtime_ago_min=65)

    def _limited(self, fx, sid, acct):
        fx.set_handoff(f"Orchestrator: session {sid}, name maps-c9, account {acct}, since 2026-12-03 10:00\n")
        fx.write_claude_transcript(sid, [{"type": "assistant", "timestamp": _iso_before(5), "isApiErrorMessage": True,
                                          "message": {"content": [{"type": "text", "text": "You've hit your usage limit"}]}}],
                                   acct=acct, mtime_ago_min=5)

    def test_app_run_takes_over_a_quiet_stall_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0001-2222-3333-4444-555555555555"
            self._quiet(fx, sid)
            stamp, fake_run = self._run(fx, "--app")
            self.assertIn(orch_watchdog.TAKE_OVER, stamp)
            fake_run.assert_not_called()
            self.assertIn(f"Stalled: session {sid},", fx.handoff.read_text(encoding="utf-8"))
            state = json.loads(fx.state.read_text())
            self.assertEqual(state["started_for"], sid)
            self.assertNotIn("recurring", state)
            stamp, _ = self._run(fx, "--app")  # the next hour: already handled
            self.assertIn("already started a successor", stamp)
            self.assertNotIn(orch_watchdog.TAKE_OVER, stamp)

    def test_app_run_moves_a_quiet_account_2_terminal_orchestrator_into_the_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0002-2222-3333-4444-555555555555"
            self._quiet(fx, sid, acct=2)
            stamp, _ = self._run(fx, "--app")
            self.assertIn(orch_watchdog.TAKE_OVER, stamp)

    def test_windows_task_leaves_an_app_stall_while_the_app_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0003-2222-3333-4444-555555555555"
            self._quiet(fx, sid)
            stamp, fake_run = self._run(fx, state={"app_last_run": _iso_before(30)})
            self.assertIn("left to the app watchdog", stamp)
            fake_run.assert_not_called()
            self.assertNotIn("Stalled:", fx.handoff.read_text(encoding="utf-8"))

    def test_windows_task_starts_a_terminal_successor_when_the_app_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0004-2222-3333-4444-555555555555"
            self._quiet(fx, sid)
            stamp, fake_run = self._run(fx, state={"app_last_run": _iso_before(150)})
            self.assertIn(f"started a successor on account 1 for {sid}", stamp)
            self.assertEqual(fake_run.call_args.args[0][-2:], ["--place", "terminal"])

    def test_app_account_out_of_usage_goes_to_the_windows_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0005-2222-3333-4444-555555555555"
            self._limited(fx, sid, acct=1)
            stamp, fake_run = self._run(fx, "--app")
            self.assertIn("left to the Windows watchdog", stamp)
            fake_run.assert_not_called()
            stamp, fake_run = self._run(fx)
            self.assertIn(f"started a successor on account 2 for {sid}", stamp)

    def test_a_start_that_never_took_is_retried_after_the_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0007-2222-3333-4444-555555555555"
            self._quiet(fx, sid)
            started = (NOW - dt.timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
            stamp, _ = self._run(fx, "--app", state={"started_for": sid, "last_start": started})
            self.assertIn(orch_watchdog.TAKE_OVER, stamp)
            self.assertEqual(json.loads(fx.state.read_text())["started_count"], 2)
            state = json.loads(fx.state.read_text())
            state["last_start"] = started  # four hours on again, still not taken over: no third start
            stamp, fake_run = self._run(fx, "--app", state=state)
            self.assertIn("gave up after 2 starts", stamp)
            self.assertNotIn(orch_watchdog.TAKE_OVER, stamp)
            fake_run.assert_not_called()

    def test_quiet_account_2_restarts_on_account_2_while_account_1_is_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0008-2222-3333-4444-555555555555"
            self._quiet(fx, sid, acct=2)
            fx.write_claude_transcript("bbbb0008-2222-3333-4444-555555555555",
                                       [{"type": "assistant", "timestamp": _iso_before(5), "isApiErrorMessage": True,
                                         "message": {"content": [{"type": "text", "text": "You've hit your usage limit"}]}}],
                                       acct=1, mtime_ago_min=5)
            stamp, fake_run = self._run(fx, state={"app_last_run": _iso_before(30)})
            self.assertIn(f"started a successor on account 2 for {sid}", stamp)
            self.assertEqual(fake_run.call_args.args[0][-4:], ["--account", "2", "--place", "terminal"])

    def test_app_run_leaves_a_gemini_stall_to_the_windows_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0009-2222-3333-4444-555555555555"
            fx.set_handoff(f"Orchestrator: session {sid}, name gemini-orch, since 2026-12-03 10:00\n")
            fx.set_board(agents=[{"name": "w1"}])
            fx.write_agy_transcript(sid, [{"type": "PLANNER_RESPONSE", "created_at": _iso_before(40)}], mtime_ago_min=40)
            stamp, fake_run = self._run(fx, "--app")
            self.assertIn("left to the Windows watchdog", stamp)
            fake_run.assert_not_called()

    def test_windows_run_keeps_the_app_runs_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            fx.set_handoff("# Handoff\n\nno orchestrator line\n")
            self._run(fx, "--app")
            self._run(fx)
            state = json.loads(fx.state.read_text())
            self.assertEqual(state["app_last_run"], "2026-12-03T14:00:00Z")
            self.assertIn("last_run", state)
            self.assertIn("app_last_line", state)

    def test_terminal_place_keeps_the_same_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _Fixture(tmp)
            sid = "aaaa0006-2222-3333-4444-555555555555"
            self._quiet(fx, sid, acct=2)
            stamp, fake_run = self._run(fx, "--place", "terminal")
            self.assertIn(f"started a successor on account 2 for {sid}", stamp)


class RoleTests(ClaudeFixtureTests):
    """T-5955: the world-data orchestrator (notes/handoff-world.md) is watched beside the main one."""

    WORLD_SID = "dddd0001-2222-3333-4444-555555555555"
    MAIN_SID = "eeee0001-2222-3333-4444-555555555555"

    def _fx(self, tmp, agents=("T-1",)):
        fx = _Fixture(tmp)
        (fx.tw / "TASKS.md").write_text("# Tasks\n\n- T-1 [P1] {L:world-rebuild} A world job (taking)\n"
                                        "- T-2 [P1] {L:checks} A sim job (taking)\n", encoding="utf-8")
        fx.set_board(agents=[{"name": t.lower(), "task": t} for t in agents])
        fx.world = fx.notes / "handoff-world.md"
        return fx

    def _quiet(self, fx, path, sid, extra=""):
        path.write_text(f"# Handoff\n\nOrchestrator: session {sid}, name world-orch, account 1, since 2026-12-03 10:00\n"
                        f"{extra}", encoding="utf-8")
        fx.write_claude_transcript(sid, [{"type": "assistant", "timestamp": _iso_before(65),
                                          "message": {"content": [{"type": "text", "text": "Waiting."}]}}],
                                   mtime_ago_min=65)

    def _run(self, fx, *extra, state=None):
        if state is not None:
            fx.state.write_text(json.dumps(state), encoding="utf-8")
        fake_run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
        with mock.patch.object(claude2, "ACCOUNTS", [str(fx.claude_acct1), str(fx.claude_acct2)]), \
                mock.patch.object(orch_watchdog.next_orchestrator, "APP_ACCOUNT", 1), \
                mock.patch.object(subprocess, "run", fake_run):
            out = orch_watchdog.main(fx.argv() + ["--place", "app"] + list(extra))
        return out, fake_run

    def test_the_app_run_takes_over_a_quiet_world_orchestrator_in_the_world_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._fx(tmp)
            fx.set_handoff("# Handoff\n\nno orchestrator line\n")
            self._quiet(fx, fx.world, self.WORLD_SID)
            out, fake_run = self._run(fx, "--app")
            self.assertTrue(out.splitlines()[-1].endswith(
                f"world: stalled (quiet for 65 minutes with 1 agents listed); {orch_watchdog.TAKE_OVER}: run /takeover "
                f"trainworld world, this app session is the successor for {self.WORLD_SID}"))
            fake_run.assert_not_called()
            self.assertIn(f"Stalled: session {self.WORLD_SID},", fx.world.read_text(encoding="utf-8"))
            self.assertNotIn("Stalled:", fx.handoff.read_text(encoding="utf-8"))
            state = json.loads(fx.state.read_text())
            self.assertEqual(state["world_started_for"], self.WORLD_SID)
            self.assertNotIn("started_for", state)
            self.assertIn("world_app_last_line", state)
            out, fake_run = self._run(fx)  # the Windows task while the app runs: the app's stall
            self.assertIn("world: stalled", out)
            self.assertIn("left to the app watchdog", out)
            fake_run.assert_not_called()
            out, _ = self._run(fx, "--app")  # the next hour: already handled
            self.assertIn("already started a successor", out)
            self.assertNotIn(orch_watchdog.TAKE_OVER, out)

    def test_the_windows_task_starts_a_world_terminal_successor_when_the_app_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._fx(tmp)
            self._quiet(fx, fx.world, self.WORLD_SID)
            out, fake_run = self._run(fx, state={"app_last_run": _iso_before(150)})
            self.assertIn(f"world: started a successor on account 1 for {self.WORLD_SID}", out)
            self.assertEqual(fake_run.call_args.args[0][2:5], ["trainworld", "--role", "world"])
            self.assertEqual(json.loads(fx.state.read_text())["world_started_for"], self.WORLD_SID)
            self.assertIn("world_last_run", json.loads(fx.state.read_text()))

    def test_a_recently_active_world_orchestrator_with_world_agents_gets_no_successor(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._fx(tmp)
            fx.world.write_text(f"Orchestrator: session {self.WORLD_SID}, name world-orch, account 1, "
                                "since 2026-12-03 10:00\n", encoding="utf-8")
            fx.write_claude_transcript(self.WORLD_SID, [{"type": "assistant", "timestamp": _iso_before(10),
                                                         "message": {"content": [{"type": "text", "text": "Working."}]}}],
                                       mtime_ago_min=10)
            out, fake_run = self._run(fx)
            self.assertTrue(out.endswith("world: ok"))
            fake_run.assert_not_called()
            self.assertNotIn("Stalled:", fx.world.read_text(encoding="utf-8"))

    def test_only_world_line_agents_make_a_world_orchestrator_quiet(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._fx(tmp, agents=("T-2",))
            self._quiet(fx, fx.world, self.WORLD_SID)
            out, fake_run = self._run(fx)
            self.assertTrue(out.endswith("world: ok"))
            fake_run.assert_not_called()

    def test_a_recent_previous_line_means_the_successor_is_still_starting(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._fx(tmp)
            local = lambda h: (NOW - dt.timedelta(hours=h)).astimezone().strftime("%Y-%m-%d %H:%M")
            prev = lambda h: (f"Previous: session ffff0001-2222-3333-4444-555555555555, name old, handed over {local(h)}, "
                              "finishing in-flight work\n")
            self._quiet(fx, fx.world, self.WORLD_SID, prev(1))
            out, fake_run = self._run(fx)
            self.assertIn(f"skipped, {self.WORLD_SID} took over 1.0 h ago (Previous: line)", out)
            fake_run.assert_not_called()
            self._quiet(fx, fx.world, self.WORLD_SID, prev(4))  # a Previous: line left behind does not block forever
            out, fake_run = self._run(fx)
            self.assertIn(f"world: started a successor on account 1 for {self.WORLD_SID}", out)

    def test_one_app_run_takes_over_one_role_and_each_role_keeps_its_own_start_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._fx(tmp)
            self._quiet(fx, fx.handoff, self.MAIN_SID)
            self._quiet(fx, fx.world, self.WORLD_SID)
            out, _ = self._run(fx, "--app")
            first, last = out.splitlines()
            self.assertIn("world: stalled", first)
            self.assertIn("left to the next app run", first)
            self.assertNotIn(orch_watchdog.TAKE_OVER, first)
            self.assertTrue(last.endswith(f"{orch_watchdog.TAKE_OVER}: run /takeover trainworld, this app session is "
                                          f"the successor for {self.MAIN_SID}"))
            self.assertNotIn("Stalled:", fx.world.read_text(encoding="utf-8"))
            self.assertNotIn("world_started_for", json.loads(fx.state.read_text()))
            out, _ = self._run(fx, "--app")  # the next hour: main is handled, so this run is the world successor
            self.assertIn("already started a successor", out.splitlines()[0])
            self.assertTrue(out.splitlines()[-1].endswith(f"run /takeover trainworld world, this app session is the "
                                                          f"successor for {self.WORLD_SID}"))

    def test_takeover_args_by_role(self):
        import next_orchestrator
        self.assertEqual(next_orchestrator.takeover_args("trainworld", "main"), "trainworld")
        self.assertEqual(next_orchestrator.takeover_args("trainworld", "world"), "trainworld world")

    def test_briefs_and_titles_by_role(self):
        import next_orchestrator
        b = lambda role, **kw: next_orchestrator.brief("trainworld", role, hour=12, **kw)
        self.assertEqual(b("main", place="terminal", standby=False),
                         ("/takeover trainworld", "trainworld orchestrator 12"))
        self.assertEqual(b("world", place="app", standby=False),
                         ("Please run /takeover trainworld world now (Skill takeover, args trainworld world).",
                          "world data orch 12"))
        for role, name, args in (("main", "trainworld", "trainworld"),
                                 ("world", "world data", "trainworld world")):
            prompt, title = b(role, place="app", standby=True)
            self.assertEqual(title, f"standby: {name}")
            for part in ("ListAgents", "detach_session self", f"'standby: {name} A'", f"'standby: {name} B'",
                         f"asks you to run /takeover {args}."):
                self.assertIn(part, prompt)
            self.assertNotIn("standby.txt", prompt)
            self.assertNotIn("standby-world.txt", prompt)


class NextGeminiOrchCacheTests(unittest.TestCase):
    def test_save_and_load_ls_env_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "agy-ls.json"
            next_gemini_orch.save_ls_env("127.0.0.1:43210", "tok-abc", "proj-1", state_path=state)
            with mock.patch.dict(os.environ, {}, clear=True):
                addr, tok, pid, from_env = next_gemini_orch.load_ls_env(state_path=state)
            self.assertEqual((addr, tok, pid, from_env), ("127.0.0.1:43210", "tok-abc", "proj-1", False))

            with mock.patch.dict(
                os.environ,
                {"ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:55555", "ANTIGRAVITY_CSRF_TOKEN": "tok-live", "ANTIGRAVITY_PROJECT_ID": "proj-2"},
                clear=True,
            ):
                addr, tok, pid, from_env = next_gemini_orch.load_ls_env(state_path=state)
            self.assertEqual((addr, tok, pid, from_env), ("127.0.0.1:55555", "tok-live", "proj-2", True))


if __name__ == "__main__":
    unittest.main()
