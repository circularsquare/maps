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
            "--handoff", str(self.handoff),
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


class ClaudeWatchdogRegressionTests(unittest.TestCase):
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
            self.assertEqual(cmd[2:], ["trainworld", "--advisor", "fable", "--account", "2"])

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
            self.assertEqual(cmd[2:], ["trainworld", "--advisor", "fable", "--account", "1"])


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
