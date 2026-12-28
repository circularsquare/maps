"""Unit tests for codex_audit.py (T-6230). Uses fixture files only; never runs Codex.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_codex_audit.py
"""
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import claude_audit  # noqa: E402
import codex_audit  # noqa: E402
import gemini_audit  # noqa: E402
import handoff  # noqa: E402
import testroot  # noqa: E402
import worker_allowlist  # noqa: E402

# Copied from artifacts/trainworld/scratch/plan-astra/events2.jsonl (seen 2026-12-11, npm Codex CLI 0.177.3).
SEEN_THREAD_ID = "01a267d0-0d8b-7f80-b760-ba211d4c550b"
SEEN_EVENTS = "\n".join([
    '{"type":"thread.started","thread_id":"01a267d0-0d8b-7f80-b760-ba211d4c550b"}',
    '{"type":"turn.started"}',
    '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"I\'ll run the two commands in order.","phase":"commentary"}}',
    '{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"KUMQUAT-41\\nRefused — Access to the path \'w.txt\' is denied.\\nEND OF ANSWER","phase":"final_answer"}}',
    '{"type":"turn.completed","usage":{"input_tokens":37846,"cached_input_tokens":34560,"cache_write_input_tokens":0,"output_tokens":112,"reasoning_output_tokens":0}}',
]) + "\n"
SEEN_LAST = "KUMQUAT-41\nRefused — Access to the path 'w.txt' is denied.\nEND OF ANSWER"


def _write_rollout(sessions_root, thread_id, rate_limits, date_path=("2026", "12", "11")):
    d = Path(sessions_root).joinpath(*date_path)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"rollout-2026-12-11T20-13-00-{thread_id}.jsonl"
    ev = {"type": "event_msg", "payload": {"type": "token_count", "rate_limits": rate_limits}}
    p.write_text(json.dumps(ev) + "\n", encoding="utf-8")
    return p


class CodexAuditTests(unittest.TestCase):
    def setUp(self):
        testroot.make(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.sessions = self.work / "sessions"
        self.sessions.mkdir()

    def test_live_copy_denial_keeps_the_destination_in_the_footer(self):
        path = _write_rollout(self.sessions, SEEN_THREAD_ID, {})
        item = {
            "type": "CommandExecution", "status": "failed", "exit_code": 1,
            "command": [
                "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "-Command",
                "Copy-Item trainworld/CLAUDE.md C:/Users/anita/projects/maps/artifacts/trainworld/review/livecheck-6587.txt",
            ],
            "aggregated_output": (
                "Copy-Item : Access to the path 'C:\\Users\\anita\\projects\\maps\\artifacts\\trainworld\\review\\livecheck-6587.txt' is denied.\r\n"
                "At line:2 char:1\r\n"
                "+ Copy-Item trainworld/CLAUDE.md C:/Users/anita/projects/maps/artifacts ...\r\n"
                "+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\r\n"
                "    + CategoryInfo          : PermissionDenied: (C:\\Users\\anita\\...world\\CLAUDE.md:FileInfo) [Copy-Item], Unauthorized \r\n"
                "   AccessException\r\n"
                "    + FullyQualifiedErrorId : CopyFileInfoItemUnauthorizedAccessError,Microsoft.PowerShell.Commands.CopyItemCommand\r\n"
                " \r\n"
            ),
        }
        with path.open("a", encoding="utf-8") as f:
            for command in (item, dict(item, status="completed", exit_code=0)):
                event = {"type": "event_msg", "timestamp": "2026-12-15T04:07:43.323Z",
                         "payload": {"type": "item_completed", "item": command}}
                f.write(json.dumps(event) + "\n")
        stats = codex_audit.read_rollout_stats(SEEN_THREAD_ID, self.sessions, since="2026-12-15T04:07:30Z")
        self.assertEqual(codex_audit.worker_messages.footer_parts(stats["refused"]),
                         [r"1 refused (Copy-Item ...\artifacts\trainworld\review\livecheck-6587.txt)"])

    def test_os_denials_require_a_failed_command(self):
        item = {"type": "CommandExecution", "status": "failed", "command": "tool --write"}
        for output, expected in [
            ("Access is denied.", "tool --write"),
            ("PermissionError: [Errno 13] Permission denied: 'target file'", "tool target file"),
            ("Error: EACCES: permission denied, open '/tmp/out'", "tool /tmp/out"),
            ("FileNotFoundError: missing", None),
        ]:
            with self.subTest(output=output):
                self.assertEqual(codex_audit._refused_command(dict(item, aggregated_output=output)), expected)

    def test_refused_calls_since_resume_leave_thread_usage_intact(self):
        path = _write_rollout(self.sessions, SEEN_THREAD_ID, {"primary": {"used_percent": 15}})
        failed = {"type": "CommandExecution", "status": "failed", "command": "powershell.exe -Command cores.py",
                  "aggregated_output": codex_audit.cores.SANDBOX_REFUSED}
        events = [
            {"type": "item_completed", "item": failed},
            {"type": "item_completed", "item": dict(failed, status="completed")},
            {"type": "custom_tool_call", "call_id": "a", "input": "Copy-Item file"},
            {"type": "custom_tool_call", "call_id": "b", "input": "unrelated"},
            {"type": "custom_tool_call_output", "call_id": "b",
             "output": "Script completed\nOutput: rejected by user approval settings"},
            {"type": "custom_tool_call_output", "call_id": "a",
             "output": [{"type": "input_text", "text": "Script error: rejected by user approval settings"}]},
        ]
        with path.open("a", encoding="utf-8") as f:
            for i, payload in enumerate(events):
                f.write(json.dumps({"timestamp": f"2026-12-11T20:13:0{i}.123Z", "payload": payload}) + "\n")
        stats = codex_audit.read_rollout_stats(SEEN_THREAD_ID, self.sessions)
        self.assertEqual(stats["refused"], ["cores.py", "Copy-Item file"])
        resumed = codex_audit.read_rollout_stats(SEEN_THREAD_ID, self.sessions, since="2026-12-11T20:13:05Z")
        self.assertEqual(resumed, dict(stats, refused=["Copy-Item file"]))
        self.assertEqual(resumed["calls"], 1)

    def test_hook_trust_only_with_an_explicit_command(self):
        args = ("node", "codex.js", "last.md", self.work)
        for command in (None, "python worker_messages.py hook demo"):
            cmd = codex_audit.codex_cmd(*args, hook_cmd=command)
            overrides = [arg for arg in cmd if arg.startswith("hooks.PostToolUse=")]
            self.assertEqual("--dangerously-bypass-hook-trust" in cmd, bool(command))
            self.assertEqual(len(overrides), int(bool(command)))
            if command:
                self.assertIn(command, overrides[0])
                self.assertIn("timeout=10", overrides[0])

    def test_codex_cmd_fresh_and_resume(self):
        fresh = codex_audit.codex_cmd(
            "node", "C:/npm/codex.js", Path("out.md"), Path("C:/maps"),
            model="gpt-6.3-astra", effort="high",
        )
        self.assertEqual(fresh[:3], ["node", "C:/npm/codex.js", "exec"])
        self.assertIn("--ignore-user-config", fresh)
        self.assertIn("--ignore-rules", fresh)
        self.assertIn("--skip-git-repo-check", fresh)
        self.assertEqual(fresh[fresh.index("-s") + 1], "read-only")
        self.assertEqual(fresh[fresh.index("-C") + 1], str(Path("C:/maps")))
        self.assertIn('approval_policy="never"', fresh)
        self.assertIn('model_reasoning_effort="high"', fresh)
        self.assertIn('windows.sandbox="elevated"', fresh)
        self.assertEqual(fresh[-1], "-")

        resumed = codex_audit.codex_cmd(
            "node", "C:/npm/codex.js", Path("out.md"), Path("C:/maps"),
            model="gpt-6.3-astra", effort="medium", resume=SEEN_THREAD_ID,
        )
        self.assertEqual(resumed[:4], ["node", "C:/npm/codex.js", "exec", "resume"])
        self.assertNotIn("-s", resumed)
        self.assertNotIn("-C", resumed)
        self.assertIn('sandbox_mode="read-only"', resumed)
        self.assertIn('approval_policy="never"', resumed)
        self.assertIn('windows.sandbox="elevated"', resumed)
        self.assertIn(SEEN_THREAD_ID, resumed)
        self.assertEqual(resumed[-1], "-")

    def test_codex_cmd_profile_uses_absolute_keys_on_fresh_and_resume(self):
        tree = Path("C:/maps/.tw-trees/demo")
        wdir = Path("C:/maps/artifacts/trainworld/scratch/demo")
        for resume in (None, SEEN_THREAD_ID):
            cmd = codex_audit.codex_cmd(
                "node", "C:/npm/codex.js", Path("out.md"), tree,
                resume=resume, sandbox="workspace-write", ignore_rules=False,
                write_dirs=(wdir,), read_only_paths=("trainworld/TASKS.md",),
            )
            self.assertNotIn("--add-dir", cmd)
            self.assertNotIn("-s", cmd)
            self.assertNotIn('sandbox_mode="workspace-write"', cmd)
            self.assertIn('default_permissions="astra"', cmd)
            perm = next(arg for arg in cmd if arg.startswith("permissions.astra="))
            self.assertNotIn(":workspace_roots", perm)
            self.assertIn(f'{json.dumps(str(tree / "trainworld/TASKS.md"))}="read"', perm)
            self.assertIn(f'{json.dumps(str(wdir))}="write"', perm)

    def test_finished_run_strips_mark_and_prints_window(self):
        reset_ts = int(time.time()) + 3600
        _write_rollout(self.sessions, SEEN_THREAD_ID, {
            "primary": {"used_percent": 34, "window_minutes": 300, "resets_at": reset_ts},
            "secondary": {"used_percent": 8, "window_minutes": 10080, "resets_at": reset_ts + 86400},
            "plan_type": "plus",
            "rate_limit_reached_type": None,
        })
        out_file = self.work / "review.md"

        def fake_run(cmd, prompt, cwd, events_path, stderr_path, timeout_sec):
            self.assertIn(gemini_audit.SIMPLICITY, prompt)
            self.assertTrue(prompt.endswith(f"end it with the line {gemini_audit.MARK}."))
            Path(events_path).write_text(SEEN_EVENTS, encoding="utf-8")
            Path(stderr_path).write_text("", encoding="utf-8")
            Path(cmd[cmd.index("-o") + 1]).write_text(SEEN_LAST, encoding="utf-8")
            return 0, False

        real_read_rollout = codex_audit.read_rollout
        err, out = io.StringIO(), io.StringIO()
        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(codex_audit, "run_codex", side_effect=fake_run), \
             mock.patch.object(codex_audit, "read_rollout",
                               side_effect=lambda tid: real_read_rollout(tid, self.sessions)), \
             redirect_stderr(err), redirect_stdout(out):
            rc = codex_audit.main(["Check probe.txt", "--out", str(out_file)])

        self.assertEqual(rc, 0)
        self.assertEqual(out_file.read_text(encoding="utf-8"),
                         "KUMQUAT-41\nRefused — Access to the path 'w.txt' is denied.\n")
        self.assertNotIn(gemini_audit.MARK, out_file.read_text(encoding="utf-8"))
        self.assertIn(SEEN_THREAD_ID, err.getvalue())
        self.assertIn("5-hour window 34% used, resets ", err.getvalue())
        self.assertIn("week 8%", err.getvalue())

    def test_missing_closing_line_exits_1_and_leaves_out_untouched(self):
        out_file = self.work / "keep.md"
        out_file.write_text("previous content\n", encoding="utf-8")

        def fake_run(cmd, prompt, cwd, events_path, stderr_path, timeout_sec):
            Path(events_path).write_text(SEEN_EVENTS, encoding="utf-8")
            Path(stderr_path).write_text("", encoding="utf-8")
            Path(cmd[cmd.index("-o") + 1]).write_text("partial answer without mark", encoding="utf-8")
            return 0, False

        err = io.StringIO()
        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(codex_audit, "run_codex", side_effect=fake_run), \
             mock.patch.object(codex_audit, "read_rollout", return_value=None), \
             redirect_stderr(err):
            rc = codex_audit.main(["Check", "--out", str(out_file)])

        self.assertEqual(rc, 1)
        self.assertEqual(out_file.read_text(encoding="utf-8"), "previous content\n")
        self.assertIn(SEEN_THREAD_ID, err.getvalue())

    def test_usage_limit_writes_limit_json_and_blocks_next_start(self):
        reset_ts = int(time.time()) + 7200
        _write_rollout(self.sessions, SEEN_THREAD_ID, {
            "primary": {"used_percent": 100, "window_minutes": 300, "resets_at": reset_ts},
            "secondary": {"used_percent": 25, "window_minutes": 10080, "resets_at": reset_ts + 86400},
            "plan_type": "plus",
            "rate_limit_reached_type": "primary",
        })
        # Invented limit event (exact Codex CLI limit error wording is unseen; rollout field names are seen).
        limit_events = "\n".join([
            f'{{"type":"thread.started","thread_id":"{SEEN_THREAD_ID}"}}',
            '{"type":"turn.failed","error":{"message":"You have reached your usage limit. Try again in 2 hours."}}',
        ]) + "\n"
        out_file = self.work / "blocked.md"

        def fake_limit_run(cmd, prompt, cwd, events_path, stderr_path, timeout_sec):
            Path(events_path).write_text(limit_events, encoding="utf-8")
            Path(stderr_path).write_text("", encoding="utf-8")
            return 1, False

        real_read_rollout = codex_audit.read_rollout
        err1 = io.StringIO()
        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(codex_audit, "run_codex", side_effect=fake_limit_run), \
             mock.patch.object(codex_audit, "read_rollout",
                               side_effect=lambda tid: real_read_rollout(tid, self.sessions)), \
             redirect_stderr(err1):
            rc1 = codex_audit.main(["Check", "--out", str(out_file)])

        self.assertEqual(rc1, 3)
        self.assertFalse(out_file.exists())
        lp = codex_audit.limit_path()
        self.assertTrue(lp.is_file())
        saved = json.loads(lp.read_text(encoding="utf-8"))
        self.assertEqual(saved["resets_at"], reset_ts)
        self.assertEqual(saved["window"], "5-hour window")
        self.assertIn("Astra's usage limit is reached until ", err1.getvalue())

        # Second start before resets_at must exit 3 without calling run_codex.
        err2 = io.StringIO()
        with mock.patch.object(codex_audit, "run_codex", side_effect=AssertionError("must not call Codex")), \
             mock.patch.object(codex_audit, "find_codex", side_effect=AssertionError("must not even look up Codex")), \
             redirect_stderr(err2):
            rc2 = codex_audit.main(["Check again"])
        self.assertEqual(rc2, 3)
        self.assertIn("Astra's usage limit is reached until ", err2.getvalue())

        # Expired limit.json does not block.
        self.assertIsNone(codex_audit.limit_until(now=reset_ts + 1))

    def test_text_only_limit_without_rollout_blocks_until_deleted(self):
        # Invented limit message without any rollout file.
        info = codex_audit.detect_limit(
            {"errors": ["Usage limit reached. Try again after 18:00."]},
            None,
        )
        self.assertIsNotNone(info)
        self.assertIsNone(info["resets_at"])
        self.assertIn("Try again after 18:00", info["resets_text"])
        lp = codex_audit.record_limit(info)
        msg = codex_audit.limit_until(now=time.time() + 999999)
        self.assertIsNotNone(msg)
        self.assertIn("delete", msg)
        lp.unlink()
        self.assertIsNone(codex_audit.limit_until())

    def test_shared_rules_and_registration(self):
        self.assertIn(gemini_audit.SIMPLICITY, gemini_audit.BODY)
        self.assertIn(gemini_audit.SIMPLICITY, claude_audit.SYSTEM_PROMPT)
        self.assertIn(gemini_audit.SIMPLICITY, codex_audit.REVIEWER)
        self.assertIn(("codex_audit.py", "Astra review"), handoff.AUDITS)
        self.assertIn("codex_audit.py", worker_allowlist.REFUSED_SCRIPTS)

    def test_read_events_tracks_turn_completion(self):
        events = self.work / "events.jsonl"
        events.write_text('{"type":"turn.started"}\n{"type":"item.completed","item":{"type":"agent_message","text":"hi"}}\n',
                          encoding="utf-8")
        self.assertFalse(codex_audit.read_events(events)["completed"])
        events.write_text(SEEN_EVENTS, encoding="utf-8")
        self.assertTrue(codex_audit.read_events(events)["completed"])
        events.write_text(SEEN_EVENTS + '{"type":"turn.started"}\n', encoding="utf-8")
        self.assertFalse(codex_audit.read_events(events)["completed"])
        events.write_text(SEEN_EVENTS + '{"type":"turn.failed","error":{"message":"boom"}}\n', encoding="utf-8")
        info = codex_audit.read_events(events)
        self.assertFalse(info["completed"])
        self.assertEqual(info["errors"], ["boom"])
        events.write_text('{"type":"turn.completed"}\n', encoding="utf-8")
        self.assertTrue(codex_audit.read_events(events)["completed"])


if __name__ == "__main__":
    unittest.main()
