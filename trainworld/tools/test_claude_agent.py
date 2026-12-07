"""Unit tests for claude_agent.py worker permission lockdown (T-5362).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_claude_agent.py
"""
import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import claude_agent  # noqa: E402
import gemini_agent  # noqa: E402
import run_history  # noqa: E402
import testroot  # noqa: E402


class ClaudeAgentLockdownTests(unittest.TestCase):
    def setUp(self):
        testroot.make(self)
    def test_build_claude_cmd_isolates_settings_and_mcp(self):
        settings_path = Path("C:/tmp/worker-settings.json")
        mcp_path = Path("C:/tmp/mcp-empty.json")
        cmd = claude_agent.build_claude_cmd(
            "claude",
            "opus",
            effort="medium",
            settings_path=settings_path,
            mcp_config_path=mcp_path,
        )
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        idx_sources = cmd.index("--setting-sources")
        self.assertEqual(cmd[idx_sources + 1], "")
        idx_settings = cmd.index("--settings")
        self.assertEqual(cmd[idx_settings + 1], str(settings_path))
        idx_mcp = cmd.index("--mcp-config")
        self.assertEqual(cmd[idx_mcp + 1], str(mcp_path))
        self.assertIn("--strict-mcp-config", cmd)
        idx_mode = cmd.index("--permission-mode")
        self.assertEqual(cmd[idx_mode + 1], "acceptEdits")
        for tool in ("Agent", "WebFetch", "WebSearch", "NotebookEdit", "PowerShell"):
            self.assertIn(tool, claude_agent.DISALLOWED_TOOLS)
            self.assertIn(tool, cmd)
        idx_effort = cmd.index("--effort")
        self.assertEqual(cmd[idx_effort + 1], "medium")

    def test_worker_settings_blocks_dangerous_ops_and_protected_docs(self):
        cfg = claude_agent.worker_settings()
        self.assertTrue(cfg["disableClaudeAiConnectors"])
        self.assertFalse(cfg["enableAllProjectMcpServers"])

        allow = cfg["permissions"]["allow"]
        deny = cfg["permissions"]["deny"]

        # Safe worker commands allowed; bare Edit/Write and unconstrained agent_cargo.py:* NOT allowed.
        self.assertIn("Read", allow)
        self.assertIn("Grep", allow)
        self.assertIn("Glob", allow)
        self.assertNotIn("Edit", allow)
        self.assertNotIn("Write", allow)
        self.assertIn("Bash(git status:*)", allow)
        self.assertIn("Bash(npm run check --prefix trainworld/app)", allow)
        self.assertIn("Bash(node trainworld/checks/play.mjs:*)", allow)
        self.assertIn("Bash(venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm:*)", allow)
        self.assertIn("Bash(venv/Scripts/python.exe trainworld/tools/changelog.py add:*)", allow)
        self.assertFalse(any(r.endswith("agent_cargo.py:*)") for r in allow))
        # Filtered runs (`test t5418_`, `test --lib x -- --nocapture`) ride the `test:*` prefix for every spelling of the
        # venv's python (the only one allowed: T-5727; bare python is it in a worker run, T-5741); agent_cargo.parse_test_opts
        # rejects unsafe filter args. Raw `cargo`/`--tree` forms stay unallowed.
        for py in ("venv/Scripts/python.exe", "venv\\Scripts\\python.exe", "python"):
            self.assertIn(f"Bash({py} trainworld/tools/agent_cargo.py test:*)", allow)
        for py in ("python3", "py"):
            self.assertFalse(any(r.startswith(f"Bash({py} ") for r in allow), py)
        self.assertFalse(any("agent_cargo.py cargo" in r or "agent_cargo.py figures" in r or "agent_cargo.py --tree" in r
                             for r in allow))
        self.assertFalse(any("commit" in r or "push" in r or "restart_serve" in r or "r2_purge" in r for r in allow))

        # Backstop denies mirror agy_session.backstop_rules + gemini_agent.PROTECTED.
        for rule in (
            "Bash(git commit:*)",
            "Bash(git * commit:*)",
            "Bash(git push:*)",
            "Bash(git * push:*)",
            "Bash(git reset:*)",
            "Bash(git stash:*)",
            "Bash(git -c:*)",
            "Bash(git * --output*)",
            "Bash(aws:*)",
            "Bash(*boto3*)",
            "Bash(cargo:*)",
            "Bash(taskkill:*)",
            "Bash(*8800*)",
            "Bash(*smoke.mjs*)",
            "Bash(*python*tools/ops/*)",
            "Bash(*python*tools/aws/*)",
            "Bash(*python*/cores.py*)",
            "Bash(*python* cores.py*)",
            "Bash(*python*/tasks.py*)",
            "Bash(*python*\\tasks.py*)",
            "Bash(*python*/handoff.py*)",
            "Bash(python -c:*)",
            "mcp__*",
        ):
            self.assertIn(rule, deny)

        for p in gemini_agent.PROTECTED:
            self.assertIn(f"Edit({p})", deny)
            self.assertIn(f"Write({p})", deny)
        for d in (".git", ".agents", ".claude"):
            self.assertIn(f"Edit({d}/**)", deny)
            self.assertIn(f"Write({d}/**)", deny)

    def test_worker_allows_local_verification_runners_and_keeps_denies(self):
        cfg = claude_agent.worker_settings()["permissions"]
        allow, deny = cfg["allow"], cfg["deny"]
        for rule in (
            "Bash(node --test trainworld/checks/*.test.mjs)",
            "Bash(node --test trainworld/checks/*)",
            "Bash(node trainworld/checks/deletes.mjs)",
            "Bash(node trainworld/checks/deletes.mjs:*)",
            "Bash(node trainworld/checks/look.mjs:*)",
            "Bash(npm --prefix trainworld/app run check)",
            "Bash(npx --prefix trainworld/app tsc --noEmit)",
            "Bash(npx tsc --noEmit)",
            "Bash(ruff check:*)",
        ):
            self.assertIn(rule, allow)
        for py in ("venv/Scripts/python.exe", "venv\\Scripts\\python.exe"):
            for rule in (
                f"Bash({py} -m unittest:*)",
                f"Bash({py} -m ruff check:*)",
                f"Bash({py} -m py_compile:*)",
                f"Bash({py} trainworld/tools/*.py *)",
                f"Bash({py} trainworld/pipeline/test_*.py *)",
                f"Bash({py} trainworld/board/linecounts.py --dry-run)",
                *[f"Bash({py} trainworld/tools/agent_cargo.py {s})" for s in ("test", "check", "wasm", "tested")],
            ):
                self.assertIn(rule, allow)
        for r in allow:
            self.assertNotIn(" -c", r)
            for bad in ("/smoke.mjs", "agent-tree", "deploy.py", "8800", "tools/ops/", "cores.py", "tasks.py", "handoff.py"):
                self.assertNotIn(bad, r)
        for rule in ("Bash(python:*)", "Bash(npm:*)", "Bash(node:*)"):
            self.assertNotIn(rule, allow)
        for rule in (
            "Bash(git commit:*)", "Bash(git push:*)", "Bash(git reset:*)", "Bash(git stash:*)", "Bash(git checkout:*)",
            "Bash(cargo:*)", "Bash(taskkill:*)", "Bash(*8800*)", "Bash(node --test*agent-tree.mjs*)", "Bash(*smoke.mjs*)",
            "Bash(*python*tools/ops/*)", "Bash(*python*/deploy.py*)", "Bash(python -c:*)", "Bash(python3 -c:*)", "Bash(py -c:*)",
            "Bash(rm -rf:*)", "Bash(*boto3*)", "mcp__*",
        ):
            self.assertIn(rule, deny)

    def test_worker_hooks_include_guards_only(self):
        hooks = claude_agent.worker_settings()["hooks"]
        self.assertEqual(list(hooks.keys()), ["PreToolUse"])
        cmds = [h["command"] for entry in hooks["PreToolUse"] for h in entry["hooks"]]
        self.assertTrue(any("trainworld/tools/aws/guard.py --hook" in c for c in cmds))
        self.assertTrue(any("trainworld/tools/ops/tree_guard.py" in c for c in cmds))
        self.assertFalse(any("orchestrator.py" in c or "reports.py" in c for c in cmds))

    def test_dry_run_outputs_isolated_cmd_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            brief = Path(tmp) / "brief.md"
            brief.write_text("Test brief\n", encoding="utf-8")
            args = argparse.Namespace(
                name="demo",
                brief=str(brief),
                task="T-5362",
                tree="demo",
                new_tree=False,
                model="opus",
                account=2,
                effort="",
                game=None,
                timeout=30,
                dry_run=True,
                run_dir=None,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = claude_agent._dry_run(args, Path(tmp) / "demo")
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("--setting-sources", out)
            self.assertIn("--settings", out)
            self.assertIn("--strict-mcp-config", out)
            self.assertIn("WORKER_SETTINGS:", out)
            settings_block = out.split("WORKER_SETTINGS:\n", 1)[1].split("\nPROMPT:\n", 1)[0]
            parsed = json.loads(settings_block)
            self.assertTrue(parsed["disableClaudeAiConnectors"])
            self.assertIn("Bash(git push:*)", parsed["permissions"]["deny"])


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        maps = self.root.parent
        (maps / ".tw-trees" / "fix-a" / ".git").mkdir(parents=True)
        self.dir = claude_agent.runs_dir() / "fix-a-1"
        self.dir.mkdir(parents=True)
        self.state = {"name": "fix-a", "status": "done", "tree": "fix-a", "task": "T-1", "model": "sonnet", "account": 1,
                      "effort": "medium", "timeout": 45, "session_id": "sid-1", "started": "2026-12-07 10:00:00",
                      "ended": "2026-12-07 10:30:00", "changed": [], "report": "r-1"}

    def save(self, state):
        (self.dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    def resume(self, procs=(), **kw):
        a = argparse.Namespace(name="fix-a", note=None, timeout=None)
        a.__dict__.update(kw)
        self.out = io.StringIO()
        listed = None if procs is None else list(procs)
        with mock.patch.object(gemini_agent, "spawn_detached") as spawn, \
                mock.patch.object(claude_agent.handoff, "process_lines", return_value=listed), \
                mock.patch.object(claude_agent.win_pin, "pin_self"), redirect_stdout(self.out):
            return claude_agent.resume(a), spawn

    def test_resume_spawns_the_same_run(self):
        self.save(self.state)
        rc, spawn = self.resume(note="--list is allowed now")
        self.assertEqual(rc, 0)
        run_dir, args = spawn.call_args.args
        self.assertEqual(run_dir, self.dir)
        with mock.patch.object(sys, "argv", args[1:]), mock.patch.object(Path, "is_file", return_value=True):
            a = gemini_agent.parse_agent_cli("", "opus", add_extra=claude_agent._add_claude_args)
        self.assertEqual((a.cmd, a.resume, a.note, a.tree, a.task, a.model, a.account, a.effort, a.timeout, a.run_dir),
                         ("run", True, "--list is allowed now", "fix-a", "T-1", "sonnet", 1, "medium", 45, str(self.dir)))

    def test_gemini_resume_continues_the_conversation_in_the_same_run(self):
        run_dir = gemini_agent.runs_dir() / "fix-a-1"
        run_dir.mkdir(parents=True)
        state = {**self.state, "session_id": None, "conversation": "conv-1", "model": "gemini-4-neon-medium", "trial": True}
        (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
        a = argparse.Namespace(name="fix-a", note="findings in review.md", timeout=None)
        with mock.patch.object(gemini_agent, "spawn_detached") as spawn, \
                mock.patch.object(gemini_agent.win_pin, "pin_self"), redirect_stdout(io.StringIO()):
            self.assertEqual(gemini_agent.resume(a), 0)
        spawned_dir, args = spawn.call_args.args
        self.assertEqual(spawned_dir, run_dir)
        with mock.patch.object(sys, "argv", args[1:]), mock.patch.object(Path, "is_file", return_value=True):
            b = gemini_agent.parse_agent_cli("", "gemini-4-neon-medium",
                                             add_extra=lambda s: s.add_argument("--trial", action="store_true"))
        self.assertEqual((b.cmd, b.resume, b.note, b.tree, b.task, b.model, b.effort, b.timeout, b.trial, b.run_dir),
                         ("run", True, "findings in review.md", "fix-a", "T-1", "gemini-4-neon-medium", "medium", 45,
                          True, str(run_dir)))

    def test_resume_needs_a_session(self):
        self.save({**self.state, "session_id": None})
        rc, spawn = self.resume()
        self.assertEqual(rc, 1)
        spawn.assert_not_called()

    def test_resume_refuses_a_session_a_process_still_holds(self):
        self.save(self.state)
        for flag in ("--session-id", "--resume"):
            rc, spawn = self.resume(procs=["32236 claude.exe -p %s sid-1 --settings x" % flag])
            self.assertEqual(rc, 1)
            spawn.assert_not_called()
            self.assertIn("held by process 32236", self.out.getvalue())
        rc, spawn = self.resume(procs=None)
        self.assertEqual(rc, 1)
        spawn.assert_not_called()

    def test_resumed_command_continues_the_session_with_worker_limits(self):
        cmd = claude_agent.build_claude_cmd("claude", "opus", session_id="sid-1", resume=True)
        self.assertEqual(cmd[cmd.index("--resume") + 1], "sid-1")
        self.assertNotIn("--session-id", cmd)
        self.assertEqual(cmd[cmd.index("--permission-mode") + 1], "acceptEdits")
        self.assertIn("--disallowedTools", cmd)

    def test_continued_record_is_the_same_try_without_the_wait(self):
        again = gemini_agent.continued(self.state, "rule added", "2026-12-07 15:00:00")
        self.assertEqual((again["status"], again["started"], again["session_id"]), ("running", "2026-12-07 10:00:00", "sid-1"))
        self.assertEqual(again["continued"], [{"at": "2026-12-07 15:00:00", "after": "done", "note": "rule added"}])
        self.save({**again, "status": "done", "ended": "2026-12-07 15:30:00", "changed": ["trainworld/a.py"]})
        h = run_history.history(str(self.root), ["T-1"], "fix-a")
        self.assertEqual((h["runs"], h["hours"]), (1, 1.0))
        # the board row a resume puts up is newer than the record's start
        row = {"name": "fix-a", "started": datetime.fromtimestamp(run_history.latest_start(again)).astimezone().isoformat()}
        self.assertEqual(run_history.run_folder(str(self.root), row), self.dir.name)


if __name__ == "__main__":
    unittest.main()
