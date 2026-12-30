"""Unit tests for claude_agent.py worker permission lockdown (T-5362).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_claude_agent.py
"""
import argparse
import io
import json
import os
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
import tasks  # noqa: E402
import testroot  # noqa: E402
import worker_messages as wm  # noqa: E402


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
        self.assertIn("Bash(npm run check:*)", allow)
        self.assertIn("Bash(node:*)", allow)
        # the venv's python only (T-5727; bare python is it in a worker run, T-5741); the tree_guard.py --worker hook
        # decides which scripts it runs (worker_allowlist.claude_refusal, test_worker_allowlist)
        for py in ("venv/Scripts/python.exe", "venv\\Scripts\\python.exe", "python"):
            self.assertIn(f"Bash({py}:*)", allow)
        for py in ("python3", "py"):
            self.assertFalse(any(r.startswith((f"Bash({py} ", f"Bash({py}:")) for r in allow), py)
        self.assertFalse(any("commit" in r or "push" in r or "restart_serve" in r or "r2_purge" in r for r in allow))

        # Backstop denies come from worker_allowlist.claude_deny_rules + gemini_agent.PROTECTED.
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
            "Bash(npm --prefix trainworld/app run check:*)",
            "Bash(npx --prefix trainworld/app tsc --noEmit:*)",
            "Bash(npx tsc --noEmit:*)",
            "Bash(npm run test:ts --prefix trainworld/app:*)",
            "Bash(ruff check:*)",
            "Bash(cat:*)",
        ):
            self.assertIn(rule, allow)
        for r in allow:
            self.assertNotIn(" -c", r)
            for bad in ("/smoke.mjs", "agent-tree", "deploy.py", "8800", "tools/ops/", "cores.py", "tasks.py", "handoff.py"):
                self.assertNotIn(bad, r)
        for rule in ("Bash(npm:*)", "Bash(rm:*)", "Bash(mv:*)", "Bash(cp:*)", "Bash(find:*)", "Bash(sed:*)", "Bash(git:*)"):
            self.assertNotIn(rule, allow)
        for rule in (
            "Bash(git commit:*)", "Bash(git push:*)", "Bash(git reset:*)", "Bash(git stash:*)", "Bash(git checkout:*)",
            "Bash(cargo:*)", "Bash(taskkill:*)", "Bash(*8800*)", "Bash(*smoke.mjs*)",
            "Bash(python -c:*)", "Bash(python3 -c:*)", "Bash(py -c:*)",
            "Bash(rm -rf:*)", "Bash(*boto3*)", "mcp__*",
        ):
            self.assertIn(rule, deny)

    def test_what_the_session_started_ends_with_it(self):
        """A grandchild started detached (its parent gone, so taskkill /T can't find it) dies when run_until returns."""
        import subprocess
        run_dir = Path(tempfile.mkdtemp(dir=testroot.make(self)))
        pid_file = run_dir / "pid.txt"
        spawn = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
                 "creationflags=0x08000008); open(sys.argv[1], 'w').write(str(p.pid))")
        rc, why = claude_agent.run_until([sys.executable, "-c", spawn, str(pid_file)], "", run_dir, None, run_dir, None)
        self.assertEqual((rc, why), (0, None))
        pid = int(pid_file.read_text())
        alive = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                               creationflags=subprocess.CREATE_NO_WINDOW).stdout
        self.assertNotIn(str(pid), alive)

    def test_run_until_ends_hung_completed_turn_after_grace_only(self):
        """T-8139: once done_check is true, run_until waits grace then ends the tree and returns (0, None);
        before_end_job runs while a detached grandchild is still alive inside the job object."""
        import subprocess
        import time
        run_dir = Path(tempfile.mkdtemp(dir=testroot.make(self)))
        pid_file = run_dir / "grandchild.pid"
        sleeper = (
            "import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], creationflags=0x08000008); "
            "open(sys.argv[1], 'w').write(str(p.pid)); "
            "time.sleep(120)"
        )
        events = []

        def before_kill():
            pid = int(pid_file.read_text())
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                                 creationflags=subprocess.CREATE_NO_WINDOW).stdout
            events.append(("before_end_job", str(pid) in out))

        rc, why = claude_agent.run_until(
            [sys.executable, "-c", sleeper, str(pid_file)], "", run_dir, None, run_dir, time.time() + 120,
            done_check=lambda: pid_file.is_file(),
            grace=0.3,
            on_grace_end=lambda waited: events.append(("grace_end", waited >= 0.3)),
            before_end_job=before_kill,
        )
        self.assertEqual((rc, why), (0, None))
        self.assertEqual(events, [("before_end_job", True), ("grace_end", True)])
        pid = int(pid_file.read_text())
        alive = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                               creationflags=subprocess.CREATE_NO_WINDOW).stdout
        self.assertNotIn(str(pid), alive)

    def test_run_until_never_cuts_incomplete_turn_and_keeps_normal_exit_during_grace(self):
        import time
        run_dir = Path(tempfile.mkdtemp(dir=testroot.make(self)))
        grace_ends = []
        rc, why = claude_agent.run_until(
            [sys.executable, "-c", "import time; time.sleep(0.3); raise SystemExit(7)"],
            "", run_dir, None, run_dir, time.time() + 30,
            done_check=lambda: True,
            grace=10,
            on_grace_end=grace_ends.append,
        )
        self.assertEqual((rc, why), (7, None))
        self.assertEqual(grace_ends, [])

        rc2, why2 = claude_agent.run_until(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            "", run_dir, None, run_dir, time.time() + 0.3,
            done_check=lambda: False,
            grace=0.1,
            on_grace_end=grace_ends.append,
        )
        self.assertEqual((rc2, why2), (None, True))
        self.assertEqual(grace_ends, [])

    def test_run_until_prefers_completed_turn_over_deadline_during_grace(self):
        import time
        run_dir = Path(tempfile.mkdtemp(dir=testroot.make(self)))
        grace_ends = []
        rc, why = claude_agent.run_until(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            "", run_dir, None, run_dir, time.time() + 0.5,
            done_check=lambda: True,
            grace=30,
            on_grace_end=grace_ends.append,
        )
        self.assertEqual((rc, why), (0, None))
        self.assertEqual(len(grace_ends), 1)

    def test_a_held_report_is_a_message_and_only_time_ends_the_session(self):
        """T-5754/T-5755: agent_cargo.py checked exiting 1 holds the report with its text; any other failure of the
        gate is logged and lets the report through."""
        import subprocess
        said = []
        for rc, out, want in ((0, "", None), (1, "sim/ changed; run check", "sim/ changed; run check"), (2, "boom", None)):
            with mock.patch.object(claude_agent.gemini_agent.subprocess, "run",
                                   return_value=subprocess.CompletedProcess([], rc, stdout=out, stderr="")) as run:
                self.assertEqual(claude_agent.gemini_agent.report_held("C:/m/.tw-trees/mine", said.append), want)
            self.assertEqual(run.call_args.args[0][-3:], ["--tree", "mine", "checked"])
        self.assertEqual(len(said), 1)
        self.assertIn("END OF REPORT", claude_agent.gemini_agent.held_prompt("x"))

    def test_worker_hooks_include_guards_only(self):
        hooks = claude_agent.worker_settings()["hooks"]
        self.assertEqual(list(hooks.keys()), ["PreToolUse"])
        cmds = [h["command"] for entry in hooks["PreToolUse"] for h in entry["hooks"]]
        self.assertTrue(any("trainworld/tools/aws/guard.py --hook" in c for c in cmds))
        self.assertTrue(any("trainworld/tools/ops/tree_guard.py" in c for c in cmds))
        self.assertFalse(any("orchestrator.py" in c or "reports.py" in c for c in cmds))

    def test_post_tool_hook_names_the_run(self):
        run = claude_agent.runs_dir() / "demo run"
        hooks = claude_agent.worker_settings("demo", run)["hooks"]
        entry, = hooks["PostToolUse"]
        self.assertEqual(entry["matcher"], ".*")
        hook, = entry["hooks"]
        self.assertEqual(hook["timeout"], 10)
        self.assertIn(f'worker_messages.py hook "{run.as_posix()}"', hook["command"])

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
        self.repo = tasks.Root(self.root)
        self.repo.save_board({"agents": []})
        closing = mock.patch.object(gemini_agent.brief, "closing_lines", return_value=["Run the checks"])
        closing.start()
        self.addCleanup(closing.stop)
        rounds = mock.patch.object(wm, "ASK_ROUNDS", 0)
        rounds.start()
        self.addCleanup(rounds.stop)
        maps = self.root.parent
        (maps / ".tw-trees" / "fix-a" / ".git").mkdir(parents=True)
        ready = mock.patch.object(gemini_agent, "tree_unready", return_value=None)
        ready.start()
        self.addCleanup(ready.stop)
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
                mock.patch.object(gemini_agent.win_pin, "pin_self"), redirect_stdout(self.out):
            return claude_agent.resume(a), spawn

    def test_released_resume_needs_room_or_approval(self):
        self.save(self.state)
        full = [{"name": f"a{i}"} for i in range(tasks.MAX_AGENTS)]
        self.repo.save_board({"agents": full})
        rc, spawn = self.resume(her_ok=" ")
        self.assertEqual(rc, 2)
        self.assertIn("Not launched:", self.out.getvalue())
        spawn.assert_not_called()
        self.assertEqual(self.repo.board()["agents"], full)
        self.assertEqual(self.resume(her_ok="one more")[0], 0)
        rows = self.repo.board()["agents"]
        self.assertEqual(len(rows), len(full) + 1)
        for key in ("name", "tree", "model", "task"):
            self.assertEqual(rows[-1][key], self.state[key])

    def test_resume_keeps_listed_worker_at_limit(self):
        self.save(self.state)
        self.repo.save_board({"agents": [{"name": f"a{i}"} for i in range(tasks.MAX_AGENTS - 1)]})
        self.assertEqual(self.resume()[0], 0)
        full = self.repo.board()
        self.assertEqual(len(full["agents"]), tasks.MAX_AGENTS)
        rc, spawn = self.resume()
        self.assertEqual(rc, 0)
        spawn.assert_called_once()
        self.assertEqual(self.repo.board(), full)

    def test_resume_records_every_note_and_identifies_unanswered_questions(self):
        plan = self.root / "notes" / "T-1-plan.md"
        wm.save_json(self.dir / "question.json", {"n": 2, "text": "Which fruit?"})
        for reply in ("answer", "none", None):
            self.save({**self.state, "questions": [{"n": 2, "reply": reply}]})
            self.assertEqual(self.resume(note="PEAR")[0], 0)
            self.assertIn("commit it by hand", self.out.getvalue())
            text = plan.read_text(encoding="utf-8")
            if reply == "answer":
                self.assertIn("to fix-a):** PEAR", text)
                self.assertNotIn("Question:", text)
            else:
                self.assertIn('answering fix-a\'s question 2):** PEAR Question: "Which fruit?"', text)
            plan.unlink()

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

    def run_worker(self, execute, expected_rc=0):
        a = argparse.Namespace(name="fix-a", brief="b.md", task="T-1", tree="fix-a", new_tree=False, model="sonnet",
                               account=2, effort="", game=None, timeout=30, dry_run=False, run_dir=str(self.dir),
                               resume=True, note="Continue", pool="main")
        self.save(self.state)
        with (
            mock.patch.object(gemini_agent.win_pin, "pin_self"),
            mock.patch.object(claude_agent.claude_audit, "find_claude", return_value="claude"),
            mock.patch.object(claude_agent.claude_audit, "clean_env", return_value={}),
            mock.patch.object(gemini_agent, "prepare_run", return_value=("Do T-1.", gemini_agent.GAME_NONE)),
            mock.patch.object(claude_agent.run_history, "tree_snapshot", return_value={}),
            mock.patch.object(claude_agent.run_history, "changed_since", return_value=[]),
            mock.patch.object(claude_agent, "run_until", side_effect=execute),
            mock.patch.object(gemini_agent, "report_held", return_value=None),
            mock.patch.object(gemini_agent, "close_game"),
            mock.patch.object(gemini_agent, "release_cores") as release,
            mock.patch.object(gemini_agent, "sh", return_value=(0, "")),
        ):
            self.assertEqual(claude_agent.run(a), expected_rc)
        release.assert_called_once_with(a.tree, mock.ANY)
        return (self.dir / "report.md").read_text(encoding="utf-8")

    def test_dead_worker_reports_failure_in_same_session(self):
        def execute(cmd, prompt, tree, env, run, until, tick):
            (run / "claude.json").touch()
            (run / "claude-stderr.txt").touch()
            return -9, False

        report = self.run_worker(execute, expected_rc=1)
        state = wm.load_json(self.dir / "state.json", {})
        self.assertEqual(set(state), set(self.state) |
                         {"pid", "born", "resumed", "idle_s", "continued", "hook", "cost_usd", "num_turns"})
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["pid"], os.getpid())
        self.assertEqual(state["account"], 1)
        self.assertEqual(state["effort"], "medium")
        self.assertEqual(state["session_id"], "sid-1")
        self.assertIn("Claude exited -9", report)
        rec, = gemini_agent.reports.Box(str(self.root)).all()
        self.assertEqual(rec["id"], state["report"])
        self.assertEqual(rec["agent_id"], "claude-fix-a-sid-1")

    def test_answer_and_late_message_reach_the_session_once(self):
        import inbox
        prompts = []
        for name in ("question.json", "reply.json", "claude-perm.json"):
            wm.save_json(self.dir / name, {"n": 1})

        def say(text):
            with mock.patch.object(sys, "argv", ["claude_agent.py", "say", "fix-a", text]), \
                    mock.patch.object(run_history, "run_alive", return_value=True), redirect_stdout(mock.Mock()):
                self.assertEqual(claude_agent.main(), 0)

        def execute(cmd, prompt, tree, env, run, until, tick):
            prompts.append(prompt)
            self.assertEqual(cmd[cmd.index("--resume") + 1], "sid-1")
            if len(prompts) == 1:
                self.assertTrue(wm.load_json(run / "state.json", {})["hook"])
                self.assertEqual(env["TW_WORKER_QUESTION"], str(run / "question.json"))
                self.assertEqual(env["TW_WORKER_DELIVERED"], str(run / "delivered.json"))
                self.assertEqual(env["BASH_MAX_TIMEOUT_MS"], "1080000")
                self.assertIn("1080000", prompt)
                self.assertIn(wm.QUESTION_LINE, prompt)
                for name in ("question.json", "reply.json", "claude-perm.json"):
                    self.assertFalse((run / name).exists())
                wm.save_json(run / "question.json", {"n": 1, "text": "Which fruit?"})
                with mock.patch.object(inbox, "send", return_value="main") as send:
                    tick()
                    self.assertIn("claude_agent.py say fix-a", send.call_args.args[0])
                    say("PEAR")
                    tick()
                self.assertIn("PEAR", wm.load_json(run / "reply.json", {})["text"])
                say("PLUM")
            self.assertLessEqual(len(prompts), 2)
            denial = {"tool_name": "Bash", "tool_input": {"command": f"test{len(prompts)}"}}
            wm.save_json(run / "claude.json", {"result": "Complete.\nFate: done", "permission_denials": [denial]})
            (run / "claude-stderr.txt").touch()
            return 0, False

        report = self.run_worker(execute)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1].count("PLUM"), 1)
        self.assertNotIn("PEAR", prompts[1])
        self.assertEqual(wm.delivered(self.dir, {}), 2)
        self.assertIn("2 refused (Bash: test1; Bash: test2)", report)
        self.assertIn("1 question (1 answered)", report)

    def test_only_claude_takes_a_permissions_round(self):
        path = self.root / "notes" / "agent-rounds.json"
        wm.save_json(path, {"gemini": {"asked": 1}})
        calls = []

        def execute(cmd, prompt, tree, env, run, until, out_name="claude.json", **kwargs):
            calls.append(out_name)
            if out_name == "claude.json":
                (run / "claude-stderr.txt").touch()
                wm.save_json(run / out_name, {"result": "Complete.", "permission_denials": [
                    {"tool_name": "Write", "tool_input": {"file_path": "notes.md"}}]})
            else:
                self.assertEqual(cmd[cmd.index("--resume") + 1], "sid-1")
                self.assertIn("Write: notes.md", prompt)
                wm.save_json(run / out_name, {"result": "Missing write access.\nEND OF ANSWER"})
            return 0, False

        with mock.patch.object(wm, "ASK_ROUNDS", 1):
            first = self.run_worker(execute)
            later = self.run_worker(execute)
        self.assertEqual(calls, ["claude.json", "claude-perm.json", "claude.json"])
        self.assertIn("Permissions\nMissing write access.", first)
        self.assertNotIn("END OF ANSWER", first)
        self.assertNotIn("Permissions", later)
        rounds = wm.load_json(path, {})
        self.assertEqual(rounds["gemini"], {"asked": 1})
        self.assertEqual(rounds["claude"]["asked"], 1)

    def test_second_hold_ends_claude_run_with_report_and_reason(self):
        run_dir = claude_agent.runs_dir() / "fix-a-held"
        run_dir.mkdir(parents=True)
        calls = []

        def fake_run_until(_cmd, _prompt, _tree, _env, rdir, _until, tick=None):
            calls.append(1)
            payload = {"type": "result", "subtype": "success", "is_error": False,
                       "result": "worker report #%d\nFate: done" % len(calls), "session_id": "sid-held",
                       "total_cost_usd": 0.1, "num_turns": 1}
            (rdir / "claude.json").write_text(json.dumps(payload), encoding="utf-8")
            (rdir / "claude-stderr.txt").write_text("", encoding="utf-8")
            return 0, None

        a = argparse.Namespace(name="fix-a", brief="b.md", task="T-1", tree="fix-a", new_tree=False, model="sonnet",
                               account=2, effort="", game=None, timeout=30, dry_run=False, run_dir=str(run_dir),
                               resume=False, note=None, pool=None)
        with mock.patch.object(gemini_agent.win_pin, "pin_self"), \
                mock.patch.object(claude_agent.claude_audit, "find_claude", return_value="claude"), \
                mock.patch.object(claude_agent.claude_audit, "clean_env", return_value={}), \
                mock.patch.object(gemini_agent, "prepare_run", return_value=("Do T-1.", gemini_agent.GAME_NONE)), \
                mock.patch.object(claude_agent.run_history, "tree_snapshot", return_value={}), \
                mock.patch.object(claude_agent.run_history, "changed_since", return_value=[]), \
                mock.patch.object(claude_agent, "run_until", side_effect=fake_run_until), \
                mock.patch.object(gemini_agent, "report_held", return_value="sim/ changed since check"), \
                mock.patch.object(gemini_agent, "close_game"), \
                mock.patch.object(gemini_agent, "release_cores"), \
                mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            rc = claude_agent.run(a)
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), gemini_agent.MAX_HOLDS)
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "failed")
        report = (run_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("worker report #2", report)
        self.assertIn("sim/ changed since check", report)

    def test_timeout_announces_once_with_report_id_and_no_report_text(self):
        import inbox
        run_dir = claude_agent.runs_dir() / "fix-a-timeout"
        run_dir.mkdir(parents=True)
        sent = []
        ticked = []

        def fake_run_until(_cmd, _prompt, _tree, _env, _rdir, _until, tick=None):
            if tick is not None:
                tick()
                ticked.append(1)
            return None, True

        wrap_stdout = json.dumps({
            "type": "result", "subtype": "success", "is_error": False,
            "result": "secret wrapup text\nEND OF REPORT", "session_id": "sid-timeout",
            "total_cost_usd": 0.1, "num_turns": 1,
        })
        wrap_proc = argparse.Namespace(returncode=0, stdout=wrap_stdout, stderr="")
        a = argparse.Namespace(name="fix-a", brief="b.md", task="T-1", tree="fix-a", new_tree=False, model="sonnet",
                               account=2, effort="", game=None, timeout=30, dry_run=False, run_dir=str(run_dir),
                               resume=False, note=None, pool=None)
        with mock.patch.object(gemini_agent.win_pin, "pin_self"), \
                mock.patch.object(claude_agent.claude_audit, "find_claude", return_value="claude"), \
                mock.patch.object(claude_agent.claude_audit, "clean_env", return_value={}), \
                mock.patch.object(gemini_agent, "prepare_run", return_value=("Do T-1.", gemini_agent.GAME_NONE)), \
                mock.patch.object(claude_agent.run_history, "tree_snapshot", return_value={}), \
                mock.patch.object(claude_agent.run_history, "changed_since", return_value=[]), \
                mock.patch.object(claude_agent, "run_until", side_effect=fake_run_until), \
                mock.patch.object(claude_agent.subprocess, "run", return_value=wrap_proc), \
                mock.patch.object(gemini_agent, "close_game"), \
                mock.patch.object(gemini_agent, "release_cores"), \
                mock.patch.object(gemini_agent, "sh", return_value=(0, "")), \
                mock.patch.object(gemini_agent, "release_from_board") as release_board, \
                mock.patch.object(inbox, "send", side_effect=lambda msg, tw=None, roles=None: sent.append((msg, roles)) or roles[0]):
            rc = claude_agent.run(a)
        release_board.assert_not_called()
        self.assertEqual(rc, 1)
        self.assertEqual(len(ticked), 1)
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "timeout")
        self.assertEqual(len(sent), 1)
        msg, roles = sent[0]
        self.assertEqual(roles, ("main", "world"))
        self.assertTrue(msg.startswith("[report, automatic] fix-a (T-1) timeout: " + state["report"]))
        self.assertNotIn("secret wrapup text", msg)


if __name__ == "__main__":
    unittest.main()
