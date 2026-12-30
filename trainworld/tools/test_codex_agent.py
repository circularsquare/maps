"""Unit tests for codex_agent.py (T-6231). Uses fixture files only; never runs Codex.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_codex_agent.py
"""
import argparse
import io
import json
import os
import subprocess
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

import agent_tokens  # noqa: E402
import claude_agent  # noqa: E402
import close_check  # noqa: E402
import codex_agent  # noqa: E402
import codex_audit  # noqa: E402
import gemini_agent  # noqa: E402
import inbox  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402
import testroot  # noqa: E402
import twpaths  # noqa: E402
import worker_allowlist  # noqa: E402
import worker_messages  # noqa: E402

# Copied from artifacts/trainworld/scratch/plan-astra/events2.jsonl (seen 2026-12-11, npm Codex CLI 0.177.3).
SEEN_THREAD_ID = "01a267d0-0d8b-7f80-b760-ba211d4c550b"
SEEN_EVENTS = "\n".join([
    '{"type":"thread.started","thread_id":"01a267d0-0d8b-7f80-b760-ba211d4c550b"}',
    '{"type":"turn.started"}',
    '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"Done.","phase":"final_answer"}}',
    '{"type":"turn.completed","usage":{"input_tokens":37846,"cached_input_tokens":34560,"output_tokens":112}}',
]) + "\n"


def _write_rollout(sessions_root, thread_id, events, date_path=("2026", "12", "11")):
    d = Path(sessions_root).joinpath(*date_path)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"rollout-2026-12-11T20-13-00-{thread_id}.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return p


def _make_fake_tree(maps_root, name):
    tree = maps_root / ".tw-trees" / name
    (tree / "trainworld" / "notes").mkdir(parents=True, exist_ok=True)
    (tree / "trainworld" / "sample.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tree), "init", "-q", "-b", f"tw/{name}"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tree), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base"],
        check=True, capture_output=True,
    )
    git_dir = twpaths.git_dir(tree)
    (git_dir / gemini_agent.TREE_MARKER).write_text("ok\n", encoding="utf-8")
    return tree


class CodexAgentTests(unittest.TestCase):
    def setUp(self):
        rounds = mock.patch.object(worker_messages, "ASK_ROUNDS", 0)
        rounds.start()
        self.addCleanup(rounds.stop)
        self.tw = testroot.make(self)
        self.maps = self.tw.parent
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.sessions = Path(self.tmp.name) / "sessions"
        self.sessions.mkdir()

    def _args(self, name="t6231", brief_path=None, task="T-6231", tree=None, run_dir=None, resume=False, dry_run=False):
        return argparse.Namespace(
            name=name,
            brief=str(brief_path),
            task=task,
            tree=tree or name,
            new_tree=False,
            model=codex_audit.DEFAULT_MODEL,
            effort="medium",
            game=None,
            pool=None,
            timeout=30,
            dry_run=dry_run,
            run_dir=str(run_dir) if run_dir else None,
            resume=resume,
            note=None,
        )

    def test_probe_is_specific_to_the_worker_tree(self):
        path = "trainworld/checks/t6231-probe.mjs"
        prompt = codex_agent.worker_prompt("worker", self.maps / "t6231", "t6231", None, "", "")
        self.assertIn(path, prompt)
        self.assertIn("trainworld/tools/question.py", prompt)
        with mock.patch.object(worker_allowlist, "checks_scripts", return_value=[]):
            rules = worker_allowlist.codex_rules("t6231")
            self.assertNotIn("-probe.mjs", worker_allowlist.codex_rules(None))
        self.assertNotIn('pattern=["node"], decision="allow"', rules)
        self.assertEqual([line for line in rules.splitlines() if "-probe.mjs" in line], [
            f'prefix_rule(pattern=["node", {json.dumps(p)}], decision="allow")'
            for p in (path, path.replace("/", "\\"))
        ])

    def test_claude_protects_settings_recursively_and_files_individually(self):
        deny = claude_agent.worker_deny_rules()
        for tool in ("Edit", "Write"):
            self.assertIn(f"{tool}(.codex/**)", deny)
            self.assertIn(f"{tool}(trainworld/TASKS.md)", deny)
            self.assertNotIn(f"{tool}(trainworld/TASKS.md/**)", deny)

    def test_codex_rules_allows_trusted_entry_points_and_forbids_denies(self):
        rules = worker_allowlist.codex_rules("t6231")
        for sep in ("/", "\\"):
            for command in ("powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1",
                            "node trainworld/checks/agent-tree.mjs restore t6231"):
                pattern = json.dumps(command.replace("/", sep).split())
                self.assertIn(f'prefix_rule(pattern={pattern}, decision="allow")', rules)
        self.assertIn(
            'prefix_rule(pattern=["venv/Scripts/python.exe", "trainworld/tools/agent_cargo.py"], decision="allow")',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["git", "clean"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["git", "commit"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["cargo"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["aws"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["venv/Scripts/python.exe", "trainworld/tools/agent_cargo.py", "warm-seed"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["venv/Scripts/python.exe", "trainworld/tools/codex_agent.py"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["node", "trainworld/checks/smoke.mjs"], decision="forbidden"',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["node", "trainworld/checks/agent-tree.mjs", "rebase", "t6231"], decision="allow")',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["npm", "run", "check", "--prefix", "trainworld/app"], decision="allow")',
            rules,
        )
        self.assertIn(
            'prefix_rule(pattern=["npm", "run", "test:ts", "--prefix", "trainworld/app"], decision="allow")',
            rules,
        )
        self.assertNotIn('"--"', rules)
        # Never allow bare python or bare node outside the sandbox.
        self.assertNotIn('pattern=["python"], decision="allow"', rules)
        self.assertNotIn('pattern=["node"], decision="allow"', rules)
        self.assertIn("codex_agent.py", worker_allowlist.REFUSED_SCRIPTS)

    def test_build_codex_cmd_fresh_resume_and_wrapup(self):
        tree = self.maps / ".tw-trees" / "demo"
        run_dir = codex_agent.runs_dir() / "demo-run"
        roots = worker_allowlist.sandbox_roots(tree, run_dir)
        tasks_key = f'{json.dumps(str(tree / "trainworld/TASKS.md"))}="read"'
        fresh = codex_agent.build_codex_cmd("node", "codex.js", run_dir / "last.md", tree, run_dir, effort="medium")
        self.assertEqual(fresh[:3], ["node", "codex.js", "exec"])
        self.assertIn("--ignore-user-config", fresh)
        self.assertNotIn("--ignore-rules", fresh)
        self.assertNotIn("-s", fresh)
        self.assertNotIn("--add-dir", fresh)
        self.assertEqual(fresh[fresh.index("-C") + 1], str(tree))
        self.assertIn('default_permissions="astra"', fresh)
        self.assertTrue(any('trust_level="trusted"' in arg for arg in fresh))
        fresh_perm = next(arg for arg in fresh if arg.startswith("permissions.astra="))
        self.assertNotIn(":workspace_roots", fresh_perm)
        self.assertIn(tasks_key, fresh_perm)
        for root in roots:
            self.assertIn(f'{json.dumps(str(root))}="write"', fresh_perm)

        resumed = codex_agent.build_codex_cmd(
            "node", "codex.js", run_dir / "last.md", tree, run_dir, effort="medium", resume=SEEN_THREAD_ID,
        )
        self.assertEqual(resumed[:4], ["node", "codex.js", "exec", "resume"])
        self.assertNotIn("-C", resumed)
        self.assertNotIn("--add-dir", resumed)
        self.assertNotIn("--ignore-rules", resumed)
        self.assertIn('default_permissions="astra"', resumed)
        resumed_perm = next(arg for arg in resumed if arg.startswith("permissions.astra="))
        self.assertNotIn(":workspace_roots", resumed_perm)
        self.assertIn(tasks_key, resumed_perm)
        for root in roots:
            self.assertIn(f'{json.dumps(str(root))}="write"', resumed_perm)
        self.assertIn(SEEN_THREAD_ID, resumed)

        wrapup = codex_agent.build_codex_cmd(
            "node", "codex.js", run_dir / "codex-wrapup-last.md", tree, run_dir,
            effort="medium", resume=SEEN_THREAD_ID, read_only=True,
        )
        self.assertEqual(wrapup[:4], ["node", "codex.js", "exec", "resume"])
        for cmd in (fresh, resumed):
            self.assertTrue(any("worker_messages.py hook" in arg for arg in cmd))
        self.assertNotIn("--dangerously-bypass-hook-trust", wrapup)
        self.assertIn("--ignore-rules", wrapup)
        self.assertIn('sandbox_mode="read-only"', wrapup)
        self.assertNotIn('default_permissions="astra"', wrapup)

    @mock.patch.object(gemini_agent.brief, "closing_lines", return_value=["Run the checks"])
    def test_resumed_worker_delivers_a_late_message_in_the_same_thread(self, closing):
        _make_fake_tree(self.maps, "demo")
        run = codex_agent.runs_dir() / "demo-1"
        run.mkdir(parents=True)
        state_path = run / "state.json"
        gemini_agent.save_json(state_path, {"name": "demo", "tree": "demo", "status": "stopped",
                                            "thread_id": SEEN_THREAD_ID, "questions": [{"n": 1}]})
        previous = ("question.json", "reply.json", "codex-perm.jsonl", "codex-perm-stderr.txt", "codex-perm-last.md")
        for file in previous:
            gemini_agent.save_json(run / file, {"n": 1})
        prompts = []

        def execute(cmd, prompt, tree, env, rdir, until, **kwargs):
            prompts.append(prompt)
            self.assertIn(SEEN_THREAD_ID, cmd)
            self.assertEqual(env[twpaths.WORKER_QUESTION], str(run / "question.json"))
            self.assertEqual(env[twpaths.WORKER_DELIVERED], str(run / "delivered.json"))
            if len(prompts) == 1:
                (run / "messages.jsonl").write_text('{"text":"PLUM"}\n', encoding="utf-8")
            (run / "codex.jsonl").write_text(SEEN_EVENTS, encoding="utf-8")
            (run / "last.md").write_text("All done.\nFate: done\nEND OF REPORT\n", encoding="utf-8")
            return 0, False

        with (
            mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")),
            mock.patch.object(claude_agent, "run_until", side_effect=execute),
            mock.patch.object(codex_audit, "read_rollout_stats", return_value=None),
            mock.patch.object(gemini_agent, "prepare_run", return_value=("Task", "")),
            mock.patch.object(gemini_agent, "report_held", return_value=None),
            mock.patch.object(gemini_agent, "release_cores"),
        ):
            rc = codex_agent.run(self._args(name="demo", run_dir=run, resume=True))
        self.assertEqual(rc, 0)
        self.assertEqual(len(prompts), 2)
        self.assertIn("PLUM", prompts[1])
        self.assertTrue(gemini_agent.load_json(state_path, {})["hook"])
        for file in previous:
            path = run / file
            self.assertFalse(path.exists())
            self.assertTrue(path.with_stem(path.stem + "-1").exists())

    def test_worker_dies_after_answer_and_reports_failure(self):
        tree = _make_fake_tree(self.maps, "demo-tree")
        run = codex_agent.runs_dir() / "demo-1"

        def execute(cmd, prompt, tree, env, rdir, until, **kwargs):
            (run / "codex.jsonl").write_text(SEEN_EVENTS.splitlines()[0] + "\n", encoding="utf-8")
            gemini_agent.save_json(run / "question.json", {"n": 2, "text": "Which fruit?"})
            with mock.patch.object(inbox, "send", return_value="main") as send, \
                    mock.patch.object(gemini_agent, "pump_spinning"):
                kwargs["tick"]()
                self.assertIn("codex_agent.py say demo", send.call_args.args[0])
                with mock.patch.object(sys, "argv", ["codex_agent.py", "say", "demo", "PEAR"]), \
                        mock.patch.object(run_history, "run_alive", return_value=True), redirect_stdout(mock.Mock()):
                    self.assertEqual(codex_agent.main(), 0)
                kwargs["tick"]()
            self.assertIn("PEAR", gemini_agent.load_json(run / "reply.json", {})["text"])
            return -9, False

        with (
            mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")),
            mock.patch.object(claude_agent, "run_until", side_effect=execute),
            mock.patch.object(codex_audit, "read_rollout_stats", return_value=None),
            mock.patch.object(gemini_agent, "prepare_run", return_value=("Task", "")),
            mock.patch.object(gemini_agent, "release_cores") as release,
        ):
            self.assertEqual(codex_agent.run(self._args(name="demo", tree=tree.name, run_dir=run)), 1)
        release.assert_called_once_with(tree.name, mock.ANY)
        state = gemini_agent.load_json(run / "state.json", {})
        self.assertEqual(set(state), {"name", "pid", "born", "status", "started", "tree", "task", "model", "effort",
                                     "timeout", "game_arg", "banner_task", "pool", "hook", "changed", "ended",
                                     "report", "thread_id", "questions"})
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["pid"], os.getpid())
        self.assertEqual(state["effort"], "medium")
        self.assertEqual(state["thread_id"], SEEN_THREAD_ID)
        self.assertFalse((tree / codex_agent.RULES_REL).exists())
        rec, = reports.Box(str(self.tw)).all()
        self.assertEqual(rec["id"], state["report"])
        self.assertIn("Codex exited -9", rec["text"])
        self.assertIn("1 question (1 answered)", rec["text"])

    @mock.patch.object(worker_messages, "ASK_ROUNDS", 1)
    def test_permissions_turn_needs_a_thread_and_a_round(self):
        _make_fake_tree(self.maps, "demo")
        path = self.tw / "notes" / "agent-rounds.json"
        gemini = {"asked": 1, "runs": [{"name": "other"}]}
        worker_messages.save_json(path, {"gemini": gemini})
        _write_rollout(self.sessions, SEEN_THREAD_ID, [
            {"timestamp": "2099-01-01T00:00:00Z", "payload": {"type": "item_completed", "item": {
                "type": "CommandExecution", "status": "failed", "command": "write",
                "aggregated_output": twpaths.WRITE_REFUSED}}},
            {"payload": {"type": "function_call", "call_id": "one", "arguments": "copy"}},
            {"timestamp": "2099-01-01T00:00:01Z", "payload": {"type": "function_call_output", "call_id": "one",
                "output": "exec_command failed: CreateProcess rejected: blocked by policy"}},
        ])

        def execute(cmd, prompt, tree, env, rdir, until, **kwargs):
            (rdir / "codex.jsonl").write_text(events, encoding="utf-8")
            (rdir / "last.md").write_text("Finished.\nFate: done\nEND OF REPORT\n", encoding="utf-8")
            return 0, False

        def answer(cmd, prompt, cwd, events_path, stderr_path, seconds):
            Path(cmd[cmd.index("-o") + 1]).write_text("Missing write access.\nEND OF ANSWER\n", encoding="utf-8")
            return 0, False

        real_stats = codex_audit.read_rollout_stats
        with (
            mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")),
            mock.patch.object(claude_agent, "run_until", side_effect=execute),
            mock.patch.object(codex_audit, "run_codex", side_effect=answer) as turn,
            mock.patch.object(codex_audit, "read_rollout_stats",
                              side_effect=lambda tid, **kw: real_stats(tid, self.sessions, **kw)),
            mock.patch.object(gemini_agent, "prepare_run", return_value=("Task", "")),
            mock.patch.object(gemini_agent, "report_held", return_value=None),
            mock.patch.object(gemini_agent, "release_cores"),
        ):
            for name, events, count in [("missing", "", 0), ("first", SEEN_EVENTS, 1), ("later", SEEN_EVENTS, 1)]:
                run = codex_agent.runs_dir() / name
                rc = codex_agent.run(self._args(name=name, tree="demo", run_dir=run))
                self.assertEqual(rc, 0)
                self.assertEqual(turn.call_count, count)
                report = (run / "report.md").read_text(encoding="utf-8")
                if events:
                    self.assertIn("2 refused (write; copy)", report)
                if name == "first":
                    self.assertIn("Permissions\nMissing write access.", report)
                    self.assertNotIn("END OF ANSWER", report)
                else:
                    self.assertNotIn("Permissions", report)
        cmd, prompt, _, log, _, seconds = turn.call_args.args
        self.assertIn('sandbox_mode="read-only"', cmd)
        self.assertIn(SEEN_THREAD_ID, cmd)
        self.assertIn("write; copy", prompt)
        self.assertEqual((log.name, seconds), ("codex-perm.jsonl", 600))
        rounds = worker_messages.load_json(path, {})
        self.assertEqual(rounds["gemini"], gemini)
        self.assertEqual(rounds["codex"]["asked"], 1)
        self.assertEqual(rounds["codex"]["runs"][0]["name"], "first")

    def test_finished_run_records_largest_token_usage_and_cleans_rules(self):
        tree = _make_fake_tree(self.maps, "demo")
        brief = Path(self.tmp.name) / "brief.md"
        brief.write_text("Task T-6231.\nKind: Tooling.\n", encoding="utf-8")
        reset_ts = int(time.time()) + 3600
        _write_rollout(self.sessions, SEEN_THREAD_ID, [
            {"type": "event_msg", "payload": {
                "type": "token_count",
                "info": {"last_token_usage": {"total_tokens": 12500}},
                "rate_limits": {"primary": {"used_percent": 12, "resets_at": reset_ts}, "secondary": {"used_percent": 3}},
            }},
            {"type": "event_msg", "payload": {
                "type": "token_count",
                "info": {"last_token_usage": {"total_tokens": 41200}},
                "rate_limits": {"primary": {"used_percent": 20, "resets_at": reset_ts}, "secondary": {"used_percent": 4}},
            }},
            {"type": "event_msg", "payload": {
                "type": "token_count",
                "info": {"last_token_usage": {"total_tokens": 28900}},
                "rate_limits": {"primary": {"used_percent": 25, "resets_at": reset_ts}, "secondary": {"used_percent": 5}},
            }},
        ])

        rules_seen = []
        env_seen = {}

        def fake_run_until(cmd, prompt, _tree, _env, rdir, _until, tick=None, out_name="codex.jsonl", err_name="codex-stderr.txt", **kwargs):
            rules_path = Path(_tree) / codex_agent.RULES_REL
            rules_seen.append(rules_path.read_text(encoding="utf-8") if rules_path.is_file() else "")
            env_seen.update(_env)
            (rdir / out_name).write_text(SEEN_EVENTS, encoding="utf-8")
            with mock.patch.object(gemini_agent, "pump_spinning"):
                tick()
            self.assertEqual(gemini_agent.load_json(rdir / "state.json", {})["thread_id"], SEEN_THREAD_ID)
            (rdir / err_name).write_text("", encoding="utf-8")
            Path(cmd[cmd.index("-o") + 1]).write_text("All done.\nFate: done\nEND OF REPORT\n", encoding="utf-8")
            return 0, None

        real_stats = codex_audit.read_rollout_stats
        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(claude_agent, "run_until", side_effect=fake_run_until), \
             mock.patch.object(codex_audit, "read_rollout_stats", side_effect=lambda tid, **kw: real_stats(tid, self.sessions, **kw)), \
             mock.patch.object(gemini_agent, "report_held", return_value=None), \
             mock.patch.object(gemini_agent, "release_cores"), \
             mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            rc = codex_agent.run(self._args(name="demo", brief_path=brief, task="T-6231", tree="demo"))

        self.assertEqual(rc, 0)
        self.assertTrue(rules_seen and 'pattern=["git", "clean"]' in rules_seen[0])
        self.assertEqual(env_seen.get(twpaths.SANDBOXED_RUN), "1")
        self.assertTrue((self.maps / "trainworld" / "app" / "node_modules" / ".vite-temp").is_dir())
        self.assertFalse((tree / codex_agent.RULES_REL).exists())

        recs = reports.Box(str(self.tw)).all()
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec["kind"], "codex")
        self.assertEqual(rec["session"], "codex")
        self.assertEqual(rec["agent_id"], f"codex-demo-{SEEN_THREAD_ID}")
        self.assertIn("5-hour window 25% used", rec["text"])
        self.assertIn("week 5%", rec["text"])
        self.assertNotIn("END OF REPORT", rec["text"])

        toks = agent_tokens.load(str(self.tw))
        self.assertIn(rec["agent_id"], toks)
        trec = toks[rec["agent_id"]]
        self.assertEqual(trec["tokens"], 41200)
        self.assertEqual(trec["final"], 28900)
        self.assertEqual(trec["calls"], 3)
        self.assertEqual(trec["kind"], "Tooling")
        self.assertEqual(trec["session"], SEEN_THREAD_ID)

    def test_limit_event_files_limit_report_with_no_writeup_and_blocks_start(self):
        _make_fake_tree(self.maps, "lim")
        brief = Path(self.tmp.name) / "brief.md"
        brief.write_text("Task T-6231.\nKind: Tooling.\n", encoding="utf-8")
        reset_ts = int(time.time()) + 7200
        _write_rollout(self.sessions, SEEN_THREAD_ID, [
            {"type": "event_msg", "payload": {
                "type": "token_count",
                "info": {"last_token_usage": {"total_tokens": 15000}},
                "rate_limits": {
                    "primary": {"used_percent": 100, "resets_at": reset_ts},
                    "secondary": {"used_percent": 15, "resets_at": reset_ts + 86400},
                    "rate_limit_reached_type": "primary",
                },
            }},
        ])
        # Invented limit event wording (rollout field names are seen).
        limit_events = "\n".join([
            f'{{"type":"thread.started","thread_id":"{SEEN_THREAD_ID}"}}',
            '{"type":"turn.failed","error":{"message":"You have reached your usage limit. Try again in 2 hours."}}',
        ]) + "\n"

        def fake_limit_run(cmd, prompt, _tree, _env, rdir, _until, tick=None, out_name="codex.jsonl", err_name="codex-stderr.txt", **kwargs):
            (rdir / out_name).write_text(limit_events, encoding="utf-8")
            (rdir / err_name).write_text("", encoding="utf-8")
            return 1, None

        real_stats = codex_audit.read_rollout_stats
        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(claude_agent, "run_until", side_effect=fake_limit_run), \
             mock.patch.object(codex_audit, "run_codex", side_effect=AssertionError("must not run write-up on limit")), \
             mock.patch.object(codex_audit, "read_rollout_stats", side_effect=lambda tid, **kw: real_stats(tid, self.sessions, **kw)), \
             mock.patch.object(gemini_agent, "release_cores"), \
             mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            rc = codex_agent.run(self._args(name="lim", brief_path=brief, task="T-6231", tree="lim"))

        self.assertEqual(rc, 3)
        self.assertTrue(codex_audit.limit_path().is_file())
        recs = reports.Box(str(self.tw)).all()
        self.assertEqual(len(recs), 1)
        self.assertIn("Stopped at Astra's usage limit until ", recs[0]["text"])
        self.assertIn("resume with codex_agent.py resume lim after that.", recs[0]["text"])

        # A subsequent start while limit.json is in the future exits 3 without creating a run folder.
        before_dirs = set(codex_agent.runs_dir().iterdir()) if codex_agent.runs_dir().is_dir() else set()
        err = io.StringIO()
        with mock.patch.object(gemini_agent, "spawn_detached", side_effect=AssertionError("must not spawn")), \
             redirect_stderr(err):
            rc2 = codex_agent.start(self._args(name="lim2", brief_path=brief, task="T-6231", tree="lim"))
        self.assertEqual(rc2, 3)
        self.assertIn("Astra's usage limit is reached until ", err.getvalue())
        after_dirs = set(codex_agent.runs_dir().iterdir()) if codex_agent.runs_dir().is_dir() else set()
        self.assertEqual(before_dirs, after_dirs)

    def test_timeout_writeup_splits_notes_and_appends_to_notes_file(self):
        tree = _make_fake_tree(self.maps, "to")
        note = tree / "trainworld" / "notes" / "T-6231.md"
        note.write_text("# Existing\n", encoding="utf-8")
        brief = Path(self.tmp.name) / "brief.md"
        brief.write_text("Task T-6231.\nKind: Tooling.\n", encoding="utf-8")

        def fake_timeout(cmd, prompt, _tree, _env, rdir, _until, tick=None, out_name="codex.jsonl", err_name="codex-stderr.txt", **kwargs):
            (rdir / out_name).write_text(f'{{"type":"thread.started","thread_id":"{SEEN_THREAD_ID}"}}\n', encoding="utf-8")
            (rdir / err_name).write_text("", encoding="utf-8")
            return None, True

        wrap_cmds = []

        def fake_wrapup(cmd, prompt, cwd, events_path, stderr_path, timeout_sec):
            wrap_cmds.append(cmd)
            Path(events_path).write_text(SEEN_EVENTS, encoding="utf-8")
            Path(stderr_path).write_text("", encoding="utf-8")
            Path(cmd[cmd.index("-o") + 1]).write_text(
                "Short report.\nFate: left: tests\n\n## Notes\nTried X, found Y.\nEND OF REPORT\n",
                encoding="utf-8",
            )
            return 0, False

        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(claude_agent, "run_until", side_effect=fake_timeout), \
             mock.patch.object(codex_audit, "run_codex", side_effect=fake_wrapup), \
             mock.patch.object(codex_audit, "read_rollout_stats", return_value=None), \
             mock.patch.object(gemini_agent, "release_cores"), \
             mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            rc = codex_agent.run(self._args(name="to", brief_path=brief, task="T-6231", tree="to"))

        self.assertEqual(rc, 1)
        self.assertEqual(len(wrap_cmds), 1)
        self.assertIn('sandbox_mode="read-only"', wrap_cmds[0])
        self.assertIn("--ignore-rules", wrap_cmds[0])
        self.assertIn("Tried X, found Y.", note.read_text(encoding="utf-8"))
        rec = reports.Box(str(self.tw)).all()[-1]
        self.assertIn("Short report.", rec["text"])
        self.assertNotIn("Tried X, found Y.", rec["text"])

    def test_runner_kinds_and_reviewers_and_session_held(self):
        self.assertIn(("codex", "agents"), run_history.RUNNER_DIRS)
        self.assertEqual([w for w, _ in close_check.reviewers_for("codex", True)], ["Neon", "Claude Opus"])
        self.assertEqual([w for w, _ in close_check.reviewers_for("gemini", True)], ["Astra", "Claude Opus"])
        self.assertEqual([w for w, _ in close_check.reviewers_for("claude", True)], ["Neon", "Claude Opus"])
        self.assertEqual([w for w, _ in close_check.reviewers_for(None, True)], ["Neon", "Claude Opus"])

        box = reports.Box(str(self.tw))
        box.write({"id": "r-c", "at": "2026-12-11T20:00:00Z", "name": "a", "task": "T-6231",
                   "kind": "codex", "text": "Done.\nFate: done"})
        r = tasks.Root(str(self.tw))
        rec, _ = tasks.newest_report(r, "T-6231")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["id"], "r-c")

        with mock.patch.object(claude_agent.handoff, "process_lines",
                               return_value=[f"4321 node codex.js exec resume --json {SEEN_THREAD_ID} -"]):
            why = claude_agent.session_held(SEEN_THREAD_ID, flags=("",))
        self.assertIsNotNone(why)
        self.assertIn("4321", why)

    def test_dry_run_prints_cmd_rules_and_prompt(self):
        brief = Path(self.tmp.name) / "brief.md"
        brief.write_text("Test brief\n", encoding="utf-8")
        buf = io.StringIO()
        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             redirect_stdout(buf):
            rc = codex_agent._dry_run(self._args(name="dry", brief_path=brief, dry_run=True), self.maps / ".tw-trees" / "dry")
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("CMD:", out)
        self.assertIn("RULES:", out)
        self.assertIn("PROMPT:", out)
        self.assertIn("agent_cargo.py", out)

    def test_turn_finished_requires_turn_completed_and_nonempty_last_md(self):
        log = Path(self.tmp.name) / "codex.jsonl"
        last = Path(self.tmp.name) / "last.md"
        self.assertFalse(codex_agent._turn_finished(log, last))
        log.write_text(SEEN_EVENTS, encoding="utf-8")
        self.assertFalse(codex_agent._turn_finished(log, last))
        last.write_text("   \n", encoding="utf-8")
        self.assertFalse(codex_agent._turn_finished(log, last))
        last.write_text("Done.\nEND OF REPORT\n", encoding="utf-8")
        self.assertTrue(codex_agent._turn_finished(log, last))
        log.write_text(SEEN_EVENTS.splitlines()[0] + "\n" + SEEN_EVENTS.splitlines()[2] + "\n", encoding="utf-8")
        self.assertFalse(codex_agent._turn_finished(log, last))
        log.write_text('{"type":"turn.failed","error":{"message":"limit"}}\n', encoding="utf-8")
        self.assertFalse(codex_agent._turn_finished(log, last))

    def test_extra_games_closed_before_job_end_and_named_in_report_and_last_md_reset(self):
        _make_fake_tree(self.maps, "extra")
        brief = Path(self.tmp.name) / "brief.md"
        brief.write_text("Task T-8139.\nKind: Tooling.\n", encoding="utf-8")
        call_n = []
        close_calls = []
        last_existed_at_start = []

        def fake_prepare(a, tr, rdir, st, spath, say):
            st["game"] = {"port": 6104, "vite_pid": 999999, "vite_born": 1}
            return "Task", ""

        def fake_run_until(cmd, prompt, _tree, _env, rdir, _until, tick=None, out_name="codex.jsonl",
                           err_name="codex-stderr.txt", done_check=None, grace=None,
                           on_grace_end=None, before_end_job=None):
            call_n.append(1)
            last_p = Path(cmd[cmd.index("-o") + 1])
            last_existed_at_start.append(last_p.exists())
            self.assertEqual(grace, codex_agent.TURN_EXIT_GRACE_S)
            (rdir / out_name).write_text(SEEN_EVENTS, encoding="utf-8")
            self.assertFalse(done_check())
            last_p.write_text("All done.\nFate: done\nEND OF REPORT\n", encoding="utf-8")
            self.assertTrue(done_check())
            if len(call_n) == 1:
                (rdir / "messages.jsonl").write_text('{"text":"PEAR"}\n', encoding="utf-8")
            else:
                on_grace_end(30.4)
            before_end_job()
            return 0, None

        def fake_close_other(tr, skip_port, say):
            close_calls.append(skip_port)
            if len(close_calls) == 1:
                return [(6161, True)]
            if len(close_calls) == 2:
                return [(6162, False)]
            return []

        with mock.patch.object(codex_audit, "find_codex", return_value=("node", "codex.js")), \
             mock.patch.object(claude_agent, "run_until", side_effect=fake_run_until), \
             mock.patch.object(codex_audit, "read_rollout_stats", return_value=None), \
             mock.patch.object(gemini_agent, "prepare_run", side_effect=fake_prepare), \
             mock.patch.object(gemini_agent, "close_game") as close_hosted, \
             mock.patch.object(gemini_agent, "close_other_games", side_effect=fake_close_other), \
             mock.patch.object(gemini_agent, "report_held", return_value=None), \
             mock.patch.object(gemini_agent, "release_cores"), \
             mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            rc = codex_agent.run(self._args(name="extra", brief_path=brief, task="T-8139", tree="extra"))

        self.assertEqual(rc, 0)
        self.assertEqual(last_existed_at_start, [False, False])
        self.assertEqual(close_calls, [6104, 6104, 6104])
        close_hosted.assert_called_once()
        rec = reports.Box(str(self.tw)).all()[-1]
        self.assertIn("closed game port :6161", rec["text"])
        self.assertIn("could not close game port :6162", rec["text"])
        run_dir = next(codex_agent.runs_dir().glob("extra-*"))
        self.assertIn("codex stayed alive 30 s after turn.completed and last.md",
                      (run_dir / "runner.txt").read_text(encoding="utf-8"))

    def test_stop_cleans_rules_and_closes_other_games(self):
        tree = self.maps / ".tw-trees" / "s1"
        with mock.patch.object(codex_agent, "cleanup_rules") as clean, \
             mock.patch.object(gemini_agent, "close_other_games") as close_other:
            codex_agent._on_stop(tree)
        clean.assert_called_once_with(tree)
        close_other.assert_called_once_with(tree, None, print)


if __name__ == "__main__":
    unittest.main()
