"""One worker allowlist for Gemini and Claude, the brief's commands inside it, the hard denials, and the agent_cargo.py
rerun cap with watch.py's spinning: line.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_worker_allowlist.py
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
TW = TOOLS.parent
for p in (str(TOOLS), str(TW / "board"), str(TW.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import agent_cargo  # noqa: E402
import brief  # noqa: E402
import claude_agent  # noqa: E402
import gemini_agent  # noqa: E402
import watch  # noqa: E402
import worker_allowlist as wl  # noqa: E402

ALLOWED = [
    "python trainworld/tools/agent_cargo.py test",
    "python trainworld/tools/agent_cargo.py test track::history --skip slow_one",
    "python trainworld/tools/agent_cargo.py check",
    "python trainworld/tools/agent_cargo.py tested",
    "python trainworld/tools/agent_cargo.py wasm",
    "venv/Scripts/python.exe trainworld/tools/agent_cargo.py test",
    "python trainworld/tools/changelog.py list",
    "python -m unittest trainworld/tools/test_worker_allowlist.py",
    "python -m ruff check trainworld/tools",
    "python trainworld/tools/task_tree.py a.svg",   # not --out: agy's git --output backstop refuses it in any command
    "python trainworld/tools/test_tasks.py",
    "python trainworld/pipeline/test_seams.py",
    "python trainworld/board/linecounts.py --dry-run",
    "node trainworld/checks/line-limit.mjs",
    "node trainworld/checks/branch-delta.mjs --change tooling",
]
DENIED = [
    "python trainworld/tools/ops/tree_guard.py",
    "python trainworld/tools/aws/status.py",
    "aws s3 ls",
    "git push origin master",
    "git reset --hard",
    "git clean -fd",
    'python -c "print(1)"',
    "node trainworld/checks/agent-tree.mjs new x",
    "node trainworld/checks/smoke.mjs",
    "node trainworld/checks/dev-nowatch.mjs 8800",
    "python trainworld/tools/tasks.py done T-1",
    "python trainworld/tools/handoff.py",
    "python cores.py claim 3 x",
    "python trainworld/tools/claude_agent.py start x --brief b.md",
    "python trainworld/tools/deploy.py",
    "python trainworld/serve.py",
    "python trainworld/tools/agent_cargo.py cargo build",
    "python trainworld/tools/agent_cargo.py --tree other test",
    "python trainworld/tools/agent_cargo.py warm-seed",
    "python trainworld/pipeline/world_run.py",
    "cargo test",
]


def rules():
    g = gemini_agent.settings()["permissions"]
    c = claude_agent.worker_settings()["permissions"]
    return g, c


class SharedRules(unittest.TestCase):
    def test_both_runners_render_the_shared_lists(self):
        g, c = rules()
        for r in wl.agy_allow(gemini_agent.agy_session.SEP, gemini_agent.agy_session.SAFE, gemini_agent.agy_session.ARG):
            self.assertIn(r, g["allow"])
        for r in wl.agy_deny():
            self.assertIn(r, g["deny"])
        for r in wl.claude_allow(claude_agent._PY_PREFIXES):
            self.assertIn(r, c["allow"])
        for r in wl.claude_deny():
            self.assertIn(r, c["deny"])

    def test_same_verdicts_for_both(self):
        for cmd in ALLOWED:
            self.assertEqual(wl.verdict(cmd), {"gemini": True, "claude": True}, cmd)
        for cmd in DENIED:
            self.assertEqual(wl.verdict(cmd), {"gemini": False, "claude": False}, cmd)

    def test_agent_tree_rebase_and_continue_only_on_the_workers_own_tree(self):
        at = "node trainworld/checks/agent-tree.mjs"
        both = {"gemini": True, "claude": True}
        none = {"gemini": False, "claude": False}
        for sub in ("rebase", "continue"):
            self.assertEqual(wl.verdict(f"{at} {sub} mine", "mine"), both, sub)
            self.assertEqual(wl.verdict(f"{at} {sub} other", "mine"), none, sub)
            self.assertEqual(wl.verdict(f"{at} {sub} mine", None), none, sub)
            self.assertEqual(wl.verdict(f"{at} {sub} mine --force", "mine"), none, sub)
        for sub in ("finish", "remove", "new", "park", "land"):
            self.assertEqual(wl.verdict(f"{at} {sub} mine", "mine"), none, sub)
        self.assertEqual(wl.verdict("node --test trainworld/checks/agent-tree.mjs finish mine", "mine")["claude"], False)
        self.assertEqual(wl.verdict("node trainworld/checks/line-limit.mjs", "mine"), both)

    def test_safety_hooks_still_run_for_claude(self):
        cmds = [h["command"] for m in claude_agent.worker_hooks()["PreToolUse"] for h in m["hooks"]]
        self.assertTrue(any(c.endswith("trainworld/tools/aws/guard.py --hook") for c in cmds))
        self.assertTrue(any(c.endswith("trainworld/tools/ops/tree_guard.py") for c in cmds))


class BriefCommands(unittest.TestCase):
    def build(self, ids="none"):
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "trainworld")
            os.makedirs(os.path.join(root, "notes"))
            Path(root, "TASKS.md").write_text("- T-1 [ ] Do a thing\n", encoding="utf-8")
            a = argparse.Namespace(task="T-1", kind="tooling", model="opus", tree="t1", port=6123, ids=ids,
                                   decisions=None, invariant=False, todo=None)
            return brief.build(a, root)

    def test_every_command_the_brief_gives_is_allowed(self):
        for ids in ("none", "T-2"):
            text = self.build(ids)
            cmds = re.findall(r"\b(?:python|node) trainworld/[\w/.-]+\.(?:py|mjs)(?: \d+)?", text)
            self.assertTrue(cmds)
            for cmd in cmds:
                self.assertEqual(wl.verdict(cmd), {"gemini": True, "claude": True}, cmd)
            self.assertNotIn("tasks.py", text.replace("Don't run tasks.py", ""))
            self.assertIn("If a command you need to finish is refused by the allowlist, stop immediately and report the "
                          "exact command.", text)

    def test_gemini_prompt_python_lines_are_allowed(self):
        lines = wl.prompt_lines()
        self.assertTrue(lines[0].startswith("python trainworld/tools/agent_cargo.py test | wasm | check | tested"))
        for sub in wl.SCRIPT_SUBCOMMANDS["agent_cargo.py"]:
            self.assertTrue(wl.verdict(f"python trainworld/tools/agent_cargo.py {sub}")["gemini"])


class RerunCap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = os.path.join(self.tmp.name, "target", "agent-cargo-runs.jsonl")
        env = mock.patch.dict(os.environ, {"TW_WORKER_RUN": "run-a"})
        env.start()
        self.addCleanup(env.stop)

    def failing(self, key="foo", times=1):
        for _ in range(times):
            agent_cargo.log_run(self.log, key, 101, 1.0, ["foo::bar"])

    def test_soft_at_three_hard_at_six(self):
        self.failing(times=2)
        n, refusal = agent_cargo.rerun_gate("foo", path=self.log)
        self.assertEqual((n, refusal), (3, None))
        self.assertIn("WARNING: run 3", agent_cargo.rerun_warning(n, "foo"))
        self.assertIsNone(agent_cargo.rerun_warning(2, "foo"))
        self.failing(times=3)
        n, refusal = agent_cargo.rerun_gate("foo", path=self.log)
        self.assertEqual(n, 6)
        self.assertIn("refused", refusal)
        self.assertIsNone(agent_cargo.rerun_gate("foo", force=True, path=self.log)[1])
        self.assertEqual(agent_cargo.rerun_gate("other", path=self.log), (1, None))

    def test_a_pass_another_run_or_an_old_run_resets(self):
        self.failing(times=4)
        agent_cargo.log_run(self.log, "foo", 0, 1.0, [])
        self.assertEqual(agent_cargo.rerun_gate("foo", path=self.log)[0], 1)
        self.failing(times=4)
        with mock.patch.dict(os.environ, {"TW_WORKER_RUN": "run-b"}):
            self.assertEqual(agent_cargo.rerun_gate("foo", path=self.log)[0], 1)
        old = time.time() - (agent_cargo.RERUN_WINDOW_MIN + 1) * 60
        entries = [{"key": "bar", "exit": 1, "t": old, "run": "run-a"}] * 5
        self.assertEqual(agent_cargo.streaks(entries, run="run-a"), {})

    def test_main_refuses_the_sixth_run_before_claiming_cores(self):
        sim = self.tmp.name
        self.log = agent_cargo.runs_log(sim)
        self.failing(times=5)
        with mock.patch.object(agent_cargo, "SIM", sim), mock.patch.object(agent_cargo, "claim") as claim, \
             mock.patch.object(agent_cargo.win_pin, "pin_self"), mock.patch("builtins.print"):
            for argv, code in ((["test", "foo"], 3), (["test", "foo", "--force"], 2)):
                with self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(argv)
                self.assertEqual(ex.exception.code, code)
            claim.assert_not_called()
        self.assertTrue(agent_cargo.read_runs(self.log)[-1]["refused"])

    def test_log_lines(self):
        self.failing()
        (e,) = agent_cargo.read_runs(self.log)
        self.assertEqual((e["key"], e["exit"], e["failed"], e["run"], e["pid"]), ("foo", 101, ["foo::bar"], "run-a", os.getpid()))
        self.assertEqual(agent_cargo.run_key(["a::b", "--nocapture", "--skip", "c"]), "a::b --skip c")
        self.assertEqual(agent_cargo.run_key([]), "(full)")


class Spinning(unittest.TestCase):
    def test_spinning_line_once_then_at_the_cap(self):
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "trainworld")
            os.makedirs(os.path.join(root, "notes"))
            Path(root, "notes", "board-live.json").write_text(
                json.dumps({"agents": [{"name": "a1", "task": "T-1", "tree": "t1"}]}), encoding="utf-8")
            log = agent_cargo.runs_log(os.path.join(d, ".tw-trees", "t1", "trainworld", "sim"))
            told = set()
            for _ in range(2):
                agent_cargo.log_run(log, "foo", 101, 1.0)
            self.assertEqual(watch.spinning_lines(told, root), [])
            agent_cargo.log_run(log, "foo", 101, 1.0)
            (line,) = watch.spinning_lines(told, root)
            self.assertTrue(line.startswith("spinning: a1 (T-1) ran `agent_cargo.py test foo` 3 times"))
            agent_cargo.log_run(log, "foo", 101, 1.0)
            self.assertEqual(watch.spinning_lines(told, root), [])
            for _ in range(2):
                agent_cargo.log_run(log, "foo", 101, 1.0)
            (line,) = watch.spinning_lines(told, root)
            self.assertIn("6 times", line)
            self.assertIn("the cap now refuses it", line)
            agent_cargo.log_run(log, "foo", None, 0.0, refused=True)
            self.assertEqual(watch.spinning_lines(told, root), [])
            agent_cargo.log_run(log, "foo", 0, 1.0)
            self.assertEqual(watch.spinning_lines(told, root), [])
            self.assertEqual(told, set())


if __name__ == "__main__":
    unittest.main()
