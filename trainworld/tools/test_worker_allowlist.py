"""One worker allowlist for Gemini and Claude, the brief's commands inside it, the hard denials, and the agent_cargo.py
rerun cap with watch.py's spinning: line.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_worker_allowlist.py
"""
import argparse
import json
import os
import re
import subprocess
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
    "venv\\Scripts\\python.exe -I trainworld\\pipeline\\world_plan.py airports",
    wl._bash_path(f"{wl.MAPS.as_posix()}/{wl.VENV_PY}") + " trainworld/tools/changelog.py add x --task T-1 --by w",
    "python trainworld/pipeline/seams.py --dry",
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
    "python trainworld/pipeline/world_plan.py",
    "python trainworld/pipeline/world_plan.py zones --countries FR",
    "python trainworld/pipeline/seams.py",
    "python trainworld/notes/T-3455/kit/plan_edit.py x.json --go",
    "cargo test",
    # the T-5576 review: case, quotes, scripts that write packs or act outside the tree, 8800 spelled apart
    "python trainworld/tools/Tasks.py list",
    "python trainworld/tools/Agent_cargo.py cargo build",
    'python trainworld/tools/agent_cargo.py "cargo" build',
    'python trainworld/tools/agent_cargo.py ca""rgo build',
    "python trainworld/tools/packzip.py pack x trainworld/data/packs",
    "python trainworld/tools/country/restore.py --go",
    "python trainworld/tools/opensource/export.py",
    "node trainworld/checks/dev-nowatch.mjs 88''00",
]
# Claude only: Gemini's script paths take no "..", Claude's * does, so any ".." is refused there; Ops/ and the 0x port
# reach rules Gemini's allow list never matches (and the 0x port is a known gap for Gemini).
CLAUDE_DENIED = [
    "python trainworld/tools/../pipeline/world_run.py",
    "python trainworld/tools/Ops/snap8800.py",
    "python trainworld/tools/Aws/bench.py up",
    "node --test trainworld/checks/Smoke.mjs",
    "python trainworld/tools/agent_cargo.py  cargo build",
    "node trainworld/checks/dev-nowatch.mjs 0x2260",
    "../../venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_seams.py",
    "npx vite-node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/mine/x.ts",
    "git status && python trainworld/tools/Tasks.py list",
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
        for r in wl.claude_allow():
            self.assertIn(r, c["allow"])
        for r in wl.claude_deny():
            self.assertIn(r, c["deny"])

    def test_same_verdicts_for_both(self):
        for cmd in ALLOWED:
            self.assertEqual(wl.verdict(cmd), {"gemini": True, "claude": True}, cmd)
        for cmd in DENIED:
            self.assertEqual(wl.verdict(cmd), {"gemini": False, "claude": False}, cmd)
        for cmd in CLAUDE_DENIED:
            self.assertFalse(wl.verdict(cmd)["claude"], cmd)
        self.assertEqual(wl.verdict("git log --oneline master..HEAD"), {"gemini": True, "claude": True})

    def test_claude_wildcard_rules_have_a_shape_claude_code_matches(self):
        allow = wl.claude_allow()
        self.assertEqual([r for r in allow if r.endswith(":*)") and "*" in r[:-3]], [])
        for py in ("python", "py", wl.VENV_PY):
            for script in ("trainworld/tools/*.py", "trainworld/pipeline/test_*.py"):
                self.assertIn(f"Bash({py} {script})", allow)
                self.assertIn(f"Bash({py} {script} *)", allow)
        self.assertIn(r"Bash(python trainworld\tools\\*.py *)", allow)
        for cmd in (r"python trainworld\tools\task_tree.py", r"python trainworld\tools\task_tree.py a.svg"):
            self.assertTrue(wl.claude_ok(cmd, allow, []), cmd)
        for d in wl.REFUSED_DIRS:   # the deny rule itself, without the hook
            self.assertTrue(any(wl._claude_rule_regex(r[5:-1]).fullmatch(rf"python trainworld\tools\{d}\x.py")
                                for r in wl.claude_deny()), d)
        run = "python trainworld/tools/x.py"
        self.assertFalse(wl.claude_ok(run, ["Bash(python trainworld/tools/*.py:*)"], []))
        self.assertFalse(wl.claude_ok(run, ["Bash(python trainworld/tools/*.py *)"], []))
        self.assertTrue(wl.claude_ok(run + " a", ["Bash(python trainworld/tools/*.py *)"], []))
        self.assertTrue(wl.claude_ok(run, [f"Bash({run} *)"], []))
        for cmd in ("node --check trainworld/checks/play.mjs", "node -e 1", "jq . a.json"):
            self.assertFalse(wl.verdict(cmd)["claude"], cmd)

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

    def test_scratch_folder_is_written_and_runs_only_own_scripts_on_the_venv(self):
        mine, py = wl.scratch_dir("mine"), f"{wl.MAPS.as_posix()}/{wl.VENV_PY}"
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        for cmd in (f"{py} -I {mine}/repro.py", f"{py} {mine}/geos_version.py", f"{py} -I {mine}/peek.py a.json --zone uz",
                    f"{wl.VENV_PY} -I {mine}/repro.py", wl._bash_path(py) + f" {wl._bash_path(mine)}/repro.py",
                    f"{py} -I {mine}/repro.py".replace("/", "\\")):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in (f"node {mine}/shot.mjs", f"node --test {mine}/a.mjs",
                    f"python -I {mine}/peek.py a.json", f"py {mine}/peek.py",                  # not the venv's python
                    f"{py} {wl.scratch_dir('other')}/repro.py",                                # another agent's folder
                    f"{py} {mine}/sub/repro.py", f"{py} {mine}/repro.txt", f"{py} {mine}/../other/repro.py",
                    f"{py} {mine}/ x.py", f"{py} {mine}/a.mjs x.py",
                    f"{py} artifacts/trainworld/scratch/mine/repro.py",                       # through the tree's link
                    f"{py} C:/Users/anita/x/repro.py", f"{py} trainworld/data/repro.py",       # outside scratch
                    f'{py} -c "print(1)"', f"{py} -m repro", f"{py} -I -c 1 {mine}/repro.py",
                    f"{py} {mine}/tasks.py"):                                                    # refused names still refused
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)
        self.assertEqual(wl.verdict(f"{py} -I {mine}/repro.py"), none)   # no tree, no scratch folder
        self.assertEqual(wl.verdict(f"node trainworld/checks/play.mjs do 'shot(\"{mine}/a.png\")'", "mine"),
                         {"gemini": True, "claude": True})
        self.assertIn(f"write_file({mine})", gemini_agent.settings("mine")["permissions"]["allow"])
        self.assertIn(f"Write(/{wl._bash_path(mine)}/**)", claude_agent.worker_settings("mine")["permissions"]["allow"])

    def test_figure_diff_writes_only_in_sim_target_or_the_scratch_folder(self):
        mine, sn, fig = wl.scratch_dir("mine"), "python trainworld/checks/save_net.py", "python trainworld/tools/agent_cargo.py figures"
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        ok = [
            f"{sn} trainworld/T-007-real-nyc.save trainworld/sim/target/figures-nyc.net",
            f"{sn} C:/x/a.save {mine}/nyc.net",
            f"{sn} a.save {wl._bash_path(mine)}/nyc.net",
            "venv\\Scripts\\python.exe -I trainworld\\checks\\save_net.py a.save trainworld\\sim\\target\\figures-nyc.net",
            f"{fig} --zones nyc --rounds 3",
            f"{fig} --zones nyc --save trainworld/sim/target/figures-nyc.net --rounds 3 --lines trainworld/sim/target/figures-l.tsv",
            f"{fig} --zones nyc --save {mine}/nyc.net --rounds 3 --lines {mine}/l.tsv --meta trainworld/sim/target/figures-m.tsv",
        ]
        refused = [
            f"{sn} a.save C:/Users/anita/x.net",                                  # outside the tree
            f"{sn} a.save trainworld/data/packs/real/nyc.save",                    # through the tree's link
            f"{sn} a.save artifacts/trainworld/scratch/mine/x.net",                # the scratch folder through the link
            f"{sn} a.save trainworld/sim/target/agent-cargo-runs.jsonl",           # agent_cargo's own file
            f"{sn} a.save trainworld/sim/target/figures-a/b.net",
            f"{sn} a.save trainworld/sim/target/figures-..",
            f"{sn} a.save {wl.scratch_dir('other')}/x.net",
            f"{sn} trainworld/sim/target/figures-a.net trainworld/T-007-real-nyc.save",   # the save written over
            f"{sn} a.save trainworld/sim/target/figures-a.net trainworld/T-007-real-nyc.save",
            f"{fig} --zones nyc --lines C:/Users/anita/x.tsv",
            f"{fig} --zones nyc --meta trainworld/app/src/game/registry.json --rounds 3",
            f"{fig} --lines trainworld/sim/target/figures-a.tsv --meta trainworld/T-007-real-nyc.save",
            f'{fig} --zones nyc --li""nes C:/x.tsv',
            f'{fig} --zones nyc --lines "C:/a b.tsv"',
            f"{fig} --lines --zones nyc",
            "python trainworld/tools/agent_cargo.py --tree other figures --zones nyc",
        ]
        for cmd in ok:
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in refused:
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)
        g = gemini_agent.settings("mine")["permissions"]
        figure_deny = wl.agy_deny("mine")[-1]
        for cmd in refused[9:15]:   # agy's tools rule allows figures; the figure deny is what refuses these
            self.assertTrue(wl.agy_ok(cmd, g["allow"], [r for r in g["deny"] if r != figure_deny]), cmd)
        self.assertEqual(wl.verdict(f"{sn} a.save {mine}/nyc.net"), none)   # no tree, no scratch folder
        self.assertFalse(wl.verdict(f"{fig} --lines trainworld/sim/target/figures-x/../../../data/x", "mine")["claude"])
        self.assertTrue(any("save_net.py" in l for l in wl.prompt_lines("mine")))
        here = os.path.abspath("x.tsv")
        self.assertEqual(agent_cargo.figure_args(["--zones", "nyc", "--lines", "x.tsv", "--meta", here, "--save", "--x"]),
                         ["--zones", "nyc", "--lines", here, "--meta", here, "--save", "--x"])

    def test_safety_hooks_still_run_for_claude(self):
        cmds = [h["command"] for m in claude_agent.worker_hooks()["PreToolUse"] for h in m["hooks"]]
        self.assertTrue(any(c.endswith("trainworld/tools/aws/guard.py --hook") for c in cmds))
        self.assertTrue(any(c.endswith("trainworld/tools/ops/tree_guard.py --worker") for c in cmds))

    def hook(self, tool_input, *args, cwd=None):
        r = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), *args], input=json.dumps(
            {"tool_input": tool_input, "cwd": cwd}), capture_output=True, text=True, **gemini_agent.hidden())
        return r.returncode

    def test_tree_guard_refuses_the_tree_links_and_worker_commands(self):
        tree = "C:/m/.tw-trees/mine"
        for j in wl.JUNCTIONS:
            self.assertEqual(self.hook({"file_path": f"{tree}/{j}/x.json"}), 2, j)
            self.assertIn(f"Edit({j}/**)", claude_agent.worker_deny_rules())
            self.assertIn(j, gemini_agent.PROTECTED)
        self.assertEqual(self.hook({"file_path": f"{tree}\\Trainworld\\Data\\packs\\a.pack"}), 2)
        self.assertEqual(self.hook({"file_path": f"{tree}/trainworld/notes/T-1.md"}), 0)
        self.assertEqual(self.hook({"file_path": "C:/m/artifacts/trainworld/scratch/mine/a.png"}), 0)
        self.assertEqual(self.hook({"command": "python trainworld/tools/Tasks.py list"}, "--worker"), 2)
        self.assertEqual(self.hook({"command": "python trainworld/tools/Tasks.py list"}), 0)   # the orchestrator's hook
        self.assertEqual(self.hook({"command": "python trainworld/tools/changelog.py list"}, "--worker"), 0)
        save = {"command": f"python trainworld/checks/save_net.py a.save {wl.scratch_dir('mine')}/n.net"}
        self.assertEqual(self.hook(save, "--worker", cwd=tree), 0)
        self.assertEqual(self.hook(save, "--worker", cwd="C:/m/.tw-trees/other"), 2)
        run = {"command": f"{wl.MAPS.as_posix()}/{wl.VENV_PY} -I {wl.scratch_dir('mine')}/repro.py"}
        self.assertEqual(self.hook(run, "--worker", cwd=tree), 0)
        self.assertEqual(self.hook(run, "--worker", cwd="C:/m/.tw-trees/other"), 2)
        sub = {"command": f"{wl.MAPS.as_posix()}/{wl.VENV_PY} {wl.scratch_dir('mine')}/a/repro.py"}
        self.assertEqual(self.hook(sub, "--worker", cwd=tree), 2)
        self.assertEqual(wl.tree_of("C:\\m\\.tw-trees\\mine\\trainworld"), "mine")
        self.assertIsNone(wl.tree_of("C:/m/.tw-trees"))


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
        # the board row has no runner, so its records carry no run, also when a worker runs this test
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TW_WORKER_RUN": ""}):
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
