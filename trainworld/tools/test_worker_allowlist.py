"""One worker allowlist for Gemini and Claude, the brief's commands inside it, the hard denials, and the agent_cargo.py
rerun cap with watch.py's spinning: line.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_worker_allowlist.py
"""
import argparse
import json
import os
import re
import shutil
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
import testroot  # noqa: E402
import worker_allowlist as wl  # noqa: E402
import twpaths  # noqa: E402



def venv(cmd):
    """A command as the brief tells a worker to type it, with the venv's python by its path for a leading python."""
    return wl.VENV_PY + cmd[len("python"):] if cmd.startswith("python ") else cmd


ALLOWED = [venv(c) for c in [
    "python trainworld/tools/agent_cargo.py test",
    "python trainworld/tools/agent_cargo.py test track::history --skip slow_one",
    "python trainworld/tools/agent_cargo.py check",
    "python trainworld/tools/agent_cargo.py tested",
    "python trainworld/tools/agent_cargo.py wasm",
    "python trainworld/tools/agent_cargo.py cargo build --lib",   # agent_cargo.py holds the cargo form in a worker run
    "python trainworld/tools/agent_cargo.py cargo test --no-run",
    "venv/Scripts/python.exe trainworld/tools/agent_cargo.py test",
    "python trainworld/tools/changelog.py list",
    "python -m unittest trainworld/tools/test_worker_allowlist.py",
    "python -m ruff check trainworld/tools",
    "python trainworld/tools/task_tree.py a.svg",   # not --out: agy's git --output backstop refuses it in any command
    "python trainworld/tools/test_tasks.py",
    "python trainworld/pipeline/test_seams.py",
    "venv\\Scripts\\python.exe -I trainworld\\pipeline\\world_plan.py airports",
    "python trainworld/pipeline/seams.py --dry",
    "python trainworld/board/linecounts.py --dry-run",
    "node trainworld/checks/line-limit.mjs",
    "node trainworld/checks/gates.mjs --change tooling",
]] + ["python trainworld/tools/changelog.py list", "python -I -m unittest trainworld/tools/test_tasks.py"]   # bare: BARE_PY
DENIED = [venv(c) for c in [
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
    "python trainworld/tools/Agent_cargo.py warm-seed",
    'python trainworld/tools/agent_cargo.py "warm-seed"',
    'python trainworld/tools/agent_cargo.py wa""rm-seed',
    "python -S trainworld/tools/task_tree.py",   # skips the write guard (T-5743)
    "python -IS trainworld/tools/task_tree.py",
    "python -I -S -m unittest trainworld/tools/test_tasks.py",
    "python trainworld/tools/packzip.py pack x trainworld/data/packs",
    "python trainworld/tools/country/restore.py --go",
    "python trainworld/tools/opensource/export.py",
    "node trainworld/checks/dev-nowatch.mjs 88''00",
]] + ["python3 trainworld/tools/changelog.py list", "py trainworld/tools/agent_cargo.py test",   # not the venv's python
       "python trainworld/tools/tasks.py done T-1", 'python -c "print(1)"']
# Claude only: Gemini's script paths take no "..", Claude's * does, so any ".." is refused there; Ops/ and the 0x port
# reach rules Gemini's allow list never matches (and the 0x port is a known gap for Gemini).
CLAUDE_DENIED = [
    "python trainworld/tools/../pipeline/world_run.py",
    "python trainworld/tools/Ops/snap8800.py",
    "python trainworld/tools/Aws/bench.py up",
    "node --test trainworld/checks/Smoke.mjs",
    "python trainworld/tools/agent_cargo.py  warm-seed",
    "node trainworld/checks/dev-nowatch.mjs 0x2260",
    "../../venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_seams.py",
    "npx vite-node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/mine/x.ts",
    "git status && python trainworld/tools/Tasks.py list",
]


def rules():
    g = gemini_agent.settings()["permissions"]
    c = claude_agent.worker_settings()["permissions"]
    return g, c


def parked_patches(test):
    """Patch files under artifacts/trainworld/ for the git apply rule (P11), removed after the test: good touches a sim
    file, the rest a bookkeeping doc, a linked folder, CLAUDE.md after -p1 drops x/, and .git; missing is not there."""
    d = twpaths.maps() / "artifacts" / "trainworld" / "parked"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (old, new) in {"good": ("a/trainworld/sim/src/x.rs", "b/trainworld/sim/src/x.rs"),
                             "docs": ("a/trainworld/TASKS.md", "b/trainworld/TASKS.md"),
                             "link": ("a/trainworld/sim/x.rs", "b/trainworld/data/packs/x.pack"),
                             "p1": ("x/CLAUDE.md", "y/CLAUDE.md"), "git": ("a/.git/config", "b/.git/config"),
                             "dot": ("a/./trainworld/TASKS.md", "b/./trainworld/TASKS.md")}.items():
        out[name] = Path(d, name + ".patch").as_posix()
        text = f"diff --git {old} {new}\n--- {old}\n+++ {new}\n@@ -1 +1 @@\n-a\n+b\n"
        for ext in ("patch", "diff"):
            Path(d, f"{name}.{ext}").write_text(text, encoding="utf-8")
    out["missing"] = Path(d, "missing.patch").as_posix()
    return out


class Rooted(unittest.TestCase):
    """The rules name the maps root: a test's own (testroot), so its parked patches never land in the real artifacts/."""
    def setUp(self):
        testroot.make(self)


class SharedRules(Rooted):
    def test_both_runners_render_the_shared_lists(self):
        g, c = rules()
        for r in wl.agy_allow(gemini_agent.agy_session.SEP, gemini_agent.agy_session.SAFE, gemini_agent.agy_session.ARG):
            self.assertIn(r, g["allow"])
        for r in wl.agy_deny():
            self.assertIn(r, g["deny"])
        for r in wl.claude_allow():
            self.assertIn(r, c["allow"])

    def test_same_verdicts_for_both(self):
        venv_changelog = wl._bash_path(f"{twpaths.maps().as_posix()}/{wl.VENV_PY}") + " trainworld/tools/changelog.py add x --task T-1 --by w"
        for cmd in ALLOWED + [venv_changelog]:
            self.assertEqual(wl.verdict(cmd), {"gemini": True, "claude": True}, cmd)
        for cmd in DENIED:
            self.assertEqual(wl.verdict(cmd), {"gemini": False, "claude": False}, cmd)
        for cmd in CLAUDE_DENIED:
            self.assertFalse(wl.verdict(cmd)["claude"], cmd)
        self.assertEqual(wl.verdict("git log --oneline master..HEAD"), {"gemini": True, "claude": True})

    def test_bare_python_is_allowed_because_it_is_the_venv_python_in_a_worker_run(self):
        """The rules take BARE_PY only because worker_env puts the venv's Scripts first on PATH: each name there finds
        the venv's python.exe (VENV_PY, the one the .pth guards), even with another python.exe and py.exe later on PATH;
        py and python3 don't, so they stay refused."""
        scripts, other = Path(wl.venv_scripts()), twpaths.maps() / "other-install"
        for d, names in ((scripts, ("python.exe",)), (other, ("python.exe", "python3.exe", "py.exe"))):
            d.mkdir(parents=True)
            for n in names:
                (d / n).write_bytes(b"")
        self.assertEqual(scripts, twpaths.maps() / wl.VENV_PY.rsplit("/", 1)[0])
        env = gemini_agent.worker_env(twpaths.maps() / "run", "mine", None, base={"Path": str(other)})
        self.assertEqual([k for k in env if k.upper() == "PATH"], ["PATH"])
        for name in wl.BARE_PY:   # Windows paths compare in any case (which may answer python.EXE)
            self.assertEqual(Path(shutil.which(name, path=env["PATH"])), scripts / "python.exe", name)
            self.assertIn(name, wl.py_spellings())
        for name in ("py", "python3"):
            self.assertEqual(Path(shutil.which(name, path=env["PATH"])).parent, other, name)
            self.assertNotIn(name, wl.py_spellings())
            self.assertFalse(wl.verdict(f"{name} trainworld/tools/changelog.py list", "mine")["claude"], name)
        self.assertEqual(wl.verdict("python trainworld/tools/changelog.py list", "mine"), {"gemini": True, "claude": True})

    def test_git_bash_profile_keeps_the_venv_first(self):
        """A Claude worker's Git Bash runs /etc/profile and ~/.bashrc (a login, interactive shell) on this machine's own
        PATH: bare python there is still the venv's."""
        git = shutil.which("git")   # Git/cmd/git.exe or Git/mingw64/bin/git.exe
        bash = git and next((p / "bin" / "bash.exe" for p in Path(git).resolve().parents if (p / "bin" / "bash.exe").is_file()), None)
        if not bash:
            self.skipTest("no Git Bash")
        scripts = Path(wl.venv_scripts())
        scripts.mkdir(parents=True)
        (scripts / "python.exe").write_bytes(b"")
        env = gemini_agent.worker_env(twpaths.maps() / "run", "mine", None, base=dict(os.environ, TERM_PROGRAM="vscode"))
        r = subprocess.run([str(bash), "-l", "-i", "-c", 'cygpath -w "$(command -v python)"'], env=env, cwd=str(twpaths.maps()),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, **gemini_agent.hidden())
        found = r.stdout.strip().splitlines()
        self.assertTrue(found, r.stderr)
        self.assertEqual(Path(found[-1]).parent, scripts, r.stdout + r.stderr)

    def test_claude_rules_are_whole_programs(self):
        """worker-settings.json allows programs with any arguments (no wildcard before :*, the shape Claude Code
        matches); the hook decides each python and node form."""
        c = claude_agent.worker_settings("mine")["permissions"]
        bash = [r for r in c["allow"] if r.startswith("Bash(")]
        self.assertEqual([r for r in bash if not r.endswith(":*)") or "*" in r[:-3]], [])
        self.assertLessEqual(len(bash), 40)
        self.assertLessEqual(len(c["deny"]), 150)
        self.assertFalse([r for r in bash if r.startswith(("Bash(python3", "Bash(py:", "Bash(py "))])
        for py in ("venv/Scripts/python.exe", "venv\\Scripts\\python.exe", "python", f"{twpaths.maps().as_posix()}/{wl.VENV_PY}"):
            self.assertIn(f"Bash({py}:*)", bash)
        for cmd in (r"venv\Scripts\python.exe trainworld\tools\task_tree.py", r"venv\Scripts\python.exe trainworld\tools\task_tree.py a.svg"):
            self.assertTrue(wl.claude_ok(cmd, c["allow"], c["deny"], "mine"), cmd)
        run = "python trainworld/tools/x.py"
        self.assertFalse(wl.claude_ok(run, ["Bash(python trainworld/tools/*.py:*)"], []))
        self.assertFalse(wl.claude_ok(run, ["Bash(python trainworld/tools/*.py *)"], []))
        self.assertTrue(wl.claude_ok(run + " a", ["Bash(python trainworld/tools/*.py *)"], []))
        self.assertTrue(wl.claude_ok(run, [f"Bash({run} *)"], []))
        for cmd in ("node --check trainworld/checks/play.mjs -e 1", "node -e 1", "jq . a.json"):
            self.assertFalse(wl.verdict(cmd)["claude"], cmd)

    def test_the_hook_refuses_what_the_deleted_patterns_refused(self):
        """T-5744 deleted these deny patterns from worker-settings.json; each, with its * as nothing, as a word or as a
        folder, is refused by the hook. Below them, forms the settings left unallowed before python, node and the inspect
        tools were allowed whole."""
        runners = ("*python", "py ", "* py ", "*node ", "*powershell", "*pwsh")
        old = [f"{r}*{pre}{n}*" for n in wl.REFUSED_SCRIPTS for r in runners for pre in ("/", "\\", " ")]
        old += [f"{r}*tools{sep}{d}{sep}*" for d in wl.REFUSED_DIRS for r in runners for sep in ("/", "\\")]
        old += [f"*agent_cargo.py {a}*" for a in wl.AGENT_CARGO_REFUSED]
        old += ["node --test*agent-tree.mjs*", "*vite-node *artifacts/trainworld/scratch/*", "node --test *artifacts/trainworld/scratch/*"]
        cmds = [p.replace("*", fill) for p in old for fill in ("", " a ", "venv/Scripts/")]
        py, mine = wl.VENV_PY, wl.scratch_dir("mine")
        cmds += [f"{py} -c 1", "python -c 1",f"{py} -u trainworld/tools/x.py", f"{py} trainworld/board/watch.py",
                 f"{py} trainworld/pipeline/seams.py", f"{py} trainworld/board/linecounts.py", f"{py} x.py", f"{py} -m pip install x",
                 f"{py} trainworld/sim/x.py", f"{py} {mine}/a/b.py", f"{py} trainworld/tools/x.py > out.txt",
                 f"{py} trainworld/tools/x.py >> out.txt", "python.exe trainworld/tools/x.py", "C:/Python312/python.exe trainworld/tools/x.py",
                 "node -e 1", "node -p 1", "node trainworld/tools/x.mjs", "node --import x trainworld/checks/x.mjs",
                 "node trainworld/checks/x.js", "node x.mjs", "node --test", "node.exe trainworld/checks/x.mjs",
                 "node --inspect trainworld/checks/x.mjs", "env node -e 1", "X=1 node -e 1", "cat x > y", "ls>y",
                 "sort -o y x", "sort -uo y x", "sort --output=y x", "sort --compress-program=sh x", "rg --pre sh x",
                 "npx vite-node trainworld/app/x.ts > o"]
        # the 12-07 catastrophe reviews: what the hook read wrong (Carbon 3, Opus 5-9)
        cmds += ["cat x\nnode -e 1", f"cat x\n{py} -c 1", "ls\nnode trainworld/checks/agent-tree.mjs finish mine",
                 "cat x\r\nsort -o y x", 'cat "a\\"b" > trainworld/data/packs/x', 'cat a \\"> trainworld/data/packs/x',
                 "cat $(rm -rf x)", 'cat "$(rm x)"', "cat `rm x`", "diff <(node -e 1) a", "cat x # ' \n> y",
                 "rm -r -f trainworld/data/packs", "rm -fr x", "mv a b", "cp a b", "mkdir x", "touch x", "sed -i s/a/b/ x",
                 "sed -n 1p x", "echo hi", "find . -delete", "xargs rm", "tee x", "nohup rm x", "timeout 5 mv a b",
                 "git diff --outp=C:/x", "git diff --out=x", "git grep -nOless x", "git log --ext-diff", "git show --text=x --textc",
                 "git diff --no-ind a b", f"{py} trainworld/tools/deplo?.py", f"{py} trainworld/tools/aw?/bench.py run",
                 f"{py} trainworld/tools/[d]eploy.py", f"{py} trainworld/tools/{{deploy,x}}.py", f"{py} trainworld/tools/country/x_census.py",
                 "node trainworld/checks/agent-tre?.mjs remove x", "node trainworld/checks/AGENT-~1.MJS remove x",
                 "node trainworld/checks/*.mjs", "ruff check --fix C:/x", "ruff check -o C:/x trainworld",
                 "ruff check --output-file=x", "ruff check --add-noqa x", f"{py} -m ruff check --fix x", "ruff check --cache-dir C:/x",
                 "npm run check --prefix artifacts/x", "npm install", "npm run wasm", "npx tsc --noEmit --generateTrace C:/x",
                 "npx vite-node trainworld/checks/agent-tree.mjs remove x", "npx vite-node trainworld/tools/perf_bench.mjs",
                 "npx vite-node -e 1", "npx vite-node C:/x.ts", "npx prettier --write x"]
        deny = claude_agent.worker_deny_rules()
        self.assertEqual([c for c in cmds if not wl.claude_refusal(c, deny, "mine")], [])
        for cmd in ("cat x", "sort -k2 x", "rg -n x trainworld", "grep -c x y 2>/dev/null", f"{py} trainworld/tools/x.py 2>&1",
                    "node trainworld/checks/play.mjs do 'a > b'", "diff a b", "wc -l x", "git grep -o x", "git diff --stat",
                    'node trainworld/checks/wait.mjs x "a|b # c" 5', "cat x &>/dev/null", "ruff check trainworld/tools",
                    f"{py} -m ruff check trainworld/tools", "npx vite-node trainworld/app/scripts/x.ts --zone a",
                    "npm run check --prefix trainworld/app", "npx --prefix trainworld/app tsc --noEmit --pretty false",
                    "git log --oneline -3\ngit status", "timeout 60 node trainworld/checks/line-limit.mjs",
                    "cat 'a # b'", "grep -n 'x$' y"):
            self.assertIsNone(wl.claude_refusal(cmd, deny, "mine"), cmd)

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
        mine, py = wl.scratch_dir("mine"), f"{twpaths.maps().as_posix()}/{wl.VENV_PY}"
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        for cmd in (f"{py} -I {mine}/repro.py", f"{py} {mine}/geos_version.py", f"{py} -I {mine}/peek.py a.json --zone uz",
                    f"{wl.VENV_PY} -I {mine}/repro.py", wl._bash_path(py) + f" {wl._bash_path(mine)}/repro.py",
                    f"{py} -I {mine}/repro.py".replace("/", "\\"), f"python -I {mine}/peek.py a.json"):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in (f"node {mine}/shot.mjs", f"node {wl._bash_path(mine)}/shot.mjs a.json", f"node {mine}/shot.mjs".replace("/", "\\")):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in (f"node --test {mine}/a.mjs", f"node {wl.scratch_dir('other')}/a.mjs", f"node {mine}/sub/a.mjs",
                    f"node {mine}/a.js", f"node --import x {mine}/a.mjs", "node artifacts/trainworld/scratch/mine/a.mjs",
                    f"npx vite-node {mine}/a.mjs",
                    f"python3 -I {mine}/peek.py a.json", f"py {mine}/peek.py",                 # not the venv's python
                    f"{py} {wl.scratch_dir('other')}/repro.py",                                # another agent's folder
                    f"{py} {mine}/sub/repro.py", f"{py} {mine}/repro.txt", f"{py} {mine}/../other/repro.py",
                    f"{py} {mine}/ x.py", f"{py} {mine}/a.mjs x.py",
                    f"{py} artifacts/trainworld/scratch/mine/repro.py",                       # through the tree's link
                    f"{py} C:/Users/anita/x/repro.py", f"{py} trainworld/data/repro.py",       # outside scratch
                    f'{py} -c "print(1)"', f"{py} -m repro", f"{py} -I -c 1 {mine}/repro.py",
                    f"{py} {mine}/tasks.py"):                                                    # refused names still refused
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)
        self.assertEqual(wl.verdict(f"{py} -I {mine}/repro.py"), none)   # no tree, no scratch folder
        self.assertEqual(wl.verdict(f"node {mine}/shot.mjs"), none)
        self.assertEqual(wl.verdict(f"node trainworld/checks/play.mjs do 'shot(\"{mine}/a.png\")'", "mine"),
                         {"gemini": True, "claude": True})
        self.assertIn(f"write_file({mine})", gemini_agent.settings("mine")["permissions"]["allow"])
        self.assertIn(f"Write(/{wl._bash_path(mine)}/**)", claude_agent.worker_settings("mine")["permissions"]["allow"])

    def test_sweep_12_07_rules(self):
        """The 12-07 permission sweep (artifacts/trainworld/review/worker-permission-sweep.md): each rule allowed, and its
        near misses refused."""
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        claude_only = {"gemini": False, "claude": True}
        trees, maps = wl.trees_posix(), twpaths.maps().as_posix()
        parked = parked_patches(self)
        patch, diff = parked["good"], parked["good"][:-len("patch")] + "diff"
        cases = [
            (both, [
                # P4 node --check one file
                "node --check trainworld/board/board.js", "node --check trainworld/checks/lib/reads.mjs",
                # P5 a task check the worker wrote; P9 wait.mjs with a quoted pattern holding |
                "node trainworld/checks/t5568-revert.mjs C:/Users/anita/projects/maps/.tw-trees/wording-sweep",
                "node trainworld/checks/t5497-probe.mjs london",
                'node trainworld/checks/wait.mjs C:/Users/anita/.gemini/x/tasks/task-140.log "test result:|FAILED" 150',
                # P6 tools/ and board/ tests
                "node --test trainworld/tools/dense_countryside.test.mjs", "node --test trainworld/board/linecounts.test.mjs",
                venv("python trainworld/board/test_watch.py"), "venv\\Scripts\\python.exe -I trainworld\\board\\test_watch.py",
                # P7 read-only git
                "git check-ignore -v trainworld/sim/target/x.log", "git rev-list --left-right --count master...HEAD",
                "git merge-base HEAD master", "git rev-parse --abbrev-ref HEAD",
                # P2 a refused name read, not run
                "git diff -- trainworld/tools/run_history.py trainworld/tools/claude_agent.py",
                'git grep -n "landing" trainworld/tools/tasks.py',
                # P3 ".." that is not a path step
                "node trainworld/checks/play.mjs do '[...out].sort()'",
                venv("python trainworld/tools/agent_cargo.py test range_0..n"),
            ]),
            (claude_only, [
                "node --check trainworld/app/src/ui/x.ts",
                "node trainworld/checks/old/t2162-diagram-names.mjs nyc", "node trainworld/checks/my-new-check.mjs --x 1",
                "node --test trainworld/checks/l10n-write.test.mjs --test-name-pattern=TEMP",
                "node --test trainworld/checks/t5453-split-balance.mjs trainworld/checks/t3373-plan.mjs",
                # P8 git -C reads on agent trees
                f"git -C {trees}/widen-end-shapes diff --stat master", f"{'git -C ' + wl._bash_path(trees)}/iraq-parked log --oneline -6",
                f"git -C {trees}/x/trainworld show HEAD:trainworld/a.py",
                # P11 git apply of a parked patch in the worker's own tree
                f"git apply --check -3 {patch}", f"git apply -3 {patch}", f"git apply --stat {wl._bash_path(patch)}",
                f"git apply {diff}",
            ]),
            (none, [
                # refused names, in any spelling, when run
                "python -I trainworld/tools/handoff.py", "venv\\Scripts\\python.exe trainworld\\tools\\tasks.py left T-1",
                f"'{maps}/{wl.VENV_PY}' trainworld/tools/tasks.py list", f"'{maps}/{wl.VENV_PY}' -I trainworld/tools/deploy.py",
                "node trainworld/checks/t1-a.mjs trainworld/tools/tasks.py",
                "python -m unittest trainworld/tools/ops/test_pack_integrity.py",
                "powershell -File trainworld/tools/ops/bench_hold.ps1", "node trainworld/tools/perf_bench.mjs run --save nyc",
                # P4 near misses
                "node --check trainworld/x.mjs -e 1", "node --check C:/x.mjs", "node -c trainworld/x.mjs", "node -e 1",
                "node --check trainworld/a.mjs trainworld/b.mjs", "node --check trainworld/x.py",
                # P5 near misses
                "node trainworld/checks/agent-tree.mjs finish mine", "node trainworld/checks/old/agent-tree.mjs remove mine",
                "node trainworld/checks/agent-tree.mjs rebase other", "node trainworld/checks/smoke.mjs",
                "node trainworld/checks/dev-nowatch.mjs 8800", "node trainworld/checks/ C:/x/evil.mjs",
                # P6 near misses
                "node --test trainworld/tools/a.test.mjs C:/x/evil.test.mjs", "node --test --import=C:/x.mjs trainworld/tools/a.test.mjs",
                "node --test trainworld/checks/a.test.mjs --test-reporter=C:/x.mjs", "python trainworld/board/watch.py",
                "node --test trainworld/tools/perf_bench.mjs trainworld/tools/a.test.mjs",
                "node --test trainworld/checks/a.test.mjs trainworld/tools/edit_bench.mjs",
                # P7, P8, P11 near misses
                "git worktree list", f"git -C {maps} status", f"git -C {maps} commit -m x", "git -C C:/Windows status",
                f"git -C {trees}/x checkout master", f"git -C {trees}/x stash", f"git -C {trees}/x diff --output=/c/x",
                f"git -C {trees}/x commit -m status", f"git -C {trees}/x -c core.pager=evil log", f"git -C {trees}/x/../.. status",
                f"git -C {trees}/x apply {patch}", f"git -C {trees}/x/artifacts/trainworld log",
                f"git -C {trees}/x/trainworld/data log",
                "git apply x.patch", f"git apply {maps}/artifacts/trainworld/scratch/mine/x.patch",
                f"git apply {maps}/artifacts/trainworld//scratch/mine/x.patch", f"git apply {maps}/artifacts/trainworld/a/../../x.patch",
                f"git apply {maps}/trainworld/x.patch", f"git apply --unsafe-paths {patch}", f"git apply --directory=x {patch}",
                f"git apply {maps}/artifacts/trainworld/./scratch/mine/x.patch", f"git apply {maps}/artifacts/trainworld/scratch./mine/x.patch",
                f"git apply {maps}/artifacts/trainworld/scratchy/x.patch",
                f"git apply {parked['missing']}", f"git apply -3 {parked['docs']}", f"git apply {parked['link']}",
                f"git apply {parked['p1']}", f"git apply {parked['git']}", f"git apply {parked['dot']}",
                f"git apply {patch} && git status", f"cd {trees}/other && git apply {patch}", f"git am {patch}",
            ]),
        ]
        got = [(cmd, want, wl.verdict(cmd, "mine")) for want, cmds in cases for cmd in cmds]
        wrong = [(cmd, v) for cmd, want, v in got if v != want]
        self.assertEqual(wrong, [])
        self.assertEqual(wl.verdict(f"git apply -3 {patch}"), none)   # no tree: the cwd is not an agent tree
        g = gemini_agent.settings("mine")["permissions"]
        for cmd in ('node trainworld/checks/wait.mjs x "a" ; rm -rf y', 'node trainworld/checks/wait.mjs x "$(rm -rf y)"',
                    'node trainworld/checks/wait.mjs x "a" | sh', "node trainworld/checks/t1-x.mjs; rm -rf x"):
            self.assertFalse(wl.agy_ok(cmd, g["allow"], g["deny"]), cmd)
        deny = claude_agent.worker_deny_rules()
        for cmd in ("cat trainworld/tools/tasks.py", "head -n 175 trainworld/tools/claude_agent.py",
                    "grep -n def trainworld/tools/ops/tree_guard.py", "cat trainworld/tools/ops/snap_db.py"):
            self.assertIsNone(wl.claude_refusal(cmd, deny, "mine"), cmd)   # Claude Code's own read check lets these run
            self.assertFalse(any(wl._claude_rule_regex(r[5:-1]).fullmatch(cmd) for r in deny if r.startswith("Bash(")), cmd)
        for cmd in ("python trainworld/tools/a.py ../x", "python trainworld/tools/a.py .../x", "python trainworld/tools/a.py ..",
                    "node trainworld/checks/play.mjs -r../x"):   # P3: a real path step stays refused (Claude; agy paths differ)
            self.assertFalse(wl.verdict(cmd, "mine")["claude"], cmd)
        for cmd in (f"timeout 5 git apply --unsafe-paths {patch}", "time node trainworld/checks/agent-tree.mjs finish mine",
                    f"nohup git -C {maps} commit -m x", f"X=1 git apply {parked['docs']}", "nice -n 5 node --check trainworld/a.mjs -e 1",
                    "timeout 60s node --test trainworld/tools/perf_bench.mjs"):   # wrapper words Claude Code may drop
            self.assertIsNotNone(wl.claude_refusal(cmd, deny, "mine"), cmd)
        self.assertIsNone(wl.claude_refusal(f"timeout 60 git apply -3 {patch}", deny, "mine"))
        for cmd in ("ls ../", "cat ../../artifacts/x", "cd .."):
            self.assertIsNotNone(wl.claude_refusal(cmd, deny, "mine"), cmd)

    def test_figure_diff_writes_only_in_sim_target_or_the_scratch_folder(self):
        mine, sn, fig = wl.scratch_dir("mine"), venv("python trainworld/checks/save_net.py"), venv("python trainworld/tools/agent_cargo.py figures")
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

    def hook(self, tool_input, *args, cwd=None, tool=None):
        data = {"tool_input": tool_input, "cwd": cwd, **({"tool_name": tool} if tool else {})}
        r = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), *args], input=json.dumps(data),
                           capture_output=True, text=True, **gemini_agent.hidden())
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
        run = {"command": f"{twpaths.maps().as_posix()}/{wl.VENV_PY} -I {wl.scratch_dir('mine')}/repro.py"}
        self.assertEqual(self.hook(run, "--worker", cwd=tree), 0)
        self.assertEqual(self.hook(run, "--worker", cwd="C:/m/.tw-trees/other"), 2)
        sub = {"command": f"{twpaths.maps().as_posix()}/{wl.VENV_PY} {wl.scratch_dir('mine')}/a/repro.py"}
        self.assertEqual(self.hook(sub, "--worker", cwd=tree), 2)
        for tool, want in (("Read", 0), ("Grep", 0), ("Edit", 2), ("Write", 2), ("NotebookEdit", 2), (None, 2)):   # P12
            for p in (f"{tree}/trainworld/TASKS.md", f"{tree}/trainworld/data/x.json", f"{tree}/artifacts/trainworld/a.md"):
                self.assertEqual(self.hook({"file_path": p}, "--worker", cwd=tree, tool=tool), want, (tool, p))
        self.assertEqual(self.hook({"command": "cat trainworld/tools/tasks.py"}, "--worker", cwd=tree), 0)
        patch = parked_patches(self)
        self.assertEqual(self.hook({"command": f"git apply -3 {patch['good']}"}, "--worker", cwd=tree), 0)
        self.assertEqual(self.hook({"command": f"git apply -3 {patch['docs']}"}, "--worker", cwd=tree), 2)
        patch = patch["good"]
        self.assertEqual(self.hook({"command": f"git apply -3 {patch}"}, "--worker", cwd="C:/m/artifacts/trainworld/scratch/mine"), 2)
        self.assertEqual(self.hook({"command": "git -C C:/m/.tw-trees/x commit -m status"}, "--worker", cwd=tree), 2)
        for bad in ("not json", "[1]", json.dumps({"tool_input": {"command": 5}})):   # fails closed for a worker only
            for args, want in ((["--worker"], 2), ([], 0)):
                r = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), *args], input=bad,
                                   capture_output=True, text=True, **gemini_agent.hidden())
                self.assertEqual(r.returncode, want, (bad, args, r.stderr))
        self.assertEqual(wl.tree_of("C:\\m\\.tw-trees\\mine\\trainworld"), "mine")
        self.assertIsNone(wl.tree_of("C:/m/.tw-trees"))


class BriefCommands(Rooted):
    def build(self, ids="none"):
        root = twpaths.main()
        Path(root, "TASKS.md").write_text("- T-1 [ ] Do a thing\n", encoding="utf-8")
        a = argparse.Namespace(task="T-1", kind="tooling", model="opus", tree="t1", port=6123, ids=ids,
                               decisions=None, invariant=False, todo=None, change=None)
        return brief.build(a, str(root))

    def test_every_command_the_brief_gives_is_allowed(self):
        for ids in ("none", "T-2"):
            text = self.build(ids)
            cmds = re.findall(r"(?:\bpython|\bnode|venv/Scripts/python\.exe) trainworld/[\w/.-]+\.(?:py|mjs)(?: \d+)?", text)
            self.assertTrue(cmds)
            for cmd in cmds:
                self.assertEqual(wl.verdict(cmd), {"gemini": True, "claude": True}, cmd)
            self.assertNotIn("tasks.py", text.replace("Don't run tasks.py", ""))
            self.assertIn("If a command you need is refused, please don't work around it", text)

    def test_the_gates_run_with_every_option(self):
        cmd = "node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-1.md"
        self.assertEqual(wl.verdict(cmd, "t1"), {"gemini": True, "claude": True})

    def test_gemini_prompt_python_lines_are_allowed(self):
        lines = wl.prompt_lines()
        self.assertTrue(lines[0].startswith(f"{wl.VENV_PY} trainworld/tools/agent_cargo.py test | wasm | check | tested"))
        for sub in wl.SCRIPT_SUBCOMMANDS["agent_cargo.py"]:
            self.assertTrue(wl.verdict(f"{wl.VENV_PY} trainworld/tools/agent_cargo.py {sub}")["gemini"])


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

    def test_refused_at_six(self):
        self.failing(times=2)
        n, refusal = agent_cargo.rerun_gate("foo", path=self.log)
        self.assertEqual((n, refusal), (3, None))
        self.failing(times=3)
        n, refusal = agent_cargo.rerun_gate("foo", path=self.log)
        self.assertEqual(n, 6)
        self.assertIn("Not run", refusal)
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


class Grants1207(Rooted):
    """Anita's 12-07 grants, each with what it allows and what it still refuses."""
    def test_git_add_only_the_own_conflicted_files_by_name(self):
        """The one form: git add -- <file>..., each as git names a conflicted file of the worker's own tree during its
        stopped rebase, resolving to that file inside the tree. A test per bypass of the 12-07 Neon review."""
        tree = twpaths.maps() / ".tw-trees" / "mine"
        (tree / ".git").mkdir(parents=True)
        for rel in ("trainworld/sim/src/lib.rs", "trainworld/tools/x.py", "trainworld/TASKS.md"):
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            (tree / rel).write_text("x", encoding="utf-8")
        listed = ["trainworld/sim/src/lib.rs", "trainworld/tools/x.py", "trainworld/TASKS.md", "trainworld/gone.rs"]
        add = "git add -- trainworld/sim/src/lib.rs trainworld/tools/x.py"
        with mock.patch.object(wl, "conflicted", return_value=listed):
            self.assertFalse(wl.verdict(add, "mine")["claude"])   # no rebase stopped
            (tree / ".git" / "rebase-merge").mkdir()
            self.assertTrue(wl.verdict(add, "mine")["claude"])
            abs_tasks = (tree / "trainworld" / "TASKS.md").as_posix()
            for cmd in ("git add trainworld/sim/src/lib.rs",                      # without --
                        "git add -- trainworld", "git add -- trainworld/sim",     # a folder, no trailing slash
                        f"git add -- {abs_tasks}", f"git add -- {wl._bash_path(abs_tasks)}",   # absolute paths
                        "git add -- :.", "git add -- :(top).", "git add -- :/", "git add -- :(icase)trainworld/tasks.md",
                        "git add -- :(literal)trainworld/TASKS.md",                # pathspec magic
                        "git add -- TRAINW~1/sim/src/lib.rs", "git add -- trainworld/TASKS~1.MD",   # 8.3 short names
                        "git add -- trainworld/TASKS.md",                         # conflicted but a protected doc
                        "git add -- trainworld/gone.rs",                          # conflicted, no file
                        "git add -- trainworld/sim/src/other.rs", "git add -- .", "git add -A", "git add --",
                        "git add -- trainworld/*.rs", "git -C C:/x add y"):
                self.assertFalse(wl.verdict(cmd, "mine")["claude"], cmd)
            self.assertFalse(wl.verdict(add, "other")["claude"])   # another tree's stopped rebase is not this one's
            self.assertFalse(wl.verdict(add, "mine")["gemini"])

    def test_ruff_check_reads_tree_paths_with_no_option(self):
        py = wl.VENV_PY
        for cmd in (f"{py} -m ruff check trainworld/tools/ops/tree_guard.py", f"{py} -I -m ruff check trainworld/tools/tasks.py",
                    "ruff check trainworld/tools/ops", "ruff check", f"{py} -m ruff check trainworld/tools trainworld/board"):
            self.assertTrue(wl.verdict(cmd, "mine")["claude"], cmd)
        self.assertTrue(wl.verdict(f"{py} -m ruff check trainworld/tools/agent_cargo.py", "mine")["gemini"])
        for cmd in (f"{py} -m ruff check --fix trainworld/tools/ops/x.py", f"{py} trainworld/tools/ops/tree_guard.py",
                    f"{py} -m unittest trainworld/tools/ops/test_x.py", f"{py} -m ruff check x && {py} trainworld/tools/ops/x.py",
                    "ruff check -qo C:/Users/anita/projects/maps/cores.json trainworld/tools",   # clustered -o
                    f"{py} -m ruff check -eo trainworld/x trainworld/tools", "ruff check -qw trainworld/tools",
                    "ruff check --config x.toml trainworld/tools", "ruff check --cache-dir=c:/x trainworld",
                    "ruff check C:/Users/anita/projects/maps/trainworld/tools",          # outside the tree
                    "ruff check trainworld/.ruff_cache", "ruff check trainw~1/tools", "ruff format trainworld/tools",
                    "ruff check --output-file=x trainworld", f"{py} -m ruff check --add-noqa trainworld"):
            self.assertFalse(wl.verdict(cmd, "mine")["claude"], cmd)
        for cmd in (f"{py} -m ruff check -o C:/x trainworld/tools", f"{py} -m ruff check --fix trainworld/tools",
                    f"{py} -m ruff check --config x.toml trainworld", f"{py} -m ruff check C:/x"):
            self.assertFalse(wl.verdict(cmd, "mine")["gemini"], cmd)

    def test_cores_claim_and_release_under_the_own_name(self):
        py = wl.VENV_PY
        for cmd in (f"{py} cores.py claim 4 mine", f"{py} cores.py claim 4 mine --min 2 --timeout 600",
                    f"{py} cores.py release mine", "python cores.py claim 2 mine"):
            self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": True, "claude": True}, cmd)
        for cmd in (f"{py} cores.py claim 4 other", f"{py} cores.py claim 4 mine2", f"{py} cores.py release other",
                    f"{py} cores.py cap 16", f"{py} cores.py claim --pid 1 4 other", f"{py} cores.py total",
                    f"{py} cores.py claim 4 MINE", f"{py} cores.py release Mine",     # cores.py tells names apart by case
                    f"{py} cores.py claim 16 mine", f"{py} cores.py claim 9 mine",    # more than 8
                    f"{py} cores.py claim 2 mine --pid 123", f"{py} cores.py claim 2 mine note"):   # no pid, no note
            self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": False, "claude": False}, cmd)
        self.assertFalse(any(wl.verdict(f"{py} cores.py claim 4 mine").values()))   # no tree, no name of its own
        self.assertIsNone(wl.claude_refusal("cat cores.py", [], "mine"))


class NoSite(Rooted):
    def test_python_dash_s_is_refused_by_both_runners_own_rule(self):
        deny = wl.agy_deny()
        for cmd in ("venv/Scripts/python.exe -S x.py", "C:/m/venv/Scripts/python.exe -I -S -m unittest x",
                    "python -IS x.py", "python3 -W ignore -S x.py", "pythonw.exe -s x.py"):
            self.assertTrue(wl.claude_refusal(cmd, []), cmd)   # -S, or not a python the settings name
            self.assertFalse(wl.agy_ok(cmd, [r"command(regex:.*)"], deny), cmd)
        self.assertIn("python -S", wl.claude_refusal("venv/Scripts/python.exe -IS x.py", []))
        for cmd in ("venv/Scripts/python.exe trainworld/tools/x.py -s", "venv/Scripts/python.exe -I -m unittest -s x",
                    "venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --skip x", "grep -s x y"):
            self.assertIsNone(wl.claude_refusal(cmd, []), cmd)
            self.assertTrue(wl.agy_ok(cmd, [r"command(regex:.*)"], deny), cmd)


class RerunNote(unittest.TestCase):
    """The run after one with failing tests waits for a new "Before rerun" section (T-5738)."""

    def failed(self, n=2, before=0):
        return {"t": 1, "at": "x", "key": "(full)", "exit": 101, "failed_n": n, "failed": [f"m::t{i}" for i in range(n)],
                "notes_reruns": before}

    def test_asks_once_per_failed_run(self):
        self.assertIsNone(agent_cargo.note_refusal([self.failed()], None))            # outside a worker run with a task
        self.assertIsNone(agent_cargo.note_refusal([dict(self.failed(), exit=0)], ""))
        self.assertIsNone(agent_cargo.note_refusal([dict(self.failed(), failed_n=0)], ""))   # a compile error
        ask = agent_cargo.note_refusal([self.failed()], "# T-1\n")
        self.assertIn("## Before rerun 1", ask)
        self.assertNotIn("cause | count", ask)
        note = "# T-1\n## Before rerun 1\n- the end id is off by one\n- changed ends.rs\n## Other\n"
        self.assertIsNone(agent_cargo.note_refusal([self.failed()], note))
        self.assertIn("## Before rerun 2", agent_cargo.note_refusal([self.failed(before=1)], note))
        refused = {"refused": True}
        self.assertIsNone(agent_cargo.note_refusal([self.failed(), refused], note))

    def test_many_failures_need_the_table(self):
        big = self.failed(12)
        self.assertIn("cause | count | what to do", agent_cargo.note_refusal([big], "## Before rerun 1\nno table\n"))
        table = "## Before rerun 1\n| cause | count | what to do |\n|---|---|---|\n| ends | 12 | fix |\n"
        self.assertIsNone(agent_cargo.note_refusal([big], table))

    def test_sections(self):
        text = "# T\n## Before rerun 1\na\n### detail\nb\n## Next\nc\n## before rerun 2\nd\n"
        self.assertEqual(agent_cargo.rerun_sections(text), ["## Before rerun 1\na\n### detail\nb", "## before rerun 2\nd"])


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
