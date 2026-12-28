"""One worker allowlist for Gemini and Claude, the brief's commands inside it, the hard denials, and the agent_cargo.py
rerun cap.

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
    "python trainworld/tools/agent_cargo.py test --full",
    "python trainworld/tools/agent_cargo.py wasm",
    "python trainworld/tools/agent_cargo.py cargo build --lib",   # agent_cargo.py holds the cargo form in a worker run
    "python trainworld/tools/agent_cargo.py cargo test --no-run",
    "venv/Scripts/python.exe trainworld/tools/agent_cargo.py test",
    "python trainworld/tools/changelog.py list",
    "python trainworld/tools/worker_copy.py trainworld/data/example trainworld/example",
    "python -m unittest trainworld/tools/test_worker_allowlist.py",
    "python -m ruff check trainworld/tools",
    "python trainworld/tools/task_tree.py a.svg",   # not --out: agy's git --output backstop refuses it in any command
    "python trainworld/tools/test_tasks.py",
    "python trainworld/pipeline/test_solve_stage.py",
    "venv\\Scripts\\python.exe -I trainworld\\pipeline\\world_plan.py airports",
    "python trainworld/pipeline/hotel_rooms.py --dry",
    "python trainworld/pipeline/zone_successors.py --dry",
    "python trainworld/pipeline/longtrip_fit.py --check",
    "python trainworld/board/linecounts.py --dry-run",
    "python -u trainworld/checks/old/x.py",   # any script under board/ and checks/, any option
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
    "node trainworld/checks/smoke.mjs",
    "node trainworld/checks/dev-nowatch.mjs 8800",
    "python trainworld/tools/tasks.py done T-1",
    "python trainworld/tools/close_check.py T-7083 --tree .tw-trees/t7083",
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
    "python trainworld/pipeline/hotel_rooms.py",
    "python trainworld/pipeline/zone_successors.py",
    "python trainworld/pipeline/longtrip_fit.py --fit",
    "python trainworld/notes/T-3455/kit/plan_edit.py x.json --go",
    "python trainworld/tools/../pipeline/world_run.py",
    "python trainworld/tools/country/cambodia_census.py",   # curl -o into data/raw
    "python -m pip list", "python -m trainworld.pipeline.world_run", "python -m trainworld.tools.deploy",
    "python -m ruff format trainworld/tools", "python -m ruff check -o trainworld/data/x trainworld/tools",
    "node trainworld/tools/edit_bench.mjs --baseline",
    "node trainworld/tools/fps_bench.mjs", "node trainworld/tools/convert_legacy_saves.mjs",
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
# Claude only: forms Gemini's allow list never matches.
CLAUDE_DENIED = [
    "python trainworld/tools/Ops/snap8800.py",
    "python trainworld/tools/Aws/bench.py up",
    "node --test trainworld/checks/Smoke.mjs",
    "python trainworld/tools/agent_cargo.py  warm-seed",
    "../../venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_solve_stage.py",
    "git status && python trainworld/tools/Tasks.py list",
    "npm install", "npm run wasm", "npx prettier --write x", "git log --ext-diff", "git diff --output=x",   # the settings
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
    def test_copy_refusals_end_with_the_worker_command(self):
        _, c = rules()
        helper = "venv/Scripts/python.exe trainworld/tools/worker_copy.py SOURCE NEW_DEST"
        self.assertIn(helper, gemini_agent.WORKER_RULES)
        for cmd in ("cp a b", "copy a b", "Copy-Item a b"):
            self.assertEqual(wl.verdict(cmd), {"gemini": False, "claude": False}, cmd)
            self.assertTrue(wl.claude_refusal(cmd, c["deny"]).endswith(helper), cmd)
            self.assertTrue(wl.claude_rules_refusal(cmd, **c).endswith(helper), cmd)
        for cmd in ("mv a b", "cp a b && rm -rf x", "cp a b | cat", "git status && cp a b", "timeout 5 cp a b",
                    'python -c "import shutil; shutil.rmtree(x)"', 'python -c "import shutil; shutil.copy(a, b)"',
                    'venv/Scripts/python.exe -I -c "from shutil import copytree"'):
            self.assertEqual(wl.verdict(cmd), {"gemini": False, "claude": False}, cmd)
            self.assertNotIn(helper, wl.claude_refusal(cmd, c["deny"]))
            self.assertNotIn(helper, wl.claude_rules_refusal(cmd, **c) or "")

    def test_diagnosis_blocks_other_test_runners(self):
        g = gemini_agent.settings("mine", diagnosis=True)["permissions"]
        c = claude_agent.worker_settings("mine")["permissions"]
        with mock.patch.dict(os.environ, {twpaths.WORKER_DIAGNOSIS: "1"}):
            for cmd in ("npm run test:ts --prefix trainworld/app src/foo.test.ts",
                        "node --test trainworld/tools/foo.test.mjs", "node trainworld/tools/foo.test.mjs",
                        "node trainworld/checks/gates.mjs --change tooling", venv("python -m pytest"),
                        venv("python -I -m unittest trainworld/tools/test_tasks.py"),
                        venv("python trainworld/pipeline/test_solve_stage.py")):
                self.assertFalse(wl.agy_ok(cmd, **g), cmd)
                self.assertFalse(wl.claude_ok(cmd, **c, tree="mine"), cmd)
                self.assertIsNotNone(wl.claude_rules_refusal(cmd, **c, diagnosis=True), cmd)
            cmd = venv("python trainworld/tools/agent_cargo.py test foo::bar")
            self.assertTrue(wl.agy_ok(cmd, **g))
            self.assertTrue(wl.claude_ok(cmd, **c, tree="mine"))

    def test_gemini_translation_scratch(self):
        mine = wl.scratch_dir("mine")
        other = wl.scratch_dir("other")
        batch = "node trainworld/checks/l10n.mjs batch ja --all-keys --out "
        g = gemini_agent.settings("mine")["permissions"]
        for path in (other + "/ja.json", mine + "/../other/ja.json", mine + "2/ja.json", mine + "/a/b.json",
                     mine + "/ja.py", mine + "/ja.json --out x", "trainworld/data/a.json", "x.json"):
            self.assertFalse(wl.agy_ok(batch + path, **g), path)
        out = mine + "/ja.json"
        for cmd in ("git diff --out ", "git log --output ", "python trainworld/tools/task_tree.py --out ",
                    batch.replace("--all-keys", "--keys --out"), batch.replace("--all-keys", "--folder --out"),
                    batch.replace("batch", "back"), batch.replace("batch", "compare")):
            self.assertFalse(wl.agy_ok(cmd + out, **g), cmd)
        self.assertFalse(wl.verdict(batch + out)["gemini"])
        self.assertTrue(wl.agy_ok(batch + out, **g))
        # testroot puts even the workspace under the system temp deny.
        with mock.patch.object(gemini_agent, "temp_dirs", return_value=set()):
            files = gemini_agent.settings("mine")["permissions"]
        self.assertTrue(wl.agy_write_ok(mine + "/ja-tr.json", "mine", **files))
        for path in (other, mine + "2", mine + "/../other", *gemini_agent.PROTECTED):
            self.assertFalse(wl.agy_write_ok(path + "/x.json", "mine", **files), path)

    def test_both_runners_render_the_shared_lists(self):
        g, c = rules()
        for r in wl.agy_allow(gemini_agent.agy_session.SEP, gemini_agent.agy_session.ARG):
            self.assertIn(r, g["allow"])
        for r in wl.agy_deny_rules(agent_tree=False, ops_deny=False) + wl.agy_deny():
            self.assertIn(r, g["deny"])
        for r in wl.claude_allow():
            self.assertIn(r, c["allow"])
        for r in wl.claude_deny_rules():
            self.assertIn(r, c["deny"])
        self.assertIn("apply", wl.GIT_DENY_CLAUDE_EXEMPT)
        self.assertNotIn("Bash(git apply:*)", c["deny"])
        self.assertTrue(any("|apply|" in r for r in g["deny"]))
        for shared in (gemini_agent.WORKER_RULES, gemini_agent.WORKER_STYLE,
                       gemini_agent.WORKER_CORES, gemini_agent.WORKER_REPORT):
            self.assertIn(shared, gemini_agent.PROMPT)
            self.assertIn(shared, claude_agent.PROMPT)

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
        env = gemini_agent.worker_env(twpaths.maps() / "run", "mine", base={"Path": str(other)})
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
        env = gemini_agent.worker_env(twpaths.maps() / "run", "mine", base=dict(os.environ, TERM_PROGRAM="vscode"))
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
        self.assertLessEqual(len(bash), 41)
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
        for cmd in ("node -e 1", "node --inspect -p 1", "jq . a.json"):
            self.assertFalse(wl.verdict(cmd)["claude"], cmd)

    def test_the_hook_refuses_shared_writes_and_orchestrator_jobs(self):
        """Refused: a refused script or folder run by an interpreter (as a word or a folder, with anything around it),
        programs not on the list, writes the shell makes into files, code inline, python -S; allowed around them, the
        ordinary forms."""
        runners = ("*python", "py ", "* py ", "*node ", "*powershell", "*pwsh")
        old = [f"{r}*{pre}{n}*" for n in wl.REFUSED_SCRIPTS for r in runners for pre in ("/", "\\", " ")]
        old += [f"{r}*tools{sep}{d}{sep}*" for d in wl.REFUSED_DIRS for r in runners for sep in ("/", "\\")]
        old += [f"*agent_cargo.py {a}*" for a in wl.AGENT_CARGO_REFUSED]
        cmds = [p.replace("*", fill) for p in old for fill in ("", " a ", "venv/Scripts/")]
        py = wl.VENV_PY
        cmds += [f"{py} -c 1", "python -c 1", f"{py} trainworld/pipeline/zone_successors.py", f"{py} x.py", f"{py} trainworld/sim/x.py",
                 f"{py} trainworld/tools/x.py > out.txt", f"{py} trainworld/tools/x.py >> out.txt", "python.exe trainworld/tools/x.py",
                 "C:/Python312/python.exe trainworld/tools/x.py", "node -e 1", "node -p 1", "node --eval=1", "node.exe trainworld/checks/x.mjs",
                 "env node -e 1", "X=1 node -e 1", "cat x > y", "ls>y", "sort -o y x", "sort -uo y x", "sort --output=y x",
                 "sort --compress-program=sh x", "rg --pre sh x", "npx vite-node trainworld/app/x.ts > o",
                 "cat x\nnode -e 1", f"cat x\n{py} -c 1", "cat x\r\nsort -o y x", 'cat "a\\"b" > trainworld/data/packs/x',
                 'cat a \\"> trainworld/data/packs/x', "cat $(rm -rf x)", 'cat "$(rm x)"', "cat `rm x`", "diff <(node -e 1) a",
                 "cat x # ' \n> y", "rm -r -f trainworld/data/packs", "rm -fr x", "mv a b", "cp a b", "mkdir x", "touch x",
                 "sed -i s/a/b/ x", "sed -n 1p x", "echo hi", "find . -delete", "xargs rm", "tee x", "nohup rm x", "timeout 5 mv a b",
                 f"{py} trainworld/tools/deplo?.py", f"{py} trainworld/tools/aw?/bench.py run", f"{py} trainworld/tools/[d]eploy.py",
                 f"{py} trainworld/tools/{{deploy,x}}.py", "node trainworld/checks/dev-nowatch.mjs 88''00",
                 # the T-5768 review (Neon): native writers kept to the tree
                 "ruff check --fix C:/Users/anita/projects/maps/trainworld/tools", f"{py} -m ruff format ../../trainworld/tools",
                 "ruff check -o trainworld/data/packs/realms.geojson trainworld/tools", "ruff check -qo x trainworld",
                 "ruff check --output-file=x trainworld", "ruff check --cache-dir trainworld/data/.cache trainworld/tools",
                 "ruff check ../../trainworld/tools", "ruff check artifacts/trainworld", "ruff format trainworld/tools",
                 "node trainworld/tools/corridor_file.mjs --out ../../trainworld/app/src/game/market-corridors.bin",
                 "node ../../trainworld/checks/l10n-write.mjs", "node C:/Users/anita/projects/maps/trainworld/checks/x.mjs",
                 "node /c/x/a.mjs", "node --test trainworld/tools/a.test.mjs --import=../x.mjs",
                 f"node {wl.scratch_dir('other')}/a.mjs", "npx vite-node ../../trainworld/tools/x.ts",
                 "npx vite-node C:/x.ts", "npx vite-node trainworld/tools/perf_bench.mjs run", "npx vite-node -e 1",
                 f"{py} -m trainworld.tools.r2_purge", f"{py} -m unittest trainworld.tools.ops.test_x",
                 f"{py} trainworld/tools/release/x.py", f"{py} -u trainworld/board/watch.py"]
        deny = claude_agent.worker_deny_rules()
        self.assertEqual([c for c in cmds if not wl.claude_refusal(c, deny, "mine")], [])
        for cmd in ("cat x", "sort -k2 x", "rg -n x trainworld", "grep -c x y 2>/dev/null", f"{py} trainworld/tools/x.py 2>&1",
                    "node trainworld/checks/play.mjs do 'a > b'", "diff a b", "wc -l x", "git grep -o x", "git diff --stat",
                    'node trainworld/checks/wait.mjs x "a|b # c" 5', "cat x &>/dev/null", "ruff check --fix trainworld/tools",
                    f"{py} -m ruff check trainworld/tools/ops",
                    "npm run test:ts --prefix trainworld/app -- src/map/corridors.test.ts",
                    "npm run check --prefix trainworld/app", "npx --prefix trainworld/app tsc --noEmit --pretty false",
                    "git log --oneline -3\ngit status", "timeout 60 node trainworld/checks/line-limit.mjs",
                    "cat 'a # b'", "grep -n 'x$' y", "node --import x trainworld/checks/x.mjs", "node trainworld/tools/x.mjs -p",
                    "cat ../x", "git add -A", "ruff check --select=E501 trainworld/tools",
                    f"node {wl.scratch_dir('mine')}/a.mjs",
                    "npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts",
                    f"{py} -m ruff check --fix trainworld/tools/ops/x.py", f"{py} -m unittest trainworld/tools/test_x.py",
                    "node trainworld/checks/agent-tree.mjs finish mine"):   # agent-tree.mjs refuses this itself
            self.assertIsNone(wl.claude_refusal(cmd, deny, "mine"), cmd)

    def test_agent_tree_rebase_and_continue_only_on_the_workers_own_tree(self):
        """Gemini's allow rules name the own-tree forms; agent-tree.mjs refuses the rest itself in any worker run
        (workerRefusal, landings.test.mjs)."""
        at = "node trainworld/checks/agent-tree.mjs"
        for sub in ("rebase", "continue"):
            self.assertTrue(wl.verdict(f"{at} {sub} mine", "mine")["gemini"], sub)
            for cmd, tree in ((f"{at} {sub} other", "mine"), (f"{at} {sub} mine", None), (f"{at} {sub} mine --force", "mine")):
                self.assertFalse(wl.verdict(cmd, tree)["gemini"], cmd)
        for ok in (f"{at} continue mine --take-deleted trainworld/sim/copy.rs",
                   f"{at} continue mine --take-deleted trainworld/sim/a.rs --take-deleted trainworld/checks/b.mjs"):
            self.assertTrue(wl.verdict(ok, "mine")["gemini"], ok)
        for bad, tree in ((f"{at} continue mine --take-deleted", "mine"),
                          (f"{at} continue mine --take-deleted ../x", "mine"),
                          (f"{at} continue other --take-deleted trainworld/sim/a.rs", "mine"),
                          (f"{at} rebase mine --take-deleted trainworld/sim/a.rs", "mine")):
            self.assertFalse(wl.verdict(bad, tree)["gemini"], bad)
        for sub in ("finish", "remove", "new", "park", "land"):
            self.assertFalse(wl.verdict(f"{at} {sub} mine", "mine")["gemini"], sub)
        self.assertEqual(wl.verdict("node trainworld/checks/line-limit.mjs", "mine"), {"gemini": True, "claude": True})

    def test_scratch_folder_is_written_and_runs_own_scripts(self):
        mine, py = wl.scratch_dir("mine"), f"{twpaths.maps().as_posix()}/{wl.VENV_PY}"
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        for cmd in (f"{py} -I {mine}/repro.py", f"{py} {mine}/geos_version.py", f"{py} -I {mine}/peek.py a.json --zone uz",
                    f"{wl.VENV_PY} -I {mine}/repro.py", wl._bash_path(py) + f" {wl._bash_path(mine)}/repro.py",
                    f"{py} -I {mine}/repro.py".replace("/", "\\"), f"python -I {mine}/peek.py a.json", f"{py} {mine}/sub/repro.py"):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in (f"node {mine}/shot.mjs", f"node {wl._bash_path(mine)}/shot.mjs a.json", f"node {mine}/shot.mjs".replace("/", "\\"),
                    f"node {mine}/sub/a.mjs"):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in (f"python3 -I {mine}/peek.py a.json", f"py {mine}/peek.py",                 # not the venv's python
                    f"{py} {wl.scratch_dir('other')}/repro.py",                                # another agent's folder
                    f"{py} {mine}/repro.txt", f"{py} {mine}/../other/repro.py",
                    f"{py} artifacts/trainworld/scratch/mine/repro.py",                       # through the tree's link
                    f"{py} C:/Users/anita/x/repro.py", f"{py} trainworld/data/repro.py",       # outside scratch
                    f'{py} -c "print(1)"', f"{py} -I -c 1 {mine}/repro.py",
                    f"{py} {mine}/tasks.py"):                                                    # refused names still refused
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)
        self.assertEqual(wl.verdict(f"{py} -I {mine}/repro.py"), none)   # no tree, no scratch folder
        self.assertFalse(wl.verdict(f"node {mine}/shot.mjs")["gemini"])
        self.assertEqual(wl.verdict(f"node trainworld/checks/play.mjs do 'shot(\"{mine}/a.png\")'", "mine"),
                         {"gemini": True, "claude": True})
        self.assertIn(f"write_file({mine})", gemini_agent.settings("mine")["permissions"]["allow"])
        self.assertIn(f"Write(/{wl._bash_path(mine)}/**)", claude_agent.worker_settings("mine")["permissions"]["allow"])

    def test_only_the_new_zones_map_runs_from_release(self):
        run = f"{wl.VENV_PY} trainworld/tools/release/"
        cmd = f"{run}new_zones_map.py --version v0.5.0"
        self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": True, "claude": True})
        self.assertTrue(wl.verdict(f"{cmd} --out {wl.scratch_dir('mine')}/a.png", "mine")["claude"])
        for name in ("builds.py", "sub/new_zones_map.py"):
            self.assertEqual(wl.verdict(run + name, "mine"), {"gemini": False, "claude": False}, name)

    def test_sweep_12_07_rules(self):
        """The 12-07 permission sweep (artifacts/trainworld/review/worker-permission-sweep.md): each rule allowed, and its
        near misses refused."""
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        claude_only = {"gemini": False, "claude": True}
        trees, maps = (twpaths.maps() / ".tw-trees").as_posix(), twpaths.maps().as_posix()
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
                # ".." that is not a path step
                "node trainworld/checks/play.mjs do '[...out].sort()'",
                venv("python trainworld/tools/agent_cargo.py test range_0..n"),
            ]),
            (claude_only, [
                "node --check trainworld/app/src/ui/x.ts", "node --check trainworld/a.mjs trainworld/b.mjs", "node -c trainworld/x.mjs",
                "node trainworld/checks/old/t2162-diagram-names.mjs nyc", "node trainworld/checks/my-new-check.mjs --x 1",
                "node --test trainworld/checks/l10n-write.test.mjs --test-name-pattern=TEMP",
                "node --test trainworld/checks/t5453-split-balance.mjs trainworld/checks/t3373-plan.mjs",
                "node --test --import=C:/x.mjs trainworld/tools/a.test.mjs",
                # git -C reads anywhere
                f"git -C {trees}/widen-end-shapes diff --stat master", f"{'git -C ' + wl._bash_path(trees)}/iraq-parked log --oneline -6",
                f"git -C {trees}/x/trainworld show HEAD:trainworld/a.py", f"git -C {maps} status",
                # git apply of a patch in the worker's own tree
                f"git apply --check -3 {patch}", f"git apply -3 {patch}", f"git apply --stat {wl._bash_path(patch)}",
                f"git apply {diff}", f"git apply {patch} && git status",
            ]),
            (none, [
                # refused names, in any spelling, when run
                "python -I trainworld/tools/handoff.py", "venv\\Scripts\\python.exe trainworld\\tools\\tasks.py left T-1",
                "python trainworld/board/watch.py", f"{wl.VENV_PY} -u trainworld/board/watch.py",
                f"'{maps}/{wl.VENV_PY}' trainworld/tools/tasks.py list", f"'{maps}/{wl.VENV_PY}' -I trainworld/tools/deploy.py",
                "node trainworld/checks/t1-a.mjs trainworld/tools/tasks.py",
                "python -m unittest trainworld/tools/ops/test_pack_integrity.py",
                "powershell -File trainworld/tools/ops/bench_hold.ps1", "node -e 1", "node trainworld/tools/perf_bench.mjs run --save nyc",
                "node trainworld/checks/smoke.mjs", "node trainworld/checks/dev-nowatch.mjs 8800",
                # git -C only reads; git apply only a readable patch that touches no shared folder or bookkeeping doc
                "git worktree list", f"git -C {maps} commit -m x", f"git -C {trees}/x checkout master", f"git -C {trees}/x stash",
                f"git -C {trees}/x diff --output=/c/x", f"git -C {trees}/x commit -m status", f"git -C {trees}/x -c core.pager=evil log",
                f"git -C {trees}/x apply {patch}",
                "git apply x.patch", f"git apply {maps}/artifacts/trainworld/scratch/mine/x.patch",
                f"git apply {parked['missing']}", f"git apply -3 {parked['docs']}", f"git apply {parked['link']}",
                f"git apply {parked['p1']}", f"git apply {parked['git']}", f"git apply {parked['dot']}",
                f"git apply {patch} {diff}", f"cd {trees}/other && git apply {patch}", f"git am {patch}",
                f"git apply --directory=trainworld/data/packs {patch}", f"git apply --unsafe-paths {patch}",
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
        for cmd in (f"nohup git -C {maps} commit -m x", f"X=1 git apply {parked['docs']}", "nice -n 5 node -pe 1",
                    "timeout 60s python -S trainworld/tools/x.py", "cd .."):   # wrapper words Claude Code may drop
            self.assertIsNotNone(wl.claude_refusal(cmd, deny, "mine"), cmd)
        self.assertIsNone(wl.claude_refusal(f"timeout 60 git apply -3 {patch}", deny, "mine"))

    def test_delete_own_additions(self):
        delete = "node trainworld/checks/agent-tree.mjs delete"
        for prompt in (gemini_agent.PROMPT, claude_agent.PROMPT):
            self.assertIn("git rm trainworld/<file>", prompt)
            self.assertIn(delete + " {tree_name} trainworld/<file>", prompt)
        self.assertEqual(wl.verdict(delete + " mine trainworld/a trainworld/b", "mine"), {"gemini": True, "claude": True})
        for args in ("other trainworld/x", "mine", "mine trainworld/../x", "mine C:/trainworld/x"):
            self.assertFalse(wl.verdict(f"{delete} {args}", "mine")["gemini"])

    def test_worker_hold_and_restore_across_runners(self):
        hold = 'powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 0'
        edit = 'node trainworld/tools/edit_bench.mjs --save nyc'
        restore = 'node trainworld/checks/agent-tree.mjs restore mine'
        rules = wl.codex_rules("mine")
        prefixes = [json.loads(p) for p in re.findall(r'pattern=(\[.*?\]), decision="allow"', rules)]
        for cmd in (f'{hold} -Run "{edit}"', f"{restore} trainworld/app/src/game/movePlan.ts trainworld/tools/test.py"):
            self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": True, "claude": True})
            self.assertTrue(any(cmd.split()[:len(p)] == p for p in prefixes), cmd)
        self.assertFalse(any(wl.verdict(f'{hold} -Run "{edit} --baseline"', "mine").values()))
        for suffix in ("", " trainworld/../other", " C:/trainworld/x"):
            self.assertFalse(wl.verdict(restore + suffix, "mine")["gemini"])

    def test_benchmarks_run_under_the_hold_from_the_own_tree(self):
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        hold = "powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1"
        edit, perf = "node trainworld/tools/edit_bench.mjs", "node trainworld/tools/perf_bench.mjs"
        fps = "node trainworld/tools/fps_bench.mjs"
        dist = f"{twpaths.maps().as_posix()}/artifacts/trainworld/perfbench/dist/mine"
        win_dist = dist.replace("/", "\\")
        mine, other = wl.scratch_dir("mine"), wl.scratch_dir("other")
        py = f"{twpaths.maps().as_posix()}/{wl.VENV_PY}"
        win_py, win_mine = py.replace("/", "\\"), mine.replace("/", "\\")
        for cmd in (f'{hold} -Run "{edit}"', f'{hold} -Cores 4 -Run "{edit} --url http://localhost:6210/ --save nyc"',
                    f'{hold} -Cores 4 -Run "node {mine}/t6269_steps.mjs"',
                    f'{hold} -Run "node {mine}/timing/steps.mjs --save nyc --runs=2"',
                    f'{hold} -Run "python {mine}/steps.py --save nyc"',
                    f'{hold} -Run "venv/Scripts/python.exe {mine}/steps.py"',
                    rf'{hold} -Run "venv\Scripts\python.exe -I {mine}/timing/steps.py --runs 2"',
                    rf'{hold} -Run "{win_py} {win_mine}\steps.py --save nyc"',
                    f'{hold} -Run "{py} -I {mine}/steps.py"', f'{hold} -Run "{py} {mine}/steps.py"',
                    f'{hold} -Run "{edit} --compare abc12345+changes"', f'{hold} -Timeout 600 -Run "{perf} build . --label mine"',
                    f'{hold} -Run "{perf} build . --label mine-before"', f'{hold} -Run "{perf} run {dist} --label mine --saves nyc"',
                    f'{hold} -Run "{perf} compare {dist} {dist}-before --runs 1"',
                    f'{hold} -Run "{fps} {dist} --save nyc"',
                    f'{hold} -Cores 4 -Run "{fps} {win_dist}-master --save nyc --workers 0 --tool station --label mine-master"',
                    f"{edit} --show", f"{edit} --show abc12345@20261208101112-42"):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        refused = [f'{hold} -Run "{edit} --baseline"', f'{hold} -Run "{perf} run {dist} --label mine --baseline"',
                   f'{hold} -Run "node {other}/steps.mjs"', f'{hold} -Run "{py} {other}/steps.py"',
                   f'{hold} -Run "node {mine}/../other/steps.mjs"', f'{hold} -Run "node {mine}.mjs"',
                   f'{hold} -Run "node {mine}/steps.py"', f'{hold} -Run "{py} -S {mine}/steps.py"',
                   f'{hold} -Run "node {mine}/steps.mjs & del x"',
                   rf'{hold} -Run "venv\Scripts\python.exe {win_mine}\..\other\steps.py"',
                   f'{hold} -Run "python {mine}/steps.py --save nyc > x"',
                   f'{hold} -Run "py {mine}/steps.py"',
                   f'{hold} -Run "{perf} run {dist} --published v1.2.3"', f'{hold} -Run "{edit} --shots trainworld/data/x"',
                   f'{hold} -Run "{perf} run {dist} --label a/../../x"', f'{hold} -Run "{perf} prune --days 0"',
                   f'{hold} -Run "{perf} published mine v1.2.3"', f'{hold} -Run "{perf} build ."',
                   f'{hold} -Run "{perf} build . --label other"', f'{hold} -Run "{perf} build . --label mine2"',
                   f'{hold} -Run "{perf} build master --label mine"', f'{hold} -Run "{edit} --url http://localhost:8800/"',
                   f'{hold} -Run "{edit} & del x"', f'{hold} -Run "{edit} > x"', f'{hold} -Run "{edit}" -Name other',
                   f'{hold} -Run "{edit}" -Restore', f"{hold} -Restore", f'{hold} -Run "{fps}"',
                   f"{fps} {dist} --save nyc", f'{hold} -Run "{fps} {dist}"',
                   f'{hold} -Run "{fps} {dist}2 --save nyc"', f'{hold} -Run "{fps} {dist}/../other --save nyc"',
                   f'{hold} -Run "{fps} trainworld/app/dist --save nyc"', f'{hold} -Run "{fps} {dist} --save nyc > x"',
                   f'{hold} -Run "{fps} {dist} --save nyc --shots x"', f'{hold} -Run "{fps} {dist} --save ../x"',
                   f'{hold} -Run "{edit}" trainworld/tools/ops/snap8800.py', edit, f"{edit} --compare abc12345",
                   f"{edit} --show --baseline", f"{perf} run {dist}", f'{hold.replace("bench_hold", "reserve_cores")} -Run "{edit}"',
                   f'{hold}x -Run "{edit}"', "powershell -Command ls",
                   f'powershell -File trainworld/tools/ops/bench_hold.ps1 -Run "{edit}"']
        for cmd in refused:
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)
        self.assertEqual(wl.verdict(f'{hold} -Run "{edit}"'), none)   # no tree
        self.assertEqual(wl.verdict(f'{hold} -Run "{fps} {dist} --save nyc"', "other"), none)
        # the denies hold on their own, whatever a global grant allows
        deny = gemini_agent.settings("mine")["permissions"]["deny"]
        for cmd in [f"python trainworld/tools/ops/{s}" for s in ("", "bench", "bench_hold.ps", "bench_hold.ps10", "x.py")] + [
                edit, f"{edit} --compare x", f"{edit} --show --baseline", f"{perf} run x", "node --check x/perf_bench.mjs",
                f"{fps} {dist} --save nyc"]:
            self.assertFalse(wl.agy_ok(cmd, [r"command(regex:.*)"], deny), cmd)

    def test_figure_diff_writes_where_the_write_guard_lets_python_write(self):
        """save_net.py is a checks/ script under the venv's write guard; demand_mem (Rust) writes --lines and --meta, so
        agent_cargo.figure_args asks the guard's rule first."""
        sn, fig = venv("python trainworld/checks/save_net.py"), venv("python trainworld/tools/agent_cargo.py figures")
        for cmd in (f"{sn} a.save trainworld/sim/target/figures-nyc.net", f"{fig} --zones nyc --lines x.tsv"):
            self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": True, "claude": True}, cmd)
        tmp = tempfile.mkdtemp()   # a test process may write only the temp folder (twpaths.writable)
        self.addCleanup(shutil.rmtree, tmp, True)
        here = os.path.join(tmp, "x.tsv")
        self.assertEqual(agent_cargo.figure_args(["--zones", "nyc", "--lines", here, "--meta", here, "--save", "--x"]),
                         ["--zones", "nyc", "--lines", here, "--meta", here, "--save", "--x"])
        for flag in ("--lines", "--meta"):
            with self.assertRaises(SystemExit):
                agent_cargo.figure_args([flag, "C:/tw-not-temp/x.tsv"])
        self.assertEqual(agent_cargo.figure_args(["--save", "a.save"])[1], os.path.abspath("a.save"))   # read, not written

    def test_safety_hooks_still_run_for_claude(self):
        cmds = [h["command"] for m in claude_agent.worker_hooks()["PreToolUse"] for h in m["hooks"]]
        self.assertTrue(any(c.endswith("trainworld/tools/aws/guard.py --hook") for c in cmds))
        self.assertTrue(any(c.endswith("trainworld/tools/ops/tree_guard.py --worker") for c in cmds))

    def hook(self, tool_input, *args, cwd=None, tool=None):
        data = {"tool_input": tool_input, "cwd": cwd, **({"tool_name": tool} if tool else {})}
        r = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), *args], input=json.dumps(data),
                           capture_output=True, text=True, **gemini_agent.hidden())
        return r.returncode

    def test_tree_guard_refuses_a_powershell_rewrite_of_a_doc(self):
        for cmd, cwd, want in (
                ("Get-Content trainworld/docs/a.md | Set-Content trainworld/docs/a.md", "C:/m", 2),
                ("(Get-Content a.md -Raw) -replace 'x','y' | Out-File -Encoding utf8 'a.md'", "C:/m/trainworld/docs", 2),
                ("Get-Content trainworld/docs/a.md | Select-String x", "C:/m", 0),
                ("Get-Content trainworld/docs/a.md | Set-Content C:/m/artifacts/a.md", "C:/m", 0),
                ("git rm -r trainworld/tools", "C:/m", 0)):
            self.assertEqual(self.hook({"command": cmd}, cwd=cwd, tool="PowerShell"), want, cmd)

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
        run = {"command": f"{twpaths.maps().as_posix()}/{wl.VENV_PY} -I {wl.scratch_dir('mine')}/a/repro.py"}
        self.assertEqual(self.hook(run, "--worker", cwd=tree), 0)
        self.assertEqual(self.hook(run, "--worker", cwd="C:/m/.tw-trees/other"), 2)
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

    def test_tree_guard_time_warning_fires_once_before_limit_only(self):
        tree = "C:/m/.tw-trees/mine"
        data = json.dumps({"tool_input": {"command": "git status"}, "cwd": tree, "tool_name": "Bash"})
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "warned.flag"
            now_t = time.time()
            base_env = {**os.environ, "TW_WORKER_TASK": "T-6032", "TW_WORKER_WARNED": str(flag)}
            # Past warn_at, before limit: emits shared warning once
            env = {**base_env, "TW_WORKER_WARN_AT": str(now_t - 60), "TW_WORKER_DEADLINE": str(now_t + 900)}
            r1 = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), "--worker"],
                                input=data, env=env, capture_output=True, text=True, **gemini_agent.hidden())
            self.assertEqual(r1.returncode, 0, r1.stderr)
            ctx = json.loads(r1.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("Time warning:", ctx)
            self.assertIn("trainworld/notes/T-6032.md", ctx)
            self.assertTrue(flag.exists())
            # Second call with flag present: prints nothing
            r2 = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), "--worker"],
                                input=data, env=env, capture_output=True, text=True, **gemini_agent.hidden())
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(r2.stdout.strip(), "")
            # Past limit (write-up) with fresh flag: prints nothing
            flag2 = Path(tmp) / "warned2.flag"
            env_past = {**base_env, "TW_WORKER_WARNED": str(flag2),
                        "TW_WORKER_WARN_AT": str(now_t - 1200), "TW_WORKER_DEADLINE": str(now_t - 10)}
            r3 = subprocess.run([sys.executable, str(TOOLS / "ops" / "tree_guard.py"), "--worker"],
                                input=data, env=env_past, capture_output=True, text=True, **gemini_agent.hidden())
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertEqual(r3.stdout.strip(), "")
            self.assertFalse(flag2.exists())


class BriefCommands(Rooted):
    def test_closing_commands(self):
        (twpaths.main() / "notes/T-1.md").write_text("## Deletes\n", encoding="utf-8")
        result = subprocess.run(["node", str(TW / "checks/landing-checks.mjs"), str(twpaths.maps() / ".tw-trees/t1"),
                                 "--task", "T-1"], capture_output=True, text=True, check=True, **gemini_agent.hidden())
        rows = json.loads(result.stdout)
        self.assertTrue(all(not row["why"] for row in rows))
        self.assertIn("--deletes trainworld/notes/T-1.md", rows[0]["worker"][0])
        rules = wl.codex_rules("t1")
        for row in rows:
            for cmd in row["worker"]:
                self.assertEqual(wl.verdict(cmd, "t1"), {"gemini": True, "claude": True}, cmd)
                words = cmd.split()
                self.assertTrue(any(wl._codex_rule(words[:i], "allow") in rules for i in range(1, len(words) + 1)), cmd)

    def build(self, kind="tooling"):
        root = twpaths.main()
        Path(root, "TASKS.md").write_text("- T-1 [ ] Do a thing\n", encoding="utf-8")
        a = argparse.Namespace(task="T-1", kind=kind, model="opus", tree="t1",
                               decisions=None, invariant=False, todo=None)
        return brief.build(a, str(root))

    def test_release_translation_commands(self):
        source = Path("app/src/i18n/intl.ts")
        dest = twpaths.maps() / ".tw-trees/t1/trainworld" / source
        dest.parent.mkdir(parents=True)
        shutil.copyfile(TW / source, dest)
        with mock.patch.object(brief, "closing_lines", return_value=brief.closing_lines(twpaths.maps() / "missing", "T-1")):
            text = self.build(kind="translate")
        langs = re.search(r"in all \d+ languages \((.*?)\)", text)[1].split(", ")
        self.assertEqual(len(langs), 15)
        self.assertNotIn("en", langs)
        self.assertIn("Never rebase", text)
        self.assertIn("10 lines per language", text)
        self.assertIn(wl.scratch_dir("t1") + "/<lang>-tr.json", text)
        self.assertNotIn("dev-nowatch", text)
        commands = re.findall(r"`((?:node|npm) [^`]+)`", text)
        commands.append(re.search(r"node trainworld/checks/gates\.mjs", text)[0])
        self.assertEqual(len(commands), 5)
        g = gemini_agent.settings("t1")["permissions"]
        for lang in langs:
            for template in commands:
                cmd = template.replace("<lang>", lang)
                self.assertTrue(wl.agy_ok(cmd, **g), cmd)

    def test_every_command_the_brief_gives_is_allowed(self):
        self.assertIn("brief.py", wl.REFUSED_SCRIPTS)
        self.assertFalse(any(wl.verdict("venv/Scripts/python.exe trainworld/tools/brief.py T-1", "t1").values()))
        text = self.build()
        cmds = re.findall(r"(?:\bpython|\bnode|venv/Scripts/python\.exe) trainworld/[\w/.-]+\.(?:py|mjs)"
                          r"(?: continue [\w.-]+| \d+)?", text)
        self.assertTrue(cmds)
        for cmd in cmds:
            self.assertEqual(wl.verdict(cmd, "t1"), {"gemini": True, "claude": True}, cmd)
        self.assertNotIn("tasks.py", text.replace("Don't run tasks.py", ""))
        self.assertIn("If a command you need is refused, please don't work around it", text)

    def test_the_gates_run_with_every_option(self):
        cmd = "node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-1.md"
        self.assertEqual(wl.verdict(cmd, "t1"), {"gemini": True, "claude": True})

    def test_worker_probe(self):
        self.assertEqual(wl.verdict("node trainworld/checks/t6231-probe.mjs", "t6231"),
                         {"gemini": True, "claude": True})

    def test_gemini_prompt_python_lines_are_allowed(self):
        lines = wl.prompt_lines()
        self.assertIn("test <name> [--ignored] [--nocapture] [--save <path>] [--secs N]", lines[0])
        self.assertTrue(lines[0].startswith(f"{wl.VENV_PY} trainworld/tools/agent_cargo.py test | wasm | check | figures"))
        for sub in ("test", "wasm", "check", "figures"):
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

    def test_a_covering_pass_ends_the_streak(self):
        """T-5792: a passing run ends the streak of every filter whose tests it ran, never a broader one."""
        self.assertIsNone(agent_cargo.run_covers(["--ignored"]))
        self.assertIsNone(agent_cargo.run_covers(["foo", "--skip", "x"]))
        self.assertIsNone(agent_cargo.run_covers(["foo", "--exact"]))
        self.assertEqual(agent_cargo.run_covers(["--nocapture"]), [])
        self.assertEqual(agent_cargo.run_covers(["foo", "--include-ignored"]), ["foo"])

        cases = [
            ("(full)", [], 0),
            ("(changed)", ["foo::"], 0),
            ("(changed)", ["baz::"], 3),
            ("foo", ["foo"], 0),
            ("foo --skip x", agent_cargo.run_covers(["foo", "--skip", "x"]), 3),
            ("foo", agent_cargo.run_covers(["foo", "--exact"]), 3),
            ("(full)", agent_cargo.run_covers(["--ignored"]), 3),
        ]
        for i, (pass_key, covers, want) in enumerate(cases):
            with self.subTest(pass_key=pass_key, covers=covers):
                log = os.path.join(self.tmp.name, f"runs-{i}.jsonl")
                for _ in range(3):
                    agent_cargo.log_run(log, "foo::bar", 101, 1.0, ["foo::bar"])
                agent_cargo.log_run(log, pass_key, 0, 1.0, [], covers=covers)
                got = agent_cargo.streaks(agent_cargo.read_runs(log), run="run-a").get("foo::bar", 0)
                self.assertEqual(got, want)

        # A narrower pass (`foo::bar::baz`) does not close a broader failing key (`foo`).
        log = os.path.join(self.tmp.name, "narrower.jsonl")
        for _ in range(3):
            agent_cargo.log_run(log, "foo", 101, 1.0, ["foo::other"])
        agent_cargo.log_run(log, "foo::bar::baz", 0, 1.0, [], covers=["foo::bar::baz"])
        self.assertEqual(agent_cargo.streaks(agent_cargo.read_runs(log), run="run-a").get("foo", 0), 3)

        # Legacy "(full)" record without a `covers` field still clears streaks.
        now = time.time()
        legacy = [{"key": "foo::bar", "exit": 101, "t": now, "run": "run-a"}] * 3 + [
            {"key": "(full)", "exit": 0, "t": now, "run": "run-a"},
        ]
        self.assertEqual(agent_cargo.streaks(legacy, run="run-a"), {})

    def test_main_refuses_the_sixth_run_before_claiming_cores(self):
        testroot.make(self)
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

    def test_diagnosis_only_three_named_runs_without_builder_notes(self):
        root = testroot.make(self)
        sim = str(root / "sim")
        self.log = agent_cargo.runs_log(sim)
        self.failing()
        result = subprocess.CompletedProcess([], 101, "test foo::bar ... FAILED")
        with (
            mock.patch.dict(os.environ, {twpaths.WORKER_DIAGNOSIS: "1"}),
            mock.patch.object(agent_cargo, "SIM", sim),
            mock.patch.object(agent_cargo, "TREE", str(root.parent)),
            mock.patch.object(agent_cargo, "sim_changed_files", return_value=[]),
            mock.patch.object(agent_cargo, "master_base", return_value=None),
            mock.patch.object(agent_cargo, "stamp_matches", return_value=True),
            mock.patch.object(agent_cargo, "sim_tree", return_value="tested"),
            mock.patch.object(agent_cargo, "build_folder") as folder,
            mock.patch.object(agent_cargo, "compile_check", return_value=0),
            mock.patch.object(agent_cargo, "claim", return_value=1) as claim,
            mock.patch.object(agent_cargo, "win_pin"),
            mock.patch.object(agent_cargo, "_cargo_env", return_value={}),
            mock.patch.object(agent_cargo, "run_cargo_captured", return_value=result) as cargo,
            mock.patch.object(agent_cargo, "note_refusal") as note,
            mock.patch.object(agent_cargo, "test_record") as record,
            mock.patch.object(subprocess, "run"),
            mock.patch("builtins.print"),
        ):
            def check(args, code):
                with self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(["test", *args])
                self.assertEqual(ex.exception.code, code)

            for cmd in ("wasm", "figures"):
                with self.assertRaises(SystemExit) as ex:
                    agent_cargo.main([cmd])
                self.assertEqual(ex.exception.code, 2)
            for args in ([], ["--full"], ["--skip", "foo"], ["--lib"], ["--ignored"]):
                check(args, 3)
            with mock.patch.object(agent_cargo, "_acquire_lock", return_value=False):
                check(["foo"], 3)
            folder.assert_not_called()
            claim.assert_not_called()
            with mock.patch.dict(os.environ, {"TW_WORKER_RUN": "other"}):
                self.failing(times=3)
            for args in (["foo::bar", "--nocapture"], ["foo::bar", "--exact"], ["a"]):
                check(args, 101)
                command = cargo.call_args.args[0]
                self.assertEqual(command.count("--exact"), 1)
                self.assertIn(args[0], command)
            check(["other"], 3)
            self.assertEqual((claim.call_count, cargo.call_count), (3, 3))
            note.assert_not_called()
            record.assert_not_called()
        entries = agent_cargo.read_runs(self.log)
        self.assertTrue(entries[-1]["refused"])
        self.assertEqual(agent_cargo.streaks(entries[1:], "run-a"), {})
        self.assertEqual(agent_cargo.streaks(entries, "run-a"), {"foo": 1})

    def test_log_lines(self):
        self.failing()
        (e,) = agent_cargo.read_runs(self.log)
        self.assertEqual((e["key"], e["exit"], e["failed"], e["run"], e["pid"]), ("foo", 101, ["foo::bar"], "run-a", os.getpid()))
        self.assertEqual(agent_cargo.run_key(["a::b", "--nocapture", "--skip", "c"]), "a::b --skip c")
        self.assertEqual(agent_cargo.run_key([]), "(full)")


class Grants1207(Rooted):
    def test_git_add_and_ruff_run_whole(self):
        py = wl.VENV_PY
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        for cmd in ("git add -- trainworld/sim/src/lib.rs", "git add -A"):
            self.assertTrue(wl.verdict(cmd, "mine")["claude"], cmd)
        # One shared rule for bare/python -m ruff check and py_compile across Gemini and Claude (T-6097)
        for cmd in ("ruff check trainworld/tools/ops",
                    "ruff check --fix trainworld/tools",
                    "ruff check --select=E501 trainworld/board/watch.py",
                    f"{py} -m ruff check trainworld/tools trainworld/board",
                    f"{py} -m ruff check trainworld/tools/ trainworld/board/",
                    f"{py} -m ruff check trainworld/board/watch.py",
                    f"{py} -I -m ruff check trainworld/tools/tasks.py",
                    f"{py} -m ruff check --fix trainworld/tools",
                    f"{py} -m ruff check --fix trainworld/tools/ops/x.py",
                    f"{py} -m ruff check --select=E501 trainworld/board/watch.py",
                    f"{py} -m ruff check trainworld/app/src/x.py",
                    f"{py} -m ruff check trainworld/data.py",
                    f"{py} -m py_compile trainworld/board/watch.py",
                    f"{py} -I -m py_compile trainworld/tools/tasks.py trainworld/board/watch.py",
                    f"{py} -m py_compile -q trainworld/tools/ops/tree_guard.py"):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in ("ruff check -o trainworld/data/x trainworld/tools",
                    "ruff check --config=C:/Users/anita/x.toml trainworld/tools",
                    "ruff check trainworld/data/x.py",
                    "ruff check trainworld/tools/aws/x.py",
                    f"{py} -m ruff check trainworld/tools/aws/x.py",
                    f"{py} -m ruff check -o trainworld/data/x trainworld/tools",
                    f"{py} -m ruff check -qo x trainworld/tools",
                    f"{py} -m ruff check --output-file=x trainworld/tools",
                    f"{py} -m ruff check --cache-dir trainworld/data/.cache trainworld/tools",
                    f"{py} -m ruff check --config=C:/Users/anita/x.toml trainworld/tools",
                    f"{py} -m ruff check --config trainworld/x.toml trainworld/tools",
                    f"{py} -m ruff check -c trainworld/x.toml trainworld/tools",
                    f"{py} -m ruff check -qc trainworld/x.toml trainworld/tools",
                    f"{py} -m ruff check --fix trainworld/data/x.py",
                    f"{py} -m ruff check trainworld/data",
                    f"{py} -m ruff check trainworld/app/node_modules/x.py",
                    f"{py} -m ruff check trainworld/app/node_modules",
                    f"{py} -m ruff check ../../trainworld/tools",
                    f"{py} -m ruff check C:/Users/anita/projects/maps/trainworld/tools",
                    f"{py} -m ruff format trainworld/board/watch.py",
                    f"{py} -m py_compile ../../outside.py",
                    f"{py} -m py_compile C:/Users/anita/x.py",
                    f"{py} -m py_compile artifacts/trainworld/x.py",
                    f"{py} -m py_compile trainworld/board/watch.txt",
                    f"{py} -m unittest trainworld.tools.ops.test_bench_hold"):
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)
        for cmd in (f"{py} trainworld/tools/ops/tree_guard.py", f"{py} -m unittest trainworld/tools/ops/test_x.py",
                    f"{py} -m ruff check x && {py} trainworld/tools/ops/x.py", "git -C C:/x add y", "git add x > y"):
            self.assertFalse(wl.verdict(cmd, "mine")["claude"], cmd)

    def test_ts_test_and_survey_permissions_agree_for_both(self):
        """One shared rule for npm run test:ts (src/ .test.ts only), checks/*.test.mjs, cores.py list, and git reads of tools/ops/."""
        both, none = {"gemini": True, "claude": True}, {"gemini": False, "claude": False}
        py = wl.VENV_PY
        for cmd in ("npm run test:ts --prefix trainworld/app src/map/corridors.test.ts",
                    "npm run test:ts --prefix trainworld/app -- src/map/corridors.test.ts",
                    "npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts",
                    "npm run test:ts --prefix trainworld/app src/ui/inspector/stopEdits.test.ts",
                    "node trainworld/checks/play-invariants.test.mjs",
                    "node --test trainworld/checks/landings.test.mjs trainworld/checks/remove.test.mjs",
                    f"{py} cores.py list",
                    "git ls-files trainworld/tools/ops/",
                    'git grep -n "tree_guard" trainworld/tools/ops/tree_guard.py'):
            self.assertEqual(wl.verdict(cmd, "mine"), both, cmd)
        for cmd in ("npx vite-node src/map/corridors.test.ts",
                    "npx --prefix trainworld/app vite-node trainworld/app/src/map/corridors.test.ts",
                    "npx prettier --write src/map/corridors.test.ts",
                    "npx --prefix trainworld/app prettier src/map/corridors.test.ts",
                    "npm run build --prefix trainworld/app",
                    "npm run test:ts --prefix trainworld/app -- -e 1",
                    "npm run test:ts --prefix trainworld/app -e 1",
                    "npm run test:ts --prefix trainworld/app -- --root trainworld/app src/map/corridors.test.ts",
                    "npm run test:ts --prefix trainworld/app -- ../../trainworld/app/src/map/corridors.test.ts",
                    "npm run test:ts --prefix trainworld/app -- src/map/../../tools/x.test.ts",
                    "npm run test:ts --prefix trainworld/app -- C:/Users/anita/x.test.ts",
                    "npm run test:ts --prefix trainworld/app -- src/map/corridors.ts",
                    "npm run test:ts --prefix trainworld/other -- src/map/corridors.test.ts",
                    "node trainworld/checks/../../x.test.mjs"):
            self.assertEqual(wl.verdict(cmd, "mine"), none, cmd)

    def test_cores_claim_and_release_under_the_own_name(self):
        py = wl.VENV_PY
        for cmd in (f"{py} cores.py claim 4 mine", f"{py} cores.py claim 4 mine --min 2 --timeout 600",
                    f"{py} cores.py release mine", "python cores.py claim 2 mine"):
            self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": True, "claude": True}, cmd)
        for cmd in (f"{py} cores.py claim 4 other", f"{py} cores.py claim 4 mine2", f"{py} cores.py release other",
                    f"{py} cores.py cap 16", f"{py} cores.py claim --pid 1 4 other", f"{py} cores.py total"):
            self.assertEqual(wl.verdict(cmd, "mine"), {"gemini": False, "claude": False}, cmd)
        self.assertFalse(any(wl.verdict(f"{py} cores.py claim 4 mine").values()))   # no tree, no name of its own
        self.assertIsNone(wl.claude_refusal("cat cores.py", [], "mine"))

    def test_sandbox_roots_covers_writable_worker_folders(self):
        maps = twpaths.maps()
        tree = maps / ".tw-trees" / "mine"
        tree.mkdir(parents=True, exist_ok=True)
        run_dir = maps / "artifacts" / "trainworld" / "codex" / "agents" / "mine-1"
        roots = {twpaths._prefix(r) for r in wl.sandbox_roots(tree, run_dir)}
        excluded = {
            twpaths._prefix(twpaths._tempdir()),
            twpaths._prefix(maps / ".tw-trees" / "_build"),
            twpaths._prefix(twpaths.wasm_store()),
            twpaths._prefix(tree),
        }
        with mock.patch.object(twpaths, "worker_run", return_value="run1"), \
                mock.patch.object(twpaths, "worker_tree", return_value=str(tree)), \
                mock.patch.object(twpaths, "in_test", return_value=False):
            over = os.environ.pop(twpaths.OVERRIDE, None)
            try:
                with mock.patch.object(twpaths, "maps", return_value=maps):
                    writable_dirs = {r for r in twpaths.writable() if r.endswith(os.sep)}
            finally:
                if over is not None:
                    os.environ[twpaths.OVERRIDE] = over
        self.assertTrue(writable_dirs - excluded <= roots, f"missing from sandbox_roots: {writable_dirs - excluded - roots}")
        self.assertIn(twpaths._prefix(maps / "trainworld" / "app" / "node_modules" / ".vite-temp"), roots)
        self.assertIn(twpaths._prefix(run_dir), roots)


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


if __name__ == "__main__":
    unittest.main()
