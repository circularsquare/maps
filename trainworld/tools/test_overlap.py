"""checks/overlap.mjs on a real git repo with two worktrees in a test's own maps folder (T-5761): the clashes, the launch
refusals (through tasks.py launch), and the main tree's copies that would block a landing.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_overlap.py
"""
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import testroot  # noqa: E402
import tasks  # noqa: E402

OVERLAP = TOOLS.parent / "checks" / "overlap.mjs"
AGENT_TREE = TOOLS.parent / "checks" / "agent-tree.mjs"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SAVE = "trainworld/sim/src/track/save.rs"


class Overlap(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        for rel in (SAVE, "trainworld/tools/a.py", "trainworld/docs/x.md", "trainworld/TASKS.md"):
            self.write(self.maps, rel, "one\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")
        for name in ("a", "b"):
            self.git("worktree", "add", "-q", "-b", f"tw/{name}", str(self.tree(name)), "master")
            self.record(name).write_text("{}", encoding="utf-8")     # as agent-tree.mjs new leaves a made tree
        self.board([{"name": "a", "tree": "a"}, {"name": "b", "tree": "b", "files": ["docs/x.md", "tools/c.py"]}])
        # tree a: save.rs, a non-doc file, and a note the main tree also has untracked; tree b: save.rs committed and docs/x.md
        self.write(self.tree("a"), SAVE, "a\n")
        self.write(self.tree("a"), "trainworld/tools/b.py", "tree\n")
        self.write(self.maps, "trainworld/tools/b.py", "main\n")
        self.write(self.tree("a"), "trainworld/notes/T-1.md", "tree\n")
        self.write(self.maps, "trainworld/notes/T-1.md", "main\n")
        self.write(self.tree("a"), "trainworld/docs/x.md", "a\n")
        self.write(self.tree("b"), "trainworld/docs/x.md", "b\n")
        self.write(self.tree("a"), "trainworld/wiki/page.txt", "a\n")
        self.write(self.tree("b"), "trainworld/wiki/page.txt", "b\n")
        self.write(self.tree("b"), SAVE, "b\n")
        self.git("-C", str(self.tree("b")), "commit", "-q", "-am", "b's work")

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.maps), *args] if args[0] != "-C" else ["git", *args], check=True,
                       capture_output=True, creationflags=NO_WINDOW)

    def tree(self, name):
        return self.maps / ".tw-trees" / name

    def record(self, name):
        return self.maps / ".git" / "worktrees" / name / "tw-copied-game-json.json"

    @staticmethod
    def write(base, rel, text):
        p = Path(base) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def board(self, agents):
        (self.root / "notes" / "board-live.json").write_text(json.dumps({"agents": agents, "upnext": []}), encoding="utf-8")

    def script(self, module, body, *args):
        code = f"import * as m from {json.dumps(module.as_uri())};{body}"
        p = subprocess.run(["node", "--input-type=module", "-e", code, *args], capture_output=True, text=True,
                           encoding="utf-8", creationflags=NO_WINDOW)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def node(self, *args):
        return subprocess.run(["node", str(OVERLAP), *args, "--maps", str(self.maps)], capture_output=True, text=True,
                              encoding="utf-8", creationflags=NO_WINDOW)

    def launch(self, tree, files=None):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(tasks.Root(str(self.root)), SimpleNamespace(
                names=[tree], task=None, no_task="test", tree=tree, files=files, model=None, what=None, diagnosis=None))
        return code, buf.getvalue()

    def test_clashes_between_trees_and_with_the_main_tree(self):
        p = self.node("--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [
            {"file": SAVE, "owners": ["a", "b"]},
            {"file": "trainworld/tools/b.py", "owners": ["the main tree", "a"]},
        ])

    def test_launch_refuses_meeting_files_and_undeclared_while_a_hotspot_is_held(self):
        code, out = self.launch("c")
        self.assertEqual(code, 2)
        self.assertIn("a holds the shared file(s) sim/src/track/save.rs", out)
        code, out = self.launch("c", "sim/src/track/")
        self.assertEqual(code, 2)
        self.assertIn("b already holds sim/src/track/save.rs", out)
        code, out = self.launch("c", "tools/c.py")    # b declared it and changed nothing there
        self.assertEqual(code, 2)
        self.assertIn("b already holds tools/c.py", out)
        code, out = self.launch("c", "tools/b.py")
        self.assertIn("the main tree has tools/b.py uncommitted", out)
        self.assertNotIn("c", {a["name"] for a in tasks.Root(str(self.root)).board()["agents"]})
        code, out = self.launch("c", "tools/a.py")
        self.assertEqual(code, 0, out)
        (row,) = [a for a in tasks.Root(str(self.root)).board()["agents"] if a["name"] == "c"]
        self.assertEqual(row["files"], ["tools/a.py"])

    def test_docs_never_count_as_overlap(self):
        out = self.script(OVERLAP, "console.log(JSON.stringify(["
                          "m.isDoc('docs/x.md'), m.isDoc('trainworld/docs/a.txt'), m.isDoc('wiki/p.txt'),"
                          "m.isDoc('notes/T-1.md'), m.isDoc('TASKS.md'), m.isDoc('tools/a.py')"
                          "]));")
        self.assertEqual(json.loads(out), [True, True, True, True, True, False])
        for i, files in enumerate(("docs/x.md", "docs/", "wiki/page.txt", "notes/T-1.md")):
            code, out = self.launch(f"d{i}", files)
            self.assertEqual(code, 0, f"{files}: {out}")

    def test_a_tree_still_being_made_clashes_with_nothing(self):
        before = self.node("--json").stdout
        # nothing checked out yet, so against master it reads as deleting every file
        self.git("worktree", "add", "-q", "--no-checkout", "-b", "tw/h", str(self.tree("h")), "master")
        self.board([{"name": n, "tree": n} for n in ("a", "b", "h")])
        p = self.node("--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, before)
        code, out = self.launch("c", "docs/")
        self.assertEqual(code, 0, out)

    def test_a_tree_stays_made_after_a_landing_puts_its_copies_back(self):
        self.script(AGENT_TREE, "m.restoreGameJson(process.argv[1]);", str(self.tree("a")))
        self.assertTrue(self.record("a").is_file())

    def test_main_tree_copies_block_the_landing(self):
        out = self.script(OVERLAP, "console.log(JSON.stringify(m.mainBlockers(['trainworld/notes/T-1.md', '" + SAVE
                          + "'], process.argv[1])));", str(self.maps))
        self.assertEqual(json.loads(out), ["trainworld/notes/T-1.md"])


if __name__ == "__main__":
    unittest.main()
