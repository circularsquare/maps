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
                names=[tree], task=None, no_task="test", tree=tree, files=files, model=None, diagnosis=None))
        return code, buf.getvalue()

    def test_clashes_between_trees_and_with_the_main_tree(self):
        p = self.node("--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [
            {"file": SAVE, "owners": ["a", "b"]},
            {"file": "trainworld/tools/b.py", "owners": ["the main tree", "a"]},
        ])

    def test_declare_short_paths_and_new_functions(self):
        self.write(self.maps, "trainworld/other/track/save.rs", "fn save() {}")
        self.git("add", "trainworld/other")
        self.git("commit", "-q", "-m", "ambiguous suffix")
        result = json.loads(self.script(OVERLAP, "console.log(JSON.stringify(m.declarable(process.argv.slice(1))))",
                                        "track/save.rs", "save.rs", "src/track/save.rs#new", "tools/new.py",
                                        "sim/src/track", "missing/save.rs", "tools/a.py#fresh", "TASKS.md"))
        self.assertEqual(result["refused"], ["track/save.rs", "sim/src/track", "missing/save.rs"])
        self.assertEqual(result["files"], [SAVE + "#*", "trainworld/tools/new.py", "trainworld/tools/a.py"])
        self.assertEqual(result["added"], ["trainworld/tools/new.py"])
        self.assertFalse(result["left"])

    def test_a_plan_of_notes_alone_still_declares_its_files(self):
        declared = json.loads(self.script(OVERLAP, "console.log(JSON.stringify(m.declarable(process.argv.slice(1))))",
                                          "trainworld/notes/T-1.md"))["files"]
        self.assertEqual(declared, ["trainworld/notes/T-1.md"])
        code, out = self.launch("c", ",".join(declared))   # a holds a shared file
        self.assertEqual(code, 0, out)

    def test_launch_refuses_meeting_files_and_undeclared_while_a_hotspot_is_held(self):
        code, out = self.launch("c")
        self.assertEqual(code, 2)
        self.assertIn("a holds the shared file(s) sim/src/track/save.rs", out)
        code, out = self.launch("c", "sim/src/track/")
        self.assertEqual(code, 2)
        self.assertIn("sim/src/track/ is a folder", out)
        self.assertIn("sim/src/track/x.rs#fn1#fn2", out)
        self.assertIn("#*", out)
        self.assertNotIn("b already holds", out)
        code, out = self.launch("c", "sim/src/track")
        self.assertEqual(code, 2)
        self.assertIn("sim/src/track is a folder", out)
        self.assertIn("sim/src/track/x.rs#fn1#fn2", out)
        code, out = self.launch("c", "sim/src/track/save.rs")
        self.assertEqual(code, 2)
        self.assertIn("sim/src/track/save.rs#fn1#fn2", out)
        self.assertIn("sim/src/track/save.rs#*", out)
        code, out = self.launch("c", "sim/src/track/save.rs#*")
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

    def test_a_tree_whose_code_is_written_holds_only_what_it_changed(self):
        row = {"name": "b", "tree": "b", "files": ["tools/c.py"], "started": "2026-01-01T00:00:00Z"}
        self.board([row])
        self.assertIn("b already holds tools/c.py", self.launch("c", "tools/c.py")[1])
        report = {"name": "b", "at": "2026-01-01T01:00:00+00:00", "text": "**Code written**\nx.py changed"}
        self.write(self.maps, "trainworld/notes/agent-reports/r-1.json", json.dumps(report))
        code, out = self.launch("c", "tools/c.py")
        self.assertEqual(code, 0, out)
        code, out = self.launch("d", "sim/src/track/save.rs#*")    # b changed it
        self.assertIn("b already holds sim/src/track/save.rs", out)

    def test_docs_never_count_as_overlap(self):
        out = self.script(OVERLAP, "console.log(JSON.stringify(["
                          "m.isDoc('docs/x.md'), m.isDoc('docs/x.md#sec'), m.isDoc('trainworld/docs/a.txt'), m.isDoc('wiki/p.txt'),"
                          "m.isDoc('notes/T-1.md'), m.isDoc('TASKS.md'), m.isDoc('tools/a.py')"
                          "]));")
        self.assertEqual(json.loads(out), [True, True, True, True, True, True, False])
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

    def test_a_copy_of_masters_file_is_nobodys_change(self):
        for rel in ("trainworld/tools/a.py", "trainworld/tools/new.py"):
            self.write(self.maps, rel, "two\n")
        self.git("add", "trainworld/tools/a.py", "trainworld/tools/new.py")
        self.git("commit", "-q", "-m", "master moves on")
        before = self.node("--json").stdout
        for name in ("a", "b"):
            (self.tree(name) / "trainworld/tools/a.py").write_bytes(b"two\r\n")
            (self.tree(name) / "trainworld/tools/new.py").write_bytes(b"two\n")
        self.assertEqual(self.node("--json").stdout, before)
        code, out = self.launch("c", "tools/a.py,tools/new.py")
        self.assertEqual(code, 0, out)
        self.write(self.tree("b"), "trainworld/tools/empty.py", "")    # not in master, so b's own
        code, out = self.launch("d", "tools/empty.py")
        self.assertIn("b already holds tools/empty.py", out)

    def test_a_deletion_master_also_made_is_nobodys_change(self):
        for rel in ("trainworld/tools/gone.py", "trainworld/tools/kept.py"):
            self.write(self.maps, rel, "one\n")
        self.git("add", "trainworld/tools/gone.py", "trainworld/tools/kept.py")
        self.git("commit", "-q", "-m", "two files")
        self.git("-C", str(self.tree("a")), "merge", "-q", "--ff-only", "master")
        self.git("rm", "-q", "trainworld/tools/gone.py")
        self.git("commit", "-q", "-m", "master deletes one")
        for name in ("gone.py", "kept.py"):
            (self.tree("a") / "trainworld/tools" / name).unlink()
        out = self.script(OVERLAP, "console.log(JSON.stringify(m.treeFiles(process.argv[1])));", str(self.tree("a")))
        self.assertNotIn("trainworld/tools/gone.py", json.loads(out))
        self.assertIn("trainworld/tools/kept.py", json.loads(out))

    def test_main_tree_copies_block_the_landing(self):
        out = self.script(OVERLAP, "console.log(JSON.stringify(m.mainBlockers(['trainworld/notes/T-1.md', '" + SAVE
                          + "'], process.argv[1])));", str(self.maps))
        self.assertEqual(json.loads(out), ["trainworld/notes/T-1.md"])


EN = "trainworld/app/src/i18n/messages/en.json"
CHANGELOG = "trainworld/changelog/next.json"


class KeyOverlap(unittest.TestCase):
    """Message files clash by key, the changelog never, and a rebase merges two trees' new keys."""
    git, tree, record, write, board, node, script, launch = (Overlap.git, Overlap.tree, Overlap.record, Overlap.__dict__["write"],
                                                              Overlap.board, Overlap.node, Overlap.script, Overlap.launch)

    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        self.write(self.maps, EN, self.messages())
        self.write(self.maps, CHANGELOG, "{}\n")
        self.write(self.maps, "trainworld/TASKS.md", "one\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")
        for name in ("a", "b"):
            self.git("worktree", "add", "-q", "-b", f"tw/{name}", str(self.tree(name)), "master")
            self.record(name).write_text("{}", encoding="utf-8")
        self.board([{"name": "a", "tree": "a", "files": ["app/src/i18n/messages/en.json", "changelog/next.json"]},
                    {"name": "b", "tree": "b"}])

    @staticmethod
    def messages(**more):
        return json.dumps({"x.old": "old", **{k.replace("_", "."): v for k, v in more.items()}}, indent=2) + "\n"

    def test_keys_not_files_clash(self):
        code, out = self.launch("c1", EN + "#x.new,changelog/next.json")   # a only named the files and changed nothing
        self.assertEqual(code, 0, out)
        self.write(self.tree("a"), EN, self.messages(a_new="A"))
        code, out = self.launch("c2", EN)
        self.assertEqual(code, 0, out)
        code, out = self.launch("c3", EN + "#b.new")
        self.assertEqual(code, 0, out)
        code, out = self.launch("c4", EN + "#a.new")
        self.assertEqual(code, 2)
        self.assertIn("a already holds app/src/i18n/messages/en.json (a.new)", out)
        code, out = self.launch("c5", EN + "#*")
        self.assertEqual(code, 2)
        self.write(self.tree("b"), EN, self.messages(b_new="B"))
        self.assertEqual(json.loads(self.node("--json").stdout), [])
        self.write(self.tree("b"), EN, self.messages(a_new="B"))
        self.assertEqual(json.loads(self.node("--json").stdout), [{"file": EN, "owners": ["a", "b"], "fns": ["a.new"]}])

    def test_rebase_merges_two_trees_new_keys(self):
        for name in ("a", "b"):
            self.write(self.tree(name), EN, self.messages(**{f"{name}_new": name}))
            self.git("-C", str(self.tree(name)), "commit", "-q", "-am", name)
        self.git("merge", "-q", "--ff-only", "tw/a")
        self.script(AGENT_TREE, "m.rebaseOnto(process.argv[1]);", str(self.tree("b")))
        self.assertEqual(json.loads((self.tree("b") / EN).read_text(encoding="utf-8")),
                         {"x.old": "old", "a.new": "a", "b.new": "b"})


RS_FILE = "trainworld/sim/x.rs"
RS_BASE = """use crate::a;
pub(super) use crate::b;

pub(super) fn outer(x: u32) -> u32 {
    fn walk(n: u32) -> u32 {
        n + 1
    }
    use crate::inner;
    walk(x)
}

impl TrackApi {
    /// doc for b_fn
    pub fn b_fn(&self) -> u32 {
        1
    }

    /// doc for c_fn
    #[allow(dead_code)]
    pub fn c_fn(&self) -> u32 {
        2
    }
}
"""

TS_FILE = "trainworld/app/y.ts"
TS_BASE = """import { a } from './a';

export function topA() {
  return 1;
}

export function topB() {
  return 2;
}

export class Box {
  methodOne() {
    return 3;
  }
}
"""


class FunctionOverlap(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        self.write(self.maps, RS_FILE, RS_BASE)
        self.write(self.maps, TS_FILE, TS_BASE)
        self.write(self.maps, "trainworld/TASKS.md", "one\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")
        for name in ("a", "b"):
            self.git("worktree", "add", "-q", "-b", f"tw/{name}", str(self.tree(name)), "master")
            self.record(name).write_text("{}", encoding="utf-8")
        self.board([{"name": "a", "tree": "a"}, {"name": "b", "tree": "b"}])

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

    def node(self, *args):
        return subprocess.run(["node", str(OVERLAP), *args, "--maps", str(self.maps)], capture_output=True, text=True,
                              encoding="utf-8", creationflags=NO_WINDOW)

    def script(self, module, body, *args):
        code = f"import * as m from {json.dumps(module.as_uri())};{body}"
        p = subprocess.run(["node", "--input-type=module", "-e", code, *args], capture_output=True, text=True,
                           encoding="utf-8", creationflags=NO_WINDOW)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def launch(self, tree, files=None):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(tasks.Root(str(self.root)), SimpleNamespace(
                names=[tree], task=None, no_task="test", tree=tree, files=files, model=None, diagnosis=None))
        return code, buf.getvalue()

    def test_a_const_is_a_part_and_so_is_what_stands_above_the_first(self):
        table = RS_BASE + "\npub const TABLE: [u8; 1] = [1];\nstatic mut COUNT: u8 = 0;\n"
        self.write(self.maps, RS_FILE, table)
        self.git("commit", "-q", "-am", "tables")
        for name in ("a", "b"):
            self.git("-C", str(self.tree(name)), "merge", "-q", "--ff-only", "master")

        def parts(text):
            self.write(self.tree("a"), RS_FILE, text)
            out = self.script(OVERLAP, "console.log(JSON.stringify([...m.partsOf(process.argv[1], process.argv[2])].sort()));",
                              str(self.tree("a")), RS_FILE)
            return json.loads(out)

        self.assertEqual(parts(table.replace("[1];", "[2];")), ["TABLE"])
        self.assertEqual(parts(table.replace("u8 = 0;", "u8 = 1;")), ["COUNT"])
        self.assertEqual(parts("#![allow(unused)]\nextern crate alloc;\n" + table), ["top"])
        code, out = self.launch("c1", "sim/x.rs#TABLE")
        self.assertEqual(code, 0, out)

    def test_impl_methods_allow_disjoint_and_refuse_same_bare_or_unknown(self):
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("        1\n", "        10\n"))
        code, out = self.launch("c1", "sim/x.rs#c_fn")
        self.assertEqual(code, 0, out)
        code, out = self.launch("c2", "sim/x.rs#b_fn")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs (b_fn)", out)
        code, out = self.launch("c3", "sim/x.rs")
        self.assertEqual(code, 2)
        self.assertIn("sim/x.rs#fn1#fn2", out)
        self.assertIn("sim/x.rs#*", out)
        code, out = self.launch("c3b", "sim/x.rs#*")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs", out)
        code, out = self.launch("c4", "sim/x.rs#nope")
        self.assertEqual(code, 2)
        self.assertIn("nope", out)
        self.assertIn("no such function in master's file", out)

    def test_doc_comment_holds_following_fn_and_use_holds_only_use(self):
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("/// doc for c_fn", "/// updated doc for c_fn"))
        code, out = self.launch("c1", "sim/x.rs#c_fn")
        self.assertEqual(code, 2)
        self.assertIn("c_fn", out)

        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("pub(super) use crate::b;", "pub(super) use crate::b2;"))
        code, out = self.launch("c2", "sim/x.rs#c_fn")
        self.assertEqual(code, 0, out)
        code, out = self.launch("c3", "sim/x.rs#use")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs (use)", out)

    def test_declared_only_valid_holds_fn_and_typo_holds_whole_file(self):
        self.board([{"name": "a", "tree": "a", "files": ["sim/x.rs#c_fn"]}])
        code, out = self.launch("c1", "sim/x.rs#b_fn")
        self.assertEqual(code, 0, out)
        code, out = self.launch("c2", "sim/x.rs#c_fn")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs (c_fn)", out)

        self.board([{"name": "a", "tree": "a", "files": ["sim/x.rs#typo"]}])
        code, out = self.launch("c3", "sim/x.rs#b_fn")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs", out)

    def test_nested_4_space_helper_and_indented_use_belong_to_outer_fn(self):
        # Edit below 4-space `fn walk` inside col-0 `fn outer`: must hold `outer`, not `walk`
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("    walk(x)", "    walk(x) + 1"))
        code, out = self.launch("c1", "sim/x.rs#outer")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs (outer)", out)
        code, out = self.launch("c2", "sim/x.rs#b_fn")
        self.assertEqual(code, 0, out)

        # Edit indented `use` inside `outer`: must hold `outer`, not `use`
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("    use crate::inner;", "    use crate::inner2;"))
        code, out = self.launch("c3", "sim/x.rs#use")
        self.assertEqual(code, 0, out)
        code, out = self.launch("c4", "sim/x.rs#outer")
        self.assertEqual(code, 2)
        self.assertIn("a already holds sim/x.rs (outer)", out)

    def test_clashes_per_function_and_same_function_reports_fns(self):
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("        1\n", "        10\n"))
        self.write(self.tree("b"), RS_FILE, RS_BASE.replace("        2\n", "        20\n"))
        p = self.node("--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [])

        self.write(self.tree("b"), RS_FILE, RS_BASE.replace("        1\n", "        11\n"))
        p = self.node("--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [{"file": RS_FILE, "owners": ["a", "b"], "fns": ["b_fn"]}])
        p_txt = self.node()
        self.assertIn("clash: sim/x.rs (b_fn) changed by a and b", p_txt.stdout)

    def test_ts_top_level_function_is_part_and_class_method_is_whole_file(self):
        self.write(self.tree("a"), TS_FILE, TS_BASE.replace("return 1;", "return 10;"))
        code, out = self.launch("c1", "app/y.ts#topB")
        self.assertEqual(code, 0, out)
        code, out = self.launch("c2", "app/y.ts#topA")
        self.assertEqual(code, 2)
        self.assertIn("a already holds app/y.ts (topA)", out)
        code, out = self.launch("c3", "app/y.ts#methodOne")
        self.assertEqual(code, 2)
        self.assertIn("methodOne", out)
        self.assertIn("no such function in master's file", out)

    def test_new_function_does_not_credit_neighbours(self):
        between = RS_BASE.replace(
            "    /// doc for c_fn\n",
            "    /// doc for d_fn\n    pub fn d_fn(&self) -> u32 {\n        3\n    }\n\n    /// doc for c_fn\n",
        )
        self.write(self.tree("a"), RS_FILE, between)
        out = self.script(
            OVERLAP,
            "const p = m.partsOf(process.argv[1], process.argv[2]); console.log(JSON.stringify(p ? [...p].sort() : null));",
            str(self.tree("a")), RS_FILE,
        )
        self.assertEqual(json.loads(out), ["d_fn"])

        appended = RS_BASE + "\nfn helper() -> u32 {\n    4\n}\n"
        self.write(self.tree("a"), RS_FILE, appended)
        out = self.script(
            OVERLAP,
            "const p = m.partsOf(process.argv[1], process.argv[2]); console.log(JSON.stringify(p ? [...p].sort() : null));",
            str(self.tree("a")), RS_FILE,
        )
        self.assertEqual(json.loads(out), ["helper"])

    def test_unplanned_reports_undeclared_files_and_functions_and_skips_docs_and_undeclared_trees(self):
        self.board([{"name": "a", "tree": "a", "files": ["sim/x.rs#b_fn"]}, {"name": "b", "tree": "b"}])
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("        1\n", "        10\n"))
        self.write(self.tree("a"), "trainworld/notes/T-9.md", "note\n")
        self.write(self.tree("b"), TS_FILE, TS_BASE.replace("return 1;", "return 10;"))
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [])

        # Editing c_fn too reports only c_fn; #* covers the whole file.
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("        1\n", "        10\n").replace("        2\n", "        20\n"))
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [{"tree": "a", "file": RS_FILE, "fns": ["c_fn"]}])

        self.board([{"name": "a", "tree": "a", "files": ["sim/x.rs#*"]}, {"name": "b", "tree": "b"}])
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [])

        # Undeclared file with a function edit reports its fns; undeclared file with only an import edit still reports {tree, file}.
        self.write(self.tree("a"), TS_FILE, TS_BASE.replace("return 1;", "return 10;"))
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [{"tree": "a", "file": TS_FILE, "fns": ["topA"]}])

        self.write(self.tree("a"), TS_FILE, TS_BASE.replace("import { a } from './a';", "import { a, b } from './a';"))
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [{"tree": "a", "file": TS_FILE}])

    def test_unplanned_skips_undeclared_trees(self):
        self.write(self.tree("a"), RS_FILE, RS_BASE.replace("        1\n", "        10\n"))
        self.write(self.tree("a"), TS_FILE, TS_BASE.replace("import { a } from './a';", "import { a, b } from './a';"))
        self.write(self.tree("b"), TS_FILE, TS_BASE.replace("return 1;", "return 10;"))
        for a_row, b_row in (
            ({"name": "a", "tree": "a"}, {"name": "b", "tree": "b", "files": []}),
            ({"name": "a", "tree": "a", "files": None}, {"name": "b", "tree": "b", "files": ["   "]}),
        ):
            self.board([a_row, b_row])
            p = self.node("unplanned")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout), [])

    def test_unplanned_skips_test_files(self):
        self.board([{"name": "a", "tree": "a", "files": ["sim/x.rs#b_fn"]}])
        for rel in (
            "trainworld/sim/x_tests.rs",
            "trainworld/sim/tests.rs",
            "trainworld/sim/tests/route_tests.rs",
            "trainworld/app/y.test.ts",
            "trainworld/checks/x.test.mjs",
            "trainworld/tools/test_foo.py",
            "trainworld/checks/t4153-net.mjs",
        ):
            self.write(self.tree("a"), rel, "// test\n")
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [])
        # A real non-test file in the same declared tree is still reported.
        self.write(self.tree("a"), TS_FILE, TS_BASE.replace("return 1;", "return 10;"))
        p = self.node("unplanned")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [{"tree": "a", "file": TS_FILE, "fns": ["topA"]}])


if __name__ == "__main__":
    unittest.main()
