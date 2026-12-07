"""The write guard (twpaths.guard, T-5727): a child Python loads this tree's twpaths as the venv's .pth does, then tries
deletes and writes. Everything is under one temp folder; the child's own temp folder is a part of it, so "outside" is
still in temp.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_twpaths.py
"""
import _winapi
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twpaths  # noqa: E402

TWPATHS = Path(__file__).resolve().parent / "twpaths.py"
CHILD = """
import json, os, shutil, sys
exec(sys.argv[1]); exec(sys.argv[1])   # the .pth line, twice as site.py may run it
ops = {"write": lambda p: open(p, "w").close(), "append": lambda p: open(p, "a").close(), "unlink": os.remove,
       "rmdir": os.rmdir, "rmtree": lambda p: shutil.rmtree(p, ignore_errors=True),
       "rename": lambda p: os.replace(p, p + ".moved"), "into": lambda p: os.replace(sys.argv[3], p)}
out = []
for op, p in json.loads(sys.argv[2]):
    try:
        ops[op](p)
        out.append("ok")
    except PermissionError as e:
        out.append("refused" if "T-5727" in str(e) else "error")
print(json.dumps(out))
"""


class WriteGuard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(os.path.realpath(tmp.name))
        for d in ("temp", "tree", "outside"):
            (self.base / d).mkdir()
        (self.base / "outside" / "keep.txt").write_text("x", encoding="utf-8")
        (self.base / "tree" / "own.txt").write_text("x", encoding="utf-8")
        _winapi.CreateJunction(str(self.base / "outside"), str(self.base / "tree" / "link"))

    def run_child(self, ops, **env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("TW_")}
        clean.update(TEMP=str(self.base / "temp"), TMP=str(self.base / "temp"), **env)
        r = subprocess.run([sys.executable, "-I", "-c", CHILD, twpaths.pth_line(TWPATHS), json.dumps([[o, str(self.base / p)] for o, p in ops]),
                            str(self.base / "temp" / "src.txt")], env=clean, capture_output=True, text=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_a_worker_run_changes_only_its_tree_and_temp(self):
        (self.base / "temp" / "src.txt").write_text("x", encoding="utf-8")
        got = self.run_child([("write", "tree/a.txt"), ("append", "temp/b.txt"), ("write", "outside/c.txt"),
                              ("write", "tree/link/d.txt"), ("rmtree", "outside"), ("unlink", "outside/keep.txt"),
                              ("rename", "tree/own.txt"), ("into", "outside/e.txt"), ("rmdir", "tree/link")],
                             TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["ok", "ok", "refused", "refused", "refused", "refused", "ok", "refused", "ok"])
        self.assertTrue((self.base / "outside" / "keep.txt").exists())   # removing the link left its target alone
        self.assertEqual(sorted(p.name for p in (self.base / "outside").iterdir()), ["keep.txt"])

    def test_a_test_process_changes_only_temp(self):
        got = self.run_child([("write", "temp/a.txt"), ("write", "tree/b.txt"), ("rmtree", "tree")],
                             TW_TEST_ROOT=str(self.base / "temp"), TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["ok", "refused", "refused"])
        self.assertTrue((self.base / "tree" / "own.txt").exists())

    def test_other_runs_are_untouched(self):
        self.assertEqual(self.run_child([("write", "outside/a.txt"), ("unlink", "outside/a.txt")]), ["ok", "ok"])


if __name__ == "__main__":
    unittest.main()
