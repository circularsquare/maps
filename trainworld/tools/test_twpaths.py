"""The write guard (twpaths.guard, T-5727): a child Python loads this tree's twpaths as the venv's .pth does, then tries
deletes and writes. Everything is under one temp folder; the child's own temp folder is a part of it, so "outside" is
still in temp.

The children run with -S, so the venv's installed .pth (the main tree's copy) stays out and this tree's copy is the
one tested.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_twpaths.py
"""
import _winapi
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twpaths  # noqa: E402

TWPATHS = Path(__file__).resolve().parent / "twpaths.py"
CHILD = """
import json, os, shutil, sys
exec(sys.argv[1]); exec(sys.argv[1])   # the .pth line, twice as site.py may run it
ops = {"write": lambda p: open(p, "w").close(), "append": lambda p: open(p, "a").close(), "unlink": os.remove,
       "rmdir": os.rmdir, "rmtree": lambda p: shutil.rmtree(p, ignore_errors=True),
       "rename": lambda p: os.replace(p, p + ".moved"), "into": lambda p: os.replace(sys.argv[3], p),
       "forget": lambda p: [os.environ.pop(k, None) for k in ("TW_WORKER_RUN", "TW_WORKER_TREE")],
       "devnull": lambda p: os.close(os.open(os.devnull, os.O_RDWR)), "truncate": lambda p: os.truncate(p, 0),
       "link": lambda p: os.link(sys.argv[3], p)}
out = []
for op, p in json.loads(sys.argv[2]):
    try:
        ops[op](p)
        out.append("ok")
    except PermissionError as e:
        out.append("refused" if "T-5727" in str(e) else "error")
print(json.dumps(out))
"""
# Each call in a thread given 20 s: a hook that re-enters tempfile or a lock the call holds hangs it for good. The
# first call is the process's first write-open (gettempdir's probe), the one that hung under the 17:36 guard.
HANG_CHILD = """
import json, os, shutil, subprocess, sys, tempfile, threading
exec(sys.argv[1]); exec(sys.argv[1])
def rmtree():
    d = tempfile.mkdtemp()
    open(os.path.join(d, "f.txt"), "w").close()
    shutil.rmtree(d)
def named():
    with tempfile.NamedTemporaryFile() as f:
        f.write(b"x")
def child():   # a guarded grandchild doing its own first tempfile call
    subprocess.run([sys.executable, "-S", "-c", sys.argv[1] + "; import tempfile; tempfile.mkdtemp()"], check=True,
                   timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
out = []
for name, call in (("mkdtemp", tempfile.mkdtemp), ("named", named), ("rmtree", rmtree), ("subprocess", child)):
    got = []
    def run():
        try:
            call()
            got.append("ok")
        except Exception as e:
            got.append(repr(e))
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(20)
    out.append(got[0] if got else "hung")
    if not got:
        break
print(json.dumps(out), flush=True)
os._exit(0)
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
        clean.update(TMPDIR=str(self.base / "temp"), TEMP=str(self.base / "temp"), TMP=str(self.base / "temp"), **env)
        r = subprocess.run([sys.executable, "-I", "-S", "-c", CHILD, twpaths.pth_line(TWPATHS), json.dumps([[o, str(self.base / p)] for o, p in ops]),
                            str(self.base / "temp" / "src.txt")], env=clean, capture_output=True, text=True,
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_worker_can_write_wasm_locks_only_under_store_in_snap_target(self):
        with mock.patch.dict(os.environ, TW_WORKER_RUN="worker", TW_WORKER_TREE=str(self.base / "tree")), \
                mock.patch.object(twpaths, "_tempdir", return_value=self.base / "temp"), \
                mock.patch.object(twpaths, "maps", return_value=self.base), mock.patch.object(twpaths, "in_test", return_value=False):
            os.environ.pop(twpaths.OVERRIDE, None)
            roots = twpaths.writable()
            store = twpaths.wasm_store()
            self.assertIsNone(twpaths.refusal("open", (store / "index.lock", "w", os.O_WRONLY), roots))
            self.assertTrue(twpaths.refusal("open", (store.parent / "index.lock", "w", os.O_WRONLY), roots))

    def test_safe_output_escapes_unencodable_log_text(self):
        buf = io.BytesIO()
        with io.TextIOWrapper(buf, encoding="cp1252") as stream:
            twpaths.safe_output(stream)
            stream.write("\U0001f680")
            stream.flush()
            self.assertEqual(buf.getvalue(), b"\\U0001f680")

    def test_a_worker_run_changes_only_its_tree_and_temp(self):
        (self.base / "temp" / "src.txt").write_text("x", encoding="utf-8")
        got = self.run_child([("write", "tree/a.txt"), ("append", "temp/b.txt"), ("write", "outside/c.txt"),
                              ("write", "tree/link/d.txt"), ("rmtree", "outside"), ("unlink", "outside/keep.txt"),
                              ("rename", "tree/own.txt"), ("into", "outside/e.txt"), ("rmdir", "tree/link"), ("devnull", "")],
                             TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["ok", "ok", "refused", "refused", "refused", "refused", "ok", "refused", "ok", "ok"])
        self.assertTrue((self.base / "outside" / "keep.txt").exists())   # removing the link left its target alone
        self.assertEqual(sorted(p.name for p in (self.base / "outside").iterdir()), ["keep.txt"])
        got = self.run_child([("truncate", "outside/keep.txt"), ("truncate", "tree/a.txt"), ("link", "outside/f.txt"),
                              ("link", "tree/f.txt")], TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["refused", "ok", "refused", "ok"])
        self.assertEqual((self.base / "outside" / "keep.txt").read_text(encoding="utf-8"), "x")

    def test_a_worker_run_writes_only_agent_cargos_files_in_its_git_dir(self):
        git = self.base / "gitdir"
        git.mkdir()
        (self.base / "tree" / ".git").write_text(f"gitdir: {git}\n", encoding="utf-8")
        got = self.run_child([("write", "gitdir/tw-sim-tested"), ("write", "gitdir/tw-test-record.jsonl"),
                              ("write", "gitdir/config.worktree"), ("write", "gitdir/index")],
                             TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["ok", "ok", "refused", "refused"])

    def test_worker_hook_can_replace_the_delivery_count(self):
        got = self.run_child([("write", "outside/delivered.json.tmp"), ("write", "outside/delivered.json"),
                              ("write", "outside/delivered.json.lock"), ("write", "outside/state.json")],
                             TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"),
                             TW_WORKER_DELIVERED=str(self.base / "outside" / "delivered.json"))
        self.assertEqual(got, ["ok", "ok", "ok", "refused"])

    def test_a_worker_run_writes_its_question_file(self):
        got = self.run_child([("write", "outside/question.json"), ("write", "outside/question.json.tmp"),
                              ("write", "outside/reply.json")],
                             TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"),
                             TW_WORKER_QUESTION=str(self.base / "outside" / "question.json"))
        self.assertEqual(got, ["ok", "ok", "refused"])

    def test_python_m_unittest_is_a_test_and_importing_unittest_is_not(self):
        probe = ("import sys, unittest\nsys.path.insert(0, %r)\nimport twpaths\n"
                 "class T(unittest.TestCase):\n    def test(self): print('IN_TEST', twpaths.in_test())\n"
                 "if __name__ == '__main__': print('IN_TEST', twpaths.in_test())\n") % str(TWPATHS.parent)
        (self.base / "temp" / "probe_mod.py").write_text(probe, encoding="utf-8")
        clean = {k: v for k, v in os.environ.items() if not k.startswith("TW_")}
        for args, want in ((["-m", "unittest", "discover", "-s", str(self.base / "temp"), "-p", "probe_*.py"], "IN_TEST True"),
                           ([str(self.base / "temp" / "probe_mod.py")], "IN_TEST False")):
            r = subprocess.run([sys.executable, "-I", "-S", *args], env=clean, capture_output=True, text=True, timeout=60,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertIn(want, r.stdout, r.stderr)

    def test_scratch_and_planning_scripts_start_idle(self):
        site = self.base / "site"
        site.mkdir()
        # sitecustomize loads after the venv's .pth, whose guard is the main tree's copy
        (site / "sitecustomize.py").write_text(f"import sys\nsys.tw_write_guard = False\n{twpaths.pth_line(TWPATHS)}\n", encoding="utf-8")
        clean = {k: v for k, v in os.environ.items() if not k.startswith("TW_")}
        ask = "import ctypes\nprint(ctypes.windll.kernel32.GetPriorityClass(ctypes.c_void_p(-1)))\n"
        for folder, idle, body in (("artifacts/trainworld/scratch/t1", True, ask), ("trainworld/notes/T-1", True, ask),
                                   ("trainworld/tools", False, ask), ("artifacts/trainworld/scratch/broken", False, "print(0)\n")):
            script = self.base / folder / "probe.py"
            script.parent.mkdir(parents=True)
            script.write_text(body, encoding="utf-8")
            if body != ask:   # the script's folder comes first on sys.path; the hook's failed import must not stop the script
                (script.parent / "ctypes.py").write_text("raise RuntimeError('broken')\n", encoding="utf-8")
            r = subprocess.run([sys.executable, str(script)], env={**clean, "PYTHONPATH": str(site)}, capture_output=True, text=True,
                               timeout=60, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.NORMAL_PRIORITY_CLASS)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(int(r.stdout) == subprocess.IDLE_PRIORITY_CLASS, idle, folder)

    def test_a_worker_run_stays_one(self):
        got = self.run_child([("write", "tree/a.txt"), ("forget", ""), ("write", "outside/a.txt")],
                             TW_WORKER_RUN="run-a", TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["ok", "ok", "refused"])

    def test_a_test_process_changes_only_temp(self):
        got = self.run_child([("write", "temp/a.txt"), ("write", "tree/b.txt"), ("rmtree", "tree")],
                             TW_TEST_ROOT=str(self.base / "temp"), TW_WORKER_TREE=str(self.base / "tree"))
        self.assertEqual(got, ["ok", "refused", "refused"])
        self.assertTrue((self.base / "tree" / "own.txt").exists())

    def test_other_runs_are_untouched(self):
        self.assertEqual(self.run_child([("write", "outside/a.txt"), ("unlink", "outside/a.txt")]), ["ok", "ok"])

    def test_tempfile_and_subprocess_never_hang(self):
        runs = {"normal": {}, "worker": {"TW_WORKER_RUN": "run-a", "TW_WORKER_TREE": str(self.base / "tree")},
                "test": {"TW_TEST_ROOT": str(self.base / "temp")}}
        for name, env in runs.items():
            with self.subTest(name):
                clean = {k: v for k, v in os.environ.items() if not k.startswith("TW_")}
                clean.update(TMPDIR=str(self.base / "temp"), TEMP=str(self.base / "temp"), TMP=str(self.base / "temp"), **env)
                r = subprocess.run([sys.executable, "-I", "-S", "-c", HANG_CHILD, twpaths.pth_line(TWPATHS)], env=clean,
                                   capture_output=True, text=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(json.loads(r.stdout), ["ok"] * 4, r.stderr)


if __name__ == "__main__":
    unittest.main()
