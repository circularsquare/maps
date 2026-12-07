"""Where the shared folders are (T-5715). Every tool asks here at the moment of use and keeps no answer in a module
global, so a test's own root reaches every tool whatever imported it first.

    twpaths.maps()   the main checkout's maps root, also from a worktree or .tw-snap: cores.json, venv, artifacts, trees
    twpaths.main()   maps()/trainworld, the main tree: TASKS.md, notes/, the queue, the board
    twpaths.data()   main()/data, the shared data folder
    twpaths.tree()   the trainworld/ of the checkout this file is in (a worker's own tree)

One override: TW_TEST_ROOT=<a maps-shaped folder> stands in for the maps root, in child processes too (testroot.make()
sets it). Without it, Refused is raised instead of handing out the real tree
  - while a test runs (testroot.make() was called, or the process is a unittest or pytest run): every path;
  - in a worker run (TW_WORKER_RUN, set by the runners): main() and data(). A worker's tools use its own tree; the
    ledger, venv and artifacts under maps() are shared by design.
Standard library only (cores.py imports it).
"""
import os
import sys
from pathlib import Path

OVERRIDE = "TW_TEST_ROOT"
_TESTING = False   # testroot.make() was called in this process: never the real tree again, even if the env var goes


class Refused(RuntimeError):
    pass


def _real_tree():
    return Path(os.path.abspath(__file__)).parents[1]


def _real_maps():
    tree = _real_tree().parent
    try:   # a worktree's .git is a file: "gitdir: <maps>/.git/worktrees/<name>"
        line = next(l for l in (tree / ".git").read_text(encoding="utf-8").splitlines() if l.startswith("gitdir:"))
        return Path(os.path.abspath(line[7:].strip())).parents[2]
    except (OSError, StopIteration):
        return tree


def in_test():
    argv0 = os.path.basename(sys.argv[0] if sys.argv else "")
    return _TESTING or "pytest" in sys.modules or argv0.startswith("test_") or "unittest" in argv0


def mark_test(root):
    """testroot.make(): root (a maps-shaped folder) stands in for the maps root here and in every child process."""
    global _TESTING
    _TESTING = True
    os.environ[OVERRIDE] = str(Path(os.path.abspath(root)))


def _over(what):
    over = os.environ.get(OVERRIDE)
    if over:
        return Path(os.path.abspath(over))
    if in_test():
        raise Refused(f"a test asked for the real {what}: call testroot.make(self) in its setUp")
    return None


def _root(what, worker_ok):
    over = _over(what)
    if over:
        return over
    if not worker_ok and os.environ.get("TW_WORKER_RUN"):
        raise Refused(f"a worker run asked for the main tree's {what}: a worker's tools use its own tree")
    return _real_maps()


def maps():
    return _root("maps root", worker_ok=True)


def main():
    return _root("trainworld folder", worker_ok=False) / "trainworld"


def data():
    return _root("data folder", worker_ok=False) / "trainworld" / "data"


def tree():
    over = _over("tree")
    return over / "trainworld" if over else _real_tree()


def is_main(path):
    """True when path is the real main tree's trainworld/ (refuses nothing: a comparison hands out no path)."""
    return os.path.normcase(os.path.abspath(path)) == os.path.normcase(str(_real_maps() / "trainworld"))
