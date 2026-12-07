"""A test's own maps folder (T-5713): a fresh temp folder that every path of the queue tools points into, so a test can
never write the main tree, data/ (from a tree, a link to the shared data) or the cores ledger.

    self.root = testroot.make(self)      in setUp: <temp>/trainworld, removed at the test's cleanup

A tool that keeps paths in module globals names them in ROOT_PATHS and takes them all from set_root(root). make() calls
each, then refuses, before the test runs, any such path that is not inside the temp folder. The paths are never put
back: a test that forgets make() after one that used it writes in a dead temp folder, not the main tree.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

_TW = Path(os.path.abspath(__file__)).parents[1]
for _d in (_TW / "tools", _TW / "board"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import rebuildq  # noqa: E402  (also puts pipeline/ and the maps root on the path)
import watch  # noqa: E402
import cores  # noqa: E402
import shared_lock  # noqa: E402

ROOTED = (rebuildq, watch)   # stalled.py reads every path through rebuildq; tasks.py takes its root per call


def inside(path, base):
    p, b = os.path.realpath(path), os.path.realpath(base)
    return os.path.normcase(os.path.commonpath([p, b])) == os.path.normcase(b)


def make(test):
    base = Path(os.path.realpath(tempfile.mkdtemp(prefix="tw-test-")))
    test.addCleanup(shutil.rmtree, base, True)
    tw = base / "trainworld"
    (tw / "notes").mkdir(parents=True)
    for m in ROOTED:
        m.set_root(tw)
    cores.LEDGER, cores.WAITING = base / "cores.json", base / "cores-waiting.json"
    os.environ["CORES_LEDGER"] = str(cores.LEDGER)     # a cores.py the test starts
    shared_lock.LOCKS = shared_lock._dir(tw)            # a lock taken without a root
    paths = {f"{m.__name__}.{n}": getattr(m, n) for m in ROOTED for n in m.ROOT_PATHS}
    paths.update({"cores.LEDGER": cores.LEDGER, "cores.WAITING": cores.WAITING, "shared_lock.LOCKS": shared_lock.LOCKS,
                  "env CORES_LEDGER": os.environ["CORES_LEDGER"]})
    outside = [f"{k} = {p}" for k, p in paths.items() if not inside(p, base)]
    if outside:
        raise RuntimeError(f"test paths outside {base}, nothing ran: " + "; ".join(outside))
    return tw
