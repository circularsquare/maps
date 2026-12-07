"""A test's own maps folder (T-5713, T-5715): a fresh temp folder that tools/twpaths.py hands out as the maps root to
every tool, in this process and every child, so a test can never write the main tree, data/ or the cores ledger.

    self.root = testroot.make(self)      in setUp: <temp>/trainworld, removed at the test's cleanup

The root is never put back: a test that forgets make() after one that used it writes in a dead temp folder, and a test
process that never called it is refused the real tree (twpaths.Refused).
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

import twpaths  # noqa: E402
import rebuildq  # noqa: E402  (also puts pipeline/ and the maps root on the path)
import watch  # noqa: E402
import cores  # noqa: E402
import shared_lock  # noqa: E402


def inside(path, base):
    p, b = os.path.realpath(path), os.path.realpath(base)
    return os.path.normcase(os.path.commonpath([p, b])) == os.path.normcase(b)


def make(test):
    base = Path(os.path.realpath(tempfile.mkdtemp(prefix="tw-test-")))
    test.addCleanup(shutil.rmtree, base, True)
    tw = base / "trainworld"
    (tw / "notes").mkdir(parents=True)
    twpaths.mark_test(base)
    os.environ.pop("CORES_LEDGER", None)
    shared_lock.LOCKS = shared_lock._dir(tw)            # a lock taken without a root
    paths = {f"rebuildq.{n}": getattr(rebuildq, n) for n in rebuildq.ROOT_PATHS}
    paths.update({"watch.TW": watch.tw(), "cores ledger": cores.ledger_path(), "shared_lock.LOCKS": shared_lock.LOCKS})
    outside = [f"{k} = {p}" for k, p in paths.items() if not inside(p, base)]
    if outside:
        raise RuntimeError(f"test paths outside {base}, nothing ran: " + "; ".join(outside))
    return tw
