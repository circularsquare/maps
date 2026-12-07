"""A test's own maps folder (T-5713, T-5715): a fresh temp folder that tools/twpaths.py hands out as the maps root to
every tool, in this process and every child.

    self.root = testroot.make(self)      in setUp: <temp>/trainworld, removed at the test's cleanup

The root is never put back: a test that forgets make() after one that used it writes in a dead temp folder, and a test
process that never called it is refused the real tree (twpaths.Refused). The write guard (twpaths.guard) refuses any
test process a delete or write outside the temp folder, whatever path a tool hands it.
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
import rebuildq  # noqa: E402,F401  (puts pipeline/ and the maps root on the path)


def make(test):
    base = Path(os.path.realpath(tempfile.mkdtemp(prefix="tw-test-")))
    test.addCleanup(shutil.rmtree, base, True)
    tw = base / "trainworld"
    (tw / "notes").mkdir(parents=True)
    twpaths.mark_test(base)
    return tw
