"""The rebuild queue's backup pruning: a clean job drops its backup, the newest 2 stay.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_rebuildq.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent

_root = tempfile.mkdtemp(prefix="rq-test-")
os.environ["REBUILDQ_ROOT"] = _root
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import rebuildq  # noqa: E402


def make_backup(task, age):
    d = rebuildq.WORK / f"pre-{task.replace('-', '')}"
    (d / "packs").mkdir(parents=True)
    t = 1_700_000_000 + age
    os.utime(d, (t, t))
    return d


class PruneBackup(unittest.TestCase):
    def setUp(self):
        import shutil
        shutil.rmtree(rebuildq.WORK, ignore_errors=True)
        rebuildq.WORK.mkdir(parents=True)

    def job(self, jid, task):
        return {"id": jid, "task": task}

    def test_deletes_old_backup_keeps_newest_two(self):
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        j = self.job("a", "T-1")
        what = rebuildq.prune_backup(j, [j], {"jobs": {}})
        self.assertIn("deleted", what)
        self.assertFalse(old.exists())
        self.assertEqual(len(list(rebuildq.WORK.glob("pre-*"))), 2)

    def test_newest_two_stay(self):
        make_backup("T-1", 1)
        d = make_backup("T-2", 2)
        j = self.job("b", "T-2")
        self.assertIn("kept", rebuildq.prune_backup(j, [j], {"jobs": {}}))
        self.assertTrue(d.exists())

    def test_other_job_of_task_not_ended_keeps_it(self):
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        a, b = self.job("a", "T-1"), self.job("b", "T-1")
        what = rebuildq.prune_backup(a, [a, b], {"jobs": {"b": {"status": "running"}}})
        self.assertIn("not ended", what)
        self.assertTrue(old.exists())

    def test_no_backup_no_action(self):
        j = self.job("c", "T-9")
        self.assertIsNone(rebuildq.prune_backup(j, [j], {"jobs": {}}))


if __name__ == "__main__":
    unittest.main()
