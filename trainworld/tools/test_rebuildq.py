"""The rebuild queue's backup pruning (a clean job drops its backup, the newest 2 stay), and the rules that stalled
Spain's jobs (T-5708): the disk reserve, a task still taking, a run fault.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_rebuildq.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testroot  # noqa: E402
from testroot import rebuildq  # noqa: E402


def make_backup(task, age):
    d = rebuildq.WORK / f"pre-{task.replace('-', '')}"
    (d / "packs").mkdir(parents=True)
    t = 1_700_000_000 + age
    os.utime(d, (t, t))
    return d


class PruneBackup(unittest.TestCase):
    def setUp(self):
        testroot.make(self)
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


class Rules(unittest.TestCase):
    """T-5708: the rules that stalled Spain's queue jobs."""

    def setUp(self):
        from unittest import mock
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True)
        for name, val in (("load_waiting", []), ("load", (16, [])), ("prune", ([], []))):
            p = mock.patch.object(rebuildq.ledger, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(rebuildq.ledger, "claimed", return_value=0)
        p.start()
        self.addCleanup(p.stop)

    def free(self, gb):
        from unittest import mock
        import collections
        usage = collections.namedtuple("usage", "total used free")
        return mock.patch.object(rebuildq.shutil, "disk_usage", return_value=usage(0, 0, gb * 1e9))

    def test_disk_reserve_only_for_pack_writers(self):
        rows = []
        with self.free(30):
            self.assertIsNone(rebuildq.why_not({"id": "c", "cores": 1, "writes": ["registry"]}, rows))
            self.assertIn("60 stay free", rebuildq.why_not({"id": "p", "cores": 1, "writes": ["packs"]}, rows))
        with self.free(6):
            self.assertIn("5 stay free", rebuildq.why_not({"id": "c", "cores": 1, "need_gb": 2}, rows))

    def test_job_of_a_task_taking_waits(self):
        (self.root / "TASKS.md").write_text(
            "- T-7 [P1] {L:x} Ferries (taking, 2026-12-07, agent ferries)\n- T-8 [P1] {L:x} Done code\n", encoding="utf-8")
        taken = rebuildq.taken_tasks()
        self.assertEqual(rebuildq.job_status({"id": "a", "task": "T-7"}, {"jobs": {}}, taken)[0], "blocked")
        self.assertEqual(rebuildq.job_status({"id": "b", "task": "T-8"}, {"jobs": {}}, taken)[0], "ready")

    def run_job(self, printed, rc):
        import subprocess
        from unittest import mock

        def fake_run(args, **kw):
            if str(rebuildq.CORES) in map(str, args):
                return subprocess.CompletedProcess(args, 0, stdout="1\n", stderr="")
            kw["stdout"].write(printed + "\n")
            return subprocess.CompletedProcess(args, rc)
        job = {"id": "j", "task": "T-1", "what": "x", "cmd": ["{py}", "x.py"], "cores": 1}
        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.object(rebuildq, "load_queue", return_value=[job]), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            said = rebuildq.exec_job("j")
        return said, rebuildq.job_status(job, rebuildq.load_state())

    def test_run_fault_stops_queue_job_stays_ready(self):
        said, (status, _) = self.run_job("RUN FAULT, the run stops (no row parked for it): sim/ did not compile", 2)
        self.assertIn("faulted", said)
        self.assertEqual(status, "ready")
        self.assertIn("RUN FAULT", rebuildq.STOP.read_text(encoding="utf-8"))
        self.assertIn("RUN FAULT", rebuildq.why_not({"id": "k", "cores": 1}, []))

    def test_own_failure_fails_and_queue_goes_on(self):
        said, (status, _) = self.run_job("Traceback: KeyError 'x'", 1)
        self.assertEqual(status, "failed")
        self.assertFalse(rebuildq.STOP.exists())


class RealTreeRefused(unittest.TestCase):
    """T-5715: no path into the real main tree while a test or a worker run is going."""

    def test_test_without_its_root_is_refused(self):
        from unittest import mock
        import twpaths
        with mock.patch.dict(os.environ, {twpaths.OVERRIDE: ""}):
            for name in rebuildq.ROOT_PATHS:
                with self.assertRaises(twpaths.Refused):
                    getattr(rebuildq, name)

    def test_worker_run_gets_the_ledger_not_the_main_tree(self):
        from unittest import mock
        import twpaths
        with mock.patch.dict(os.environ, {twpaths.OVERRIDE: "", "TW_WORKER_RUN": "run-a"}), \
                mock.patch.object(twpaths, "in_test", return_value=False):
            self.assertTrue((twpaths.maps() / ".git").exists())
            for fn in (twpaths.main, twpaths.data):
                with self.assertRaises(twpaths.Refused):
                    fn()


if __name__ == "__main__":
    unittest.main()
