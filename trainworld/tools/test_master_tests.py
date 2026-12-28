"""T-7780: nothing is built or released from a commit whose sim/ has not passed the full Rust tests.

    venv/Scripts/python.exe -m unittest trainworld/tools/test_master_tests.py
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS), str(TOOLS / "ops")]
import inbox  # noqa: E402
import master_tests  # noqa: E402
import testroot  # noqa: E402
import snap8800  # noqa: E402


class MasterTests(unittest.TestCase):
    def setUp(self):
        self.maps = testroot.make(self).parent
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("TW_WORKER_RUN", None)
        for p in (mock.patch.object(master_tests.twpaths, "_WORKER_RUN", ""), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.sent = mock.patch.object(inbox, "send", autospec=True).start()
        self.addCleanup(mock.patch.stopall)
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.name", "t")
        self.git("config", "user.email", "t@example.org")
        self.first = self.land("one")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.maps), *args], check=True, capture_output=True, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()

    def land(self, text):
        f = self.maps / "trainworld" / "sim" / "lib.rs"
        f.parent.mkdir(exist_ok=True)
        f.write_text(text, encoding="utf-8")
        self.git("add", "trainworld/sim")
        self.git("commit", "-qm", text)
        return self.git("rev-parse", "HEAD:trainworld/sim")

    def state(self):
        return master_tests.status()["state"]

    def test_a_result_belongs_to_its_sim_wherever_master_is(self):
        self.assertEqual(self.state(), "untested")
        master_tests.record(self.first)
        self.assertEqual(self.state(), "green")
        master_tests.record(self.first, ["track::flaky"])
        self.assertEqual(self.state(), "green", "a failed rerun doesn't undo a pass")
        second = self.land("two")
        self.assertEqual(self.state(), "untested")
        master_tests.record("another sim", ["track::b"])   # a run a newer landing overtook
        self.sent.assert_not_called()
        master_tests.record(second, ["track::a"])
        self.assertEqual(self.state(), "red")
        text = self.sent.call_args.args[0]
        self.assertRegex(text, r"since the last pass: \w+ two\. ")
        self.land("one")
        self.assertEqual(self.state(), "green", "a revert to the sim/ that passed")
        self.land("three")
        self.assertEqual(self.state(), "untested", "the reverted failure doesn't come back")

    def test_a_run_before_the_landing_counts_after_it(self):
        self.git("checkout", "-qb", "tree")
        master_tests.record(self.land("two"))
        self.assertEqual(self.state(), "untested")
        self.git("checkout", "-q", "master")
        self.git("merge", "-q", "--ff-only", "tree")
        self.assertEqual(self.state(), "green")
        self.assertIsNone(master_tests.refusal("tree", self.maps))

    def test_a_record_that_cannot_be_read_refuses_and_is_kept(self):
        master_tests.record(self.first)
        for problem in (PermissionError("in use"), ValueError("half a file")):
            with mock.patch.object(master_tests.shared_lock, "read_json", side_effect=problem):
                self.assertEqual(self.state(), "unknown")
                self.assertIsNotNone(master_tests.refusal("master", self.maps))
                with self.assertRaises(type(problem)):
                    master_tests.record("another sim")
        self.assertEqual(self.state(), "green")

    def test_a_worker_records_nothing(self):
        with mock.patch.object(master_tests.twpaths, "worker_run", return_value="run-a"):
            master_tests.record(self.first)
        self.assertEqual(self.state(), "untested")

    def test_only_a_success_on_github_on_the_same_sim_and_workflow_counts(self):
        workflow = self.maps / ".github" / "workflows" / master_tests.WORKFLOW

        def commit(text):
            workflow.parent.mkdir(parents=True, exist_ok=True)
            workflow.write_text(text, encoding="utf-8")
            self.git("add", ".github")
            self.git("commit", "-qm", text)
            return self.git("rev-parse", "HEAD")

        self.git("checkout", "-qb", "weak")
        weak = commit("no tests")
        self.git("checkout", "-q", "master")
        same = commit("all tests")
        self.land("two")
        other = self.git("rev-parse", "HEAD")
        self.land("one")

        def run(sha=same, status="completed", conclusion="success"):
            return dict(headSha=sha, status=status, conclusion=conclusion, url="https://github.example/run")

        going = run(status="in_progress", conclusion="")
        with mock.patch.object(master_tests, "_gh") as gh, mock.patch.object(master_tests.time, "sleep") as sleep, \
                mock.patch.object(master_tests, "GITHUB_WAIT_MIN", 3):
            for runs in ([], [run(other)], [run(weak)], [run("0" * 40)], [run(conclusion="failure")], [run(conclusion="cancelled")],
                         [going], [run(status="in_progress")], ["odd"]):
                with self.subTest(runs=runs):
                    gh.side_effect = lambda *_: json.dumps(runs)
                    self.assertFalse(master_tests.from_github(self.first))
                    self.assertEqual(self.state(), "untested")
            for problem in (OSError("no gh"), subprocess.CalledProcessError(1, "gh"), subprocess.TimeoutExpired("gh", 60)):
                gh.side_effect = problem
                self.assertFalse(master_tests.from_github(self.first))
            gh.side_effect = ["half an ans"]
            self.assertFalse(master_tests.from_github(self.first))
            self.assertEqual(self.state(), "untested")

            sleep.reset_mock()
            gh.side_effect = [json.dumps(r) for r in ([], [going], [going], [run(conclusion="failure"), run()])]
            self.assertTrue(master_tests.from_github(self.first))
            self.assertEqual(sleep.call_count, 3)
        self.assertEqual(self.state(), "green")

    def test_builds_need_a_passing_run(self):
        with mock.patch.object(snap8800, "MAPS", self.maps), mock.patch.object(snap8800.win_pin, "pin_self"), \
                mock.patch.object(snap8800.rebuildq, "run_owns_packs", side_effect=AssertionError("went on to build")):
            self.assertEqual(snap8800.main(["master"]), 1)
            master_tests.record(self.first, ["track::a"])
            self.assertIn("track::a", master_tests.refusal("master", self.maps))
            self.assertEqual(snap8800.main(["master"]), 1)
            master_tests.record(self.first)
            with self.assertRaisesRegex(AssertionError, "went on to build"):
                snap8800.main(["master"])


if __name__ == "__main__":
    unittest.main()
