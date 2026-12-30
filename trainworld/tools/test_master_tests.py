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

    def cloud_branch(self):
        workflow = self.maps / master_tests.WORKFLOW_PATH
        workflow.parent.mkdir(parents=True)
        workflow.write_text("env:\n  RUST: 1.99.0\n", encoding="utf-8")
        self.git("add", ".github")
        self.git("commit", "-qm", "workflow")
        self.git("remote", "add", "origin", ".")
        self.git("checkout", "-qb", "claude/A")
        self.second = self.land("two")
        self.commit = self.git("rev-parse", "HEAD")

    def cloud(self, **changes):
        report = dict(passed=1750, without_demand=1400)
        report.update(changes)
        argv = ["cloud", self.commit]
        for key, value in report.items():
            argv.extend(["--" + key.replace("_", "-"), str(value)])
        master_tests.main(argv)

    def refused(self, **changes):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            self.cloud(**changes)
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(master_tests._results(), {})

    def test_cloud_needs_local_saves_and_deployment_needs_local_full(self):
        self.cloud_branch()
        self.land("three")
        self.cloud()
        self.assertEqual(master_tests._results(), {self.second: {"elsewhere": []}})
        self.assertEqual(self.state(), "untested")
        self.assertEqual(master_tests.status(self.commit)["missing"], "saves")
        self.assertIn("save tests here", master_tests.refusal(self.commit, self.maps))
        master_tests.record(self.first, part="saves")
        self.assertEqual(master_tests.needed(self.second), "saves")
        master_tests.record(self.second, part="saves")
        self.assertIsNone(master_tests.refusal(self.commit, self.maps))
        self.assertIn("test --full --here", master_tests.refusal(self.commit, self.maps, here=True))
        master_tests.record(self.second)
        self.assertIsNone(master_tests.refusal(self.commit, self.maps, here=True))
        self.assertEqual(master_tests._results()[self.second], {"elsewhere": [], "saves": [], "full": []})

    def test_save_failure_beats_remote_pass_and_alerts_on_master(self):
        master_tests.record(self.first, part="elsewhere")
        master_tests.record(self.first, ["track::warsaw"], part="saves")
        self.assertEqual(self.state(), "red")
        self.assertIn("track::warsaw", self.sent.call_args.args[0])
        master_tests.record(self.first, part="elsewhere")
        self.assertEqual(master_tests.needed(self.first), "saves")
        self.assertEqual(self.state(), "red")
        master_tests.record(self.first, part="saves")
        self.assertEqual(self.state(), "green")
        master_tests.record(self.first, ["track::a"])
        self.assertEqual(self.state(), "red")

    def test_old_records_count_as_full(self):
        for old, state in (([], "green"), (["track::a"], "red")):
            with mock.patch.object(master_tests, "_results", return_value={self.first: old}):
                self.assertEqual(master_tests.status(here=True)["state"], state)
                self.assertEqual(self.state(), state)

    def test_cloud_requires_orchestrator_and_full_passing_counts(self):
        self.cloud_branch()
        with mock.patch.object(master_tests.twpaths, "worker_run", return_value="worker"):
            self.refused()
        self.refused(passed=1749)
        self.refused(without_demand=1399)
        self.commit = "HEAD"
        self.refused()

    def test_cloud_refreshes_origin_and_ignores_other_branches(self):
        self.cloud_branch()
        self.git("fetch", "origin")
        self.git("branch", "-m", "other")
        self.refused()

    def test_cloud_requires_masters_workflow(self):
        self.cloud_branch()
        (self.maps / master_tests.WORKFLOW_PATH).write_text("no tests", encoding="utf-8")
        self.git("commit", "-qam", "changed")
        self.commit = self.git("rev-parse", "HEAD")
        self.refused()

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
        self.assertEqual(self.state(), "untested")
        self.assertEqual(master_tests.needed(self.first), "saves")
        master_tests.record(self.first, part="saves")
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
