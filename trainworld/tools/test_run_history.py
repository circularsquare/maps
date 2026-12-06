"""Unit tests for tools/run_history.py, tasks.py launch's retry circuit-breaker and handoff.py tree health (T-5502).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_run_history.py
"""
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import handoff  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402

TASKS_MD = "# Tasks\n\n- T-1 [P2] {L:x} First task. Open.\n- T-2 [P2] {L:x} Second task. Open.\n"
LOCAL = "%Y-%m-%d %H:%M:%S"


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.maps = Path(self.tmp.name)
        self.root = self.maps / "trainworld"
        (self.root / "notes").mkdir(parents=True)
        (self.root / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        (self.root / "notes" / "board-live.json").write_text(json.dumps({"agents": [], "upnext": []}), encoding="utf-8")
        self.r = tasks.Root(str(self.root))

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, kind, name, task, tree, minutes, status="done"):
        d = self.maps / "artifacts" / "trainworld" / kind / "agents" / f"{name}-{time.time_ns()}"
        d.mkdir(parents=True)
        t0 = time.time() - minutes * 60 - 60
        st = {"name": name, "task": task, "tree": tree, "status": status, "started": time.strftime(LOCAL, time.localtime(t0))}
        if status != "running":
            st["ended"] = time.strftime(LOCAL, time.localtime(t0 + minutes * 60))
        (d / "state.json").write_text(json.dumps(st), encoding="utf-8")

    def tokens(self, task, name, minutes):
        with open(self.root / "notes" / "agent-tokens.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"task": task, "name": name, "minutes": minutes}) + "\n")


class History(Fixture):
    def test_sums_runner_and_token_runs_by_task_or_tree(self):
        self.runner("claude", "fix-a", "T-1", "fix-a", 30)
        self.runner("gemini", "other", "T-9", "fix-a", 15)              # same tree, other task
        self.tokens("T-1", "fix-a2: second pass", 45)
        self.tokens("T-2", "unrelated: x", 600)
        h = run_history.history(str(self.root), ["T-1"], "fix-a")
        self.assertEqual(h["runs"], 3)
        self.assertAlmostEqual(h["hours"], 1.5, delta=0.05)
        self.assertEqual(run_history.history(str(self.root), [], "nothing")["runs"], 0)

    def test_running_run_counts_to_now_and_launches_count_before_finish(self):
        self.runner("claude", "slow", "T-2", "slow", 90, status="running")
        h = run_history.history(str(self.root), ["T-2"], None)
        self.assertEqual(h["runs"], 1)
        self.assertGreaterEqual(h["hours"], 1.5)
        for _ in range(3):
            run_history.record_launch(str(self.root), "slow", ["T-2"], "slow")
        self.assertEqual(run_history.history(str(self.root), ["T-2"], None)["runs"], 3)


class RetryGate(Fixture):
    def launch(self, diagnosis=None, task="T-1", name="fix-a"):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=[name], task=task, tree=None, model=None, what=None,
                                                            diagnosis=diagnosis))
        return code, buf.getvalue()

    def test_first_two_launches_pass_and_are_logged(self):
        self.assertEqual(self.launch()[0], 0)
        self.r.save_board({"agents": [], "upnext": []})
        self.assertEqual(self.launch()[0], 0)
        rows = run_history.jsonl(str(self.root / run_history.LAUNCHES))
        self.assertEqual([r["tasks"] for r in rows], [["T-1"], ["T-1"]])

    def test_third_launch_refused_without_diagnosis(self):
        self.tokens("T-1", "fix-a: one", 20)
        self.tokens("T-1", "fix-a: two", 20)
        code, out = self.launch()
        self.assertEqual(code, 2)
        self.assertIn("retry circuit-breaker", out)
        self.assertNotIn("taking", (self.root / "TASKS.md").read_text(encoding="utf-8"))
        code, out = self.launch(diagnosis="too short")
        self.assertEqual(code, 2)

    def test_hours_over_limit_refused_and_diagnosis_notifies_anita(self):
        self.tokens("T-1", "fix-a: long", 150)
        self.assertEqual(self.launch()[0], 2)
        why = "runs 1-2 timed out in the solver; root cause is the O(n^2) join; brief now scopes the join only"
        code, out = self.launch(diagnosis=why)
        self.assertEqual(code, 0)
        self.assertIn("NOTIFY ANITA:", out)
        self.assertIn("taking", (self.root / "TASKS.md").read_text(encoding="utf-8"))
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["diagnosis"], why)

    def test_taskless_launch_of_several_names_skips_the_gate(self):
        self.tokens(None, "a: x", 500)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=["a", "b"], task=None, tree=None, model=None, what=None,
                                                            diagnosis=None))
        self.assertEqual(code, 0)


class TreeHealth(Fixture):
    def test_runs_hours_files_and_behind(self):
        repo = self.maps / "fix-a"
        repo.mkdir()
        g = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
        g("init", "-q", "-b", "master")
        (repo / "trainworld").mkdir()
        (repo / "trainworld" / "a.py").write_text("x = 1\n", encoding="utf-8")
        g("add", "-A")
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
        g("checkout", "-q", "-b", "tw/fix-a")
        (repo / "trainworld" / "a.py").write_text("x = 2\n", encoding="utf-8")
        (repo / "trainworld" / "b.py").write_text("y = 1\n", encoding="utf-8")
        g("checkout", "-q", "master")
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "two")
        g("checkout", "-q", "tw/fix-a")
        self.tokens("T-1", "fix-a: one", 60)
        self.tokens("T-1", "someone: two", 30)
        board = {"agents": [{"name": "fix-a", "task": "T-1", "tree": "fix-a"}]}
        line = handoff.tree_health(str(self.root), str(repo), board)
        self.assertEqual(line, "fix-a: runs 2, 1.5 h, 2 files changed, 1 behind [RETRY LIMIT: launch needs --diagnosis]")


if __name__ == "__main__":
    unittest.main()
