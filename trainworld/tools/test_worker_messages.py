"""Exercise the worker hook without launching Codex."""
import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inbox  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402
import testroot  # noqa: E402
import worker_messages as wm  # noqa: E402


class WorkerMessages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "demo-1"
        self.run_dir.mkdir()
        self.path = self.run_dir / "state.json"
        self.state = {"name": "demo", "status": "running", "hook": True}
        self.args = argparse.Namespace(name="demo", text="PLUM", pool="main")
        wm.save_json(self.path, self.state)

    def test_trial_does_not_take_a_permissions_round(self):
        path = self.root / "agent-rounds.json"
        with mock.patch.object(wm, "rounds_path", return_value=path):
            self.assertTrue(wm.permissions_asked("gemini", "trial", None, trial=True))
            self.assertFalse(path.exists())

    def test_footer_counts_all_refusals_but_prints_only_four_previews(self):
        parts = wm.footer_parts(["x" * 61, "b", "c", "d", "e"], 1, [{"reply": "answer"}])
        self.assertEqual(parts, ["5 refused (" + "x" * 60 + "; b; c; d)", "1 message not delivered",
                                 "1 question (1 answered)"])

    def say(self, label="Astra"):
        self.output = io.StringIO()
        with mock.patch.object(run_history, "run_alive", return_value=True), redirect_stdout(self.output):
            return wm.say_cmd(self.args, self.root, label)

    def hook(self, env=None):
        with mock.patch.dict(os.environ, env or {}, clear=True), mock.patch.object(sys, "stdin", io.StringIO("{}")), \
                redirect_stdout(io.StringIO()) as out:
            wm.hook(self.run_dir)
        if not out.getvalue():
            return ""
        result = json.loads(out.getvalue())["hookSpecificOutput"]
        self.assertEqual(result["hookEventName"], "PostToolUse")
        return result["additionalContext"]

    def test_hook_consumes_each_line_once(self):
        self.assertEqual(self.say(), 0)
        self.args.text = "PEAR"
        self.assertEqual(self.say(), 0)
        context = self.hook()
        for word in ("PLUM", "PEAR"):
            self.assertEqual(context.count(word), 1)
        self.assertEqual(self.hook(), "")
        self.assertEqual(wm.unread(self.run_dir, self.state), [])

    def test_question_gets_the_answer_exclusively(self):
        wm.save_json(self.run_dir / "question.json", {"n": 1, "text": "Which fruit?"})
        args = (self.run_dir, self.state, self.path, self.args, time.time() + 3600, lambda _: None)
        with mock.patch.object(inbox, "send", return_value="main") as send:
            wm.pump_question(*args, runner="codex_agent.py")
            self.assertIn("codex_agent.py say demo", send.call_args.args[0])
            self.assertEqual(self.say(), 0)
            self.assertEqual(self.hook(), "")
            wm.pump_question(*args, runner="codex_agent.py")
        self.assertIn("PLUM", wm.load_json(self.run_dir / "reply.json", {})["text"])
        self.assertEqual(self.hook(), "")

    def plan_repo(self):
        tw = testroot.make(self)
        # Only the test repository's orchestrator issues commits.
        env = mock.patch.dict(os.environ, TW_WORKER_RUN="", TW_NOPIN="1")
        env.start()
        self.addCleanup(env.stop)

        def git(*args):
            return subprocess.run(["git", "-C", str(tw.parent), *args], check=True, capture_output=True,
                                  text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout

        git("init", "-q", "-b", "master")
        git("config", "user.name", "test")
        git("config", "user.email", "test@example.com")
        plan = tw / "notes" / "T-1-plan.md"
        plan.write_text("# Plan\n\nbody\n", encoding="utf-8")
        other = tw / "other"
        other.write_text("base", encoding="utf-8")
        git("add", ".")
        git("commit", "-qm", "base")
        return tw, git, plan, other

    def test_say_commits_answer_then_correction_on_each_plan_separately(self):
        tw, git, plan, other = self.plan_repo()
        other.write_text("dirty", encoding="utf-8")
        before = git("status", "--porcelain")
        self.state.update(task="T-1, T-2", questions=[{"n": 2}])
        wm.save_json(self.path, self.state)
        wm.save_json(self.run_dir / "question.json", {"n": 2, "text": "Which fruit?"})
        self.assertEqual(self.say(), 0)
        for rev, tid, title in (("HEAD~1", "T-1", "# Plan"), ("HEAD", "T-2", "# T-2 plan")):
            path = f"trainworld/notes/{tid}-plan.md"
            self.assertEqual(git("show", "--format=", "--name-only", rev).strip(), path)
            lines = git("show", f"{rev}:{path}").splitlines()
            self.assertEqual(lines[:2], [title, ""])
            self.assertRegex(lines[2], r"^\*\*Call made mid-build, \d\d-\d\d \d\d:\d\d ")
            self.assertIn('answering demo\'s question 2):** PLUM Question: "Which fruit?"', lines[2])
        self.assertTrue(plan.read_text(encoding="utf-8").endswith("\n\nbody\n"))
        self.state["questions"][-1]["reply"] = "answer"
        wm.save_json(self.path, self.state)
        self.args.text = "Correction:\nPEAR"
        self.assertEqual(self.say(), 0)
        for rev, tid in (("HEAD~1", "T-1"), ("HEAD", "T-2")):
            path = f"trainworld/notes/{tid}-plan.md"
            self.assertEqual(git("show", "--format=", "--name-only", rev).strip(), path)
            lines = git("show", f"{rev}:{path}").splitlines()
            self.assertIn('PLUM Question: "Which fruit?"', lines[2])
            self.assertTrue(lines[4].endswith("(orchestrator, to demo):** Correction: PEAR"))
        self.assertTrue(plan.read_text(encoding="utf-8").endswith("\n\nbody\n"))
        self.assertEqual(git("status", "--porcelain"), before)

    def check_deferred(self, git, plan, reason):
        self.state.update(task="T-1")
        wm.save_json(self.path, self.state)
        before = git("rev-parse", "HEAD")
        self.assertEqual(self.say(), 0)
        self.assertIn("PLUM", self.hook())
        self.assertIn("PLUM", plan.read_text(encoding="utf-8"))
        self.assertEqual(git("rev-parse", "HEAD"), before)
        line, = [s for s in self.output.getvalue().splitlines() if s.startswith("plan:")]
        self.assertIn("uncommitted", line)
        self.assertIn(reason, line)

    def test_say_keeps_the_note_when_a_landing_outlasts_the_wait(self):
        tw, git, plan, _ = self.plan_repo()
        lock = tw / "data/work/landing.lock"
        lock.parent.mkdir(parents=True)
        owner = json.dumps({"pid": os.getpid(), "since": "now"})
        lock.write_text(owner, encoding="utf-8")
        with mock.patch.object(tasks, "PLAN_WAIT_SECONDS", 0):
            self.check_deferred(git, plan, "landing.lock")
        self.assertEqual(lock.read_text(encoding="utf-8"), owner)
        self.assertEqual(git("diff", "--cached", "--name-only"), "")

    def test_say_preserves_a_staged_stranger_and_commits_both_notes_next_time(self):
        _, git, plan, other = self.plan_repo()
        other.write_text("staged", encoding="utf-8")
        git("add", "trainworld/other")
        other.write_text("dirty", encoding="utf-8")
        self.check_deferred(git, plan, "trainworld/other")
        self.assertEqual(git("show", ":trainworld/other"), "staged")
        self.assertEqual(other.read_text(encoding="utf-8"), "dirty")
        git("restore", "--staged", "trainworld/other")
        self.args.text = "PEAR"
        self.assertEqual(self.say(), 0)
        saved = git("show", "HEAD:trainworld/notes/T-1-plan.md")
        self.assertIn("PLUM", saved)
        self.assertIn("PEAR", saved)

    def test_legacy_runs(self):
        legacy = {"messages_delivered": 3}
        self.assertEqual(wm.delivered(self.run_dir, legacy), 3)
        wm.migrate_count(self.run_dir, legacy)
        self.assertNotIn("messages_delivered", legacy)
        self.assertEqual(wm.delivered(self.run_dir, legacy), 3)
        del self.state["hook"]
        wm.save_json(self.path, self.state)
        self.assertEqual(self.say(), 1)
        self.assertEqual(self.say("Claude"), 1)
        self.assertFalse((self.run_dir / wm.MESSAGES).exists())

    def test_warning_only_once_before_deadline(self):
        now = time.time()
        env = {"TW_WORKER_WARN_AT": str(now - 10), "TW_WORKER_DEADLINE": str(now + 300),
               "TW_WORKER_WARNED": str(self.run_dir / "warned.flag")}
        self.assertIn("Time warning", self.hook(env))
        self.assertEqual(self.hook(env), "")
        env.update(TW_WORKER_WARNED=str(self.run_dir / "late.flag"), TW_WORKER_DEADLINE=str(now - 1))
        self.assertEqual(self.hook(env), "")
