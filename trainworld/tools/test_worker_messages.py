"""Exercise the worker hook without launching Codex."""
import argparse
import io
import json
import os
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
        with mock.patch.object(run_history, "run_alive", return_value=True), redirect_stdout(io.StringIO()):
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
