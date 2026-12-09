"""Unit tests for messaging a running Gemini worker (T-5995: gemini_agent.py say).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_gemini_agent.py
"""
import argparse
import io
import json
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agy_session  # noqa: E402
import gemini_agent  # noqa: E402
import testroot  # noqa: E402


class FakeSession:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.notes = []
        self.turns = 0
        self.ended = None
        self.stop_check = None

    def turn(self, text, deadline):
        self.sent.append(text)
        self.turns += 1
        if not self.replies:
            return None
        reply = self.replies.pop(0)
        return None if reply is None else {"response": reply}

    def note(self, text):
        self.notes.append(text)

    def refused(self):
        return []


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.run_dir = gemini_agent.runs_dir() / "w1-1"
        self.run_dir.mkdir(parents=True)
        self.state_path = self.run_dir / "state.json"
        self.state = {"name": "w1", "pid": 123, "status": "running", "started": "2026-12-09 10:00:00", "tree": "w1"}
        gemini_agent.save_json(self.state_path, self.state)
        self.said = []

    def append_msg(self, text, at="2026-12-09 10:05:00"):
        with open(self.run_dir / gemini_agent.MESSAGES, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"at": at, "text": text}) + "\n")

    def after(self, sess):
        return lambda reported: gemini_agent.turn_end(
            reported, self.run_dir, self.state, self.state_path, sess, self.root, self.said.append
        )

    def test_between_turns_delivers_message_with_carry_on_without_nudge(self):
        self.append_msg("use the cheaper fixture")
        sess = FakeSession(["still working", "done\n" + gemini_agent.MARK])
        with mock.patch.object(gemini_agent, "report_held", return_value=None):
            res, nudges = agy_session.work(sess, "initial", gemini_agent.MARK, 0, after=self.after(sess))
        self.assertEqual(res["response"], "done\n" + gemini_agent.MARK)
        self.assertEqual(nudges, 0)
        self.assertEqual(len(sess.sent), 2)
        self.assertIn("A message from the orchestrator (2026-12-09 10:05:00):\nuse the cheaper fixture", sess.sent[1])
        self.assertIn(agy_session.CARRY_ON, sess.sent[1])
        self.assertEqual(self.state["messages_delivered"], 1)
        self.assertEqual(gemini_agent.load_json(self.state_path, {})["messages_delivered"], 1)
        self.assertEqual(sess.notes, ["orchestrator message 1: use the cheaper fixture"])
        self.assertNotIn(" user message ", sess.notes[0])

    def test_at_report_delivers_message_and_asks_for_report_again(self):
        self.append_msg("also check the footer")
        sess = FakeSession(["first report\n" + gemini_agent.MARK, "second report\n" + gemini_agent.MARK])
        with mock.patch.object(gemini_agent, "report_held", return_value=None):
            res, nudges = agy_session.work(sess, "initial", gemini_agent.MARK, 0, after=self.after(sess))
        self.assertEqual(res["response"], "second report\n" + gemini_agent.MARK)
        self.assertEqual(nudges, 0)
        self.assertIn("also check the footer", sess.sent[1])
        self.assertIn("reply with your report again", sess.sent[1])
        self.assertIn(gemini_agent.MARK, sess.sent[1])
        self.assertEqual(self.state["messages_delivered"], 1)

    def test_at_report_with_held_and_message_carries_both_in_one_turn(self):
        calls = []

        def fake_held(_tree, _say):
            calls.append(1)
            if len(calls) == 1:
                # Message arriving while agent_cargo.py checked runs rides along in the same turn.
                self.append_msg("drop the extra flag too")
                return "sim/ changed since its last passing check"
            return None

        sess = FakeSession(["first\n" + gemini_agent.MARK, "fixed\n" + gemini_agent.MARK])
        with mock.patch.object(gemini_agent, "report_held", side_effect=fake_held):
            res, nudges = agy_session.work(sess, "initial", gemini_agent.MARK, 0, after=self.after(sess))
        self.assertEqual(res["response"], "fixed\n" + gemini_agent.MARK)
        self.assertEqual(nudges, 0)
        self.assertEqual(len(sess.sent), 2)
        self.assertIn("drop the extra flag too", sess.sent[1])
        self.assertIn("sim/ changed since its last passing check", sess.sent[1])
        self.assertIn("Carry on in this session", sess.sent[1])
        self.assertTrue(any("report held: sim/ changed" in line for line in self.said))

    def test_held_report_resets_nudge_budget(self):
        # Worker exhausts max_nudges=2 before first report, then gets held: it must get a fresh nudge budget.
        sess = FakeSession([
            "turn 1",
            "turn 2",
            "first report\n" + gemini_agent.MARK,
            "fixing sim 1",
            "fixing sim 2",
            "final report\n" + gemini_agent.MARK,
        ])
        with mock.patch.object(gemini_agent, "report_held", side_effect=["sim/ unchecked", None]):
            res, nudges = agy_session.work(sess, "initial", gemini_agent.MARK, 0, max_nudges=2, after=self.after(sess))
        self.assertEqual(res["response"], "final report\n" + gemini_agent.MARK)
        self.assertEqual(nudges, 2)
        self.assertEqual(sess.sent[2], agy_session.WRAP_UP)
        self.assertIn("sim/ unchecked", sess.sent[3])
        self.assertEqual(sess.sent[4], agy_session.CARRY_ON)
        self.assertEqual(sess.sent[5], agy_session.WRAP_UP)

    def test_partial_last_line_is_not_counted(self):
        with open(self.run_dir / gemini_agent.MESSAGES, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"at": "10:00", "text": "one"}) + "\n")
            f.write('{"at": "10:01", "text": "half')
        self.assertEqual(len(gemini_agent.messages(self.run_dir)), 1)
        self.assertEqual(len(gemini_agent.unread(self.run_dir, self.state)), 1)

    def test_summary_notes_undelivered_messages(self):
        sess = FakeSession([])
        with mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            self.assertNotIn("message", gemini_agent.summary(sess, self.root, 5, 0))
            self.assertIn("1 message not delivered", gemini_agent.summary(sess, self.root, 5, 1))
            self.assertIn("2 messages not delivered", gemini_agent.summary(sess, self.root, 5, 2))

    def test_second_hold_ends_run_with_report_and_reason(self):
        holds = []
        sess = FakeSession([
            "first report\n" + gemini_agent.MARK,
            "second report\n" + gemini_agent.MARK,
            "never reached\n" + gemini_agent.MARK,
        ])
        self.append_msg("do not deliver on 2nd hold")
        with mock.patch.object(gemini_agent, "report_held", return_value="sim/ changed since check"):
            res, nudges = agy_session.work(
                sess, "initial", gemini_agent.MARK, 0,
                after=lambda reported: gemini_agent.turn_end(
                    reported, self.run_dir, self.state, self.state_path, sess, self.root, self.said.append,
                    until=time.time() + 600, holds=holds,
                ),
            )
        self.assertEqual(len(sess.sent), 2)
        self.assertEqual(len(holds), gemini_agent.MAX_HOLDS)
        self.assertEqual(res["response"], "second report\n" + gemini_agent.MARK)
        self.assertEqual(nudges, 0)
        combined = gemini_agent.held_stop_report(agy_session.reply_text(res, gemini_agent.MARK), holds[-1])
        self.assertIn("second report", combined)
        self.assertIn("sim/ changed since check", combined)
        self.assertTrue(any("ending run" in line for line in self.said))

    def test_stop_reason_during_hold_stops_session_without_another_turn(self):
        holds = []
        why = []
        sess = FakeSession(["first report\n" + gemini_agent.MARK, "never sent\n" + gemini_agent.MARK])
        sess.stop_check = lambda: why.append("timeout") or True
        self.append_msg("late message")
        with mock.patch.object(gemini_agent, "report_held", return_value="sim/ unchecked"):
            res, _ = agy_session.work(
                sess, "initial", gemini_agent.MARK, 0,
                after=lambda reported: gemini_agent.turn_end(
                    reported, self.run_dir, self.state, self.state_path, sess, self.root, self.said.append,
                    until=time.time() - 1, holds=holds,
                ),
            )
        self.assertEqual(len(sess.sent), 1)
        self.assertEqual(sess.ended, "stopped")
        self.assertEqual(why, ["timeout"])
        self.assertEqual(self.state.get("messages_delivered", 0), 0)
        self.assertIsNotNone(res)


class PrepareRunTreeTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        self.run_dir = gemini_agent.runs_dir() / "w1-1"
        self.run_dir.mkdir(parents=True)
        self.state_path = self.run_dir / "state.json"
        self.state = {"name": "w1", "tree": "wt1"}
        self.brief = self.maps / "brief.md"
        self.brief.write_text("Do T-1.\n", encoding="utf-8")
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        (self.maps / "a.txt").write_text("one\n", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.maps), *args], check=True, capture_output=True, **gemini_agent.hidden())

    def prep(self, tree_name):
        a = argparse.Namespace(new_tree=False, tree=tree_name, task=None, name="w1", model="m",
                               brief=str(self.brief), game=None, timeout=30)
        return gemini_agent.prepare_run(a, self.maps / ".tw-trees" / tree_name, self.run_dir,
                                        self.state, self.state_path, lambda _m: None)

    def test_refuses_missing_and_half_made_worktree_and_accepts_finished(self):
        with self.assertRaisesRegex(RuntimeError, "no tree at"):
            self.prep("wt1")
        tree = self.maps / ".tw-trees" / "wt1"
        self.git("worktree", "add", "-q", "-b", "tw/wt1", str(tree), "master")
        with self.assertRaisesRegex(RuntimeError, "half-made.*" + gemini_agent.TREE_MARKER):
            self.prep("wt1")
        (self.maps / ".git" / "worktrees" / "wt1" / gemini_agent.TREE_MARKER).write_text("{}", encoding="utf-8")
        brief, _ = self.prep("wt1")
        self.assertEqual(brief, "Do T-1.\n")
        self.assertEqual((self.run_dir / "brief.md").read_text(encoding="utf-8"), "Do T-1.\n")


class SayAndListTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.run_dir = gemini_agent.runs_dir() / "w1-20261209-1000"
        self.run_dir.mkdir(parents=True)

    def save(self, state):
        gemini_agent.save_json(self.run_dir / "state.json", state)

    def run_say(self, name, text, is_alive=True):
        buf = io.StringIO()
        a = argparse.Namespace(name=name, text=text)
        with mock.patch.object(gemini_agent, "alive", return_value=is_alive), redirect_stdout(buf):
            rc = gemini_agent.say_cmd(a)
        return rc, buf.getvalue()

    def test_say_on_dead_or_done_run_writes_nothing_and_points_to_resume(self):
        self.save({"name": "w1", "status": "done", "pid": 99, "started": "2026-12-09 10:00:00", "tree": "w1"})
        rc, out = self.run_say("w1", "hello", is_alive=False)
        self.assertEqual(rc, 1)
        self.assertFalse((self.run_dir / gemini_agent.MESSAGES).exists())
        self.assertIn("is not running (done,", out)
        self.assertIn('resume w1 --note "..."', out)

        # Missing pid in state.json does not raise TypeError.
        self.save({"name": "w1", "status": "running", "started": "2026-12-09 10:00:00", "tree": "w1"})
        rc, out = self.run_say("w1", "hello", is_alive=True)
        self.assertEqual(rc, 1)
        self.assertIn("is not running (dead?,", out)

    def test_say_on_live_run_appends_one_line_and_list_shows_unread(self):
        self.save({"name": "w1", "status": "running", "pid": 42, "started": "2026-12-09 10:00:00", "tree": "w1"})
        rc, out = self.run_say("w1", "switch to the small save", is_alive=True)
        self.assertEqual(rc, 0)
        self.assertIn("message left for w1 (1 unread)", out)
        lines = (self.run_dir / gemini_agent.MESSAGES).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["text"], "switch to the small save")

        buf = io.StringIO()
        with mock.patch.object(gemini_agent, "alive", return_value=True), redirect_stdout(buf):
            gemini_agent.list_runs(gemini_agent.runs_dir())
        self.assertIn("  1 unread", buf.getvalue())

    def test_parse_agent_cli_only_exposes_say_when_asked(self):
        with mock.patch.object(sys, "argv", ["gemini_agent.py", "say", "w1", "hi"]):
            a = gemini_agent.parse_agent_cli("", "gemini-4-neon-medium", say=True)
        self.assertEqual((a.cmd, a.name, a.text), ("say", "w1", "hi"))

        with mock.patch.object(sys, "argv", ["claude_agent.py", "say", "w1", "hi"]), \
                mock.patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                gemini_agent.parse_agent_cli("", "opus")


if __name__ == "__main__":
    unittest.main()
