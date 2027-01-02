"""Unit tests for messaging a running Gemini worker (T-5995: gemini_agent.py say).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_gemini_agent.py
"""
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

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agy_session  # noqa: E402
import gemini_agent  # noqa: E402
import worker_messages  # noqa: E402
import inbox  # noqa: E402
import question  # noqa: E402
import testroot  # noqa: E402
import twpaths  # noqa: E402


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

    def gate(self, text, **state):
        return gemini_agent.report_held(self.root, self.said.append, {"task": "T-1", **state},
                                        text=text, run_dir=self.run_dir, kind="gemini")

    def test_first_done_draft_only_after_resume(self):
        marker = self.run_dir / "close-check-draft.txt"
        passed = subprocess.CompletedProcess([], 0, "", "")
        refusal = subprocess.CompletedProcess([], 1, "not done: missing test\n", "")
        with mock.patch.object(subprocess, "run", side_effect=[passed, passed, passed, refusal, passed]) as run:
            self.assertIsNone(self.gate("Code written"))
            self.assertIsNone(self.gate("Fate: left: tests"))
            self.assertEqual(run.call_count, 2)
            self.assertFalse(marker.exists())
            self.assertIn("not done: missing test", self.gate("**Fate:** done", task="T-1, T-2"))
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[2], "T-1")
            self.assertEqual(cmd[cmd.index("--builder") + 1], "gemini")
            draft = Path(cmd[cmd.index("--draft") + 1])
            self.assertEqual(draft.read_text(encoding="utf-8"), "**Fate:** done")
            self.assertIn("missing test", marker.read_text(encoding="utf-8"))
            self.assertIsNone(self.gate("Fate: done"))
            self.assertEqual(run.call_count, 5)

    def test_draft_failures_do_not_hold(self):
        passed = subprocess.CompletedProcess([], 0, "", "")
        failed = subprocess.CompletedProcess([], 2, "quota", "")
        with mock.patch.object(subprocess, "run", side_effect=[passed, failed, subprocess.TimeoutExpired("check", 660)]):
            self.assertIsNone(self.gate("Fate: done", task="T-1, T-2"))
        self.assertIn("quota", self.said)
        self.assertIn("timed out", self.said[-1])

    def test_diagnosis_skips_draft(self):
        with mock.patch.object(gemini_agent.run_history, "changed_since", return_value=[]), mock.patch.object(subprocess, "run") as run:
            self.assertIsNone(self.gate("Fate: done", diagnosis={}))
            run.assert_not_called()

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
        self.assertEqual(worker_messages.delivered(self.run_dir, self.state), 1)
        self.assertEqual(gemini_agent.load_json(self.run_dir / worker_messages.DELIVERED, None), 1)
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
        self.assertEqual(worker_messages.delivered(self.run_dir, self.state), 1)

    def test_at_report_with_held_and_message_carries_both_in_one_turn(self):
        calls = []

        def fake_held(_tree, _say, _state=None, **_kw):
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
            sess.refused = lambda: [{"args": "write"}, {"args": "copy"}]
            self.assertEqual(gemini_agent.summary(sess, self.root, 5, 1),
                             "0 files changed in its tree, 5 min, 0 turns, 2 refused (write; copy), 1 message not delivered")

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
        self.assertEqual(worker_messages.delivered(self.run_dir, self.state), 0)
        self.assertIsNotNone(res)

    def test_session_busy_tracks_active_tool_steps(self):
        log_path = self.run_dir / "agy.log"
        with mock.patch.object(agy_session, "find_agy", return_value="agy"):
            sess = agy_session.Session(self.root, log_path)
        try:
            sess.proc = mock.Mock(stdin=io.StringIO())
            events = [
                {"event": "step_update", "step_update": {"step_type": "tool", "step_index": 0, "state": "ACTIVE", "tool_name": "run_command"}},
                {"event": "step_update", "step_update": {"step_type": "tool", "step_index": 0, "state": "DONE", "tool_name": "run_command"}},
                {"event": "step_update", "step_update": {"step_type": "tool", "step_index": 2, "state": "ACTIVE", "tool_name": "view_file"}},
                {"event": "step_update", "step_update": {"step_type": "tool", "step_index": 2, "state": "ERROR", "tool_name": "view_file"}},
                {"event": "result", "result": {"response": "done", "conversation_id": "c1"}},
            ]
            for ev in events:
                sess.lines.put(json.dumps(ev) + "\n")
            seen = []
            sess.stop_check = lambda: seen.append(sess.busy) or False
            res = sess.turn("hi", time.time() + 10)
            self.assertEqual(res["response"], "done")
            # Checked once before sending, once before each of the 5 queued lines:
            # busy is True only between ACTIVE and DONE/ERROR.
            self.assertEqual(seen, [False, False, True, False, True, False])
            self.assertFalse(sess.busy)
        finally:
            sess.log.close()


class HostedGameTests(unittest.TestCase):
    def test_start_keeps_ready_and_slow_games_only_on_success(self):
        tree = testroot.make(self)
        slow = "still loading after 150 s (pid 42, phase waiting-core); the next play command waits for it"
        vite = mock.Mock(pid=123)
        vite.poll.return_value = None
        with (
            mock.patch.object(gemini_agent, "free_port", return_value=6150),
            mock.patch.object(gemini_agent.subprocess, "Popen", return_value=vite),
            mock.patch.object(gemini_agent.run_history, "born", return_value=1),
            mock.patch.object(gemini_agent.urllib.request, "urlopen"),
            mock.patch.object(gemini_agent, "sh") as start,
            mock.patch.object(gemini_agent, "close_game") as close,
        ):
            def launch(code, output, banner_task=None, brief="Kind: App logic."):
                start.return_value = code, output
                return gemini_agent.open_game(tree, "nyc", 30, tree, lambda _m: None, banner_task=banner_task, brief=brief)

            game, prompt = launch(0, slow)
            self.assertNotIn("--cores", start.call_args.args[0])
            self.assertNotIn("--banner-task", start.call_args.args[0])
            self.assertEqual(game["port"], 6150)
            self.assertIn("still loading", prompt)
            self.assertIn("first play.mjs do or reload call waits", prompt)
            ready, prompt = launch(0, "ready: nyc", banner_task="T-1", brief="Kind: UI, text, CSS. Budget: one screenshot.")
            self.assertEqual(ready, game)
            self.assertNotIn("still loading", prompt)
            cmd = start.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--cores") + 1], "1")
            self.assertIn("--banner-task", cmd)
            self.assertEqual(cmd[cmd.index("--banner-task") + 1], "T-1")
            self.assertIn("Its opening banners are covered by T-1.", prompt)
            close.assert_not_called()
            for code, output in [(1, slow), (1, "ready: nyc"), (0, "unexpected\n" + slow)]:
                with self.subTest(code=code, output=output), self.assertRaises(RuntimeError):
                    launch(code, output)
            self.assertEqual(close.call_count, 3)

    def test_banner_task_cli_and_run_args(self):
        tree = testroot.make(self)
        brief = tree / "brief.md"
        brief.write_text("Do T-1.\n", encoding="utf-8")
        argv = ["agent", "start", "w1", "--brief", str(brief), "--game", "nyc", "--banner-task", "T-1"]
        with mock.patch.object(sys, "argv", argv):
            a = gemini_agent.parse_agent_cli("", "neon")
        self.assertEqual(a.banner_task, "T-1")
        args = gemini_agent.run_args(__file__, a, tree / "r")
        self.assertIn("--banner-task", args)
        self.assertEqual(args[args.index("--banner-task") + 1], "T-1")
        bare = argparse.Namespace(name="w1", brief=str(brief), tree="w1", timeout=30, model="neon",
                                  task=None, effort="", new_tree=False, game="nyc")
        self.assertNotIn("--banner-task", gemini_agent.run_args(__file__, bare, tree / "r"))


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

    def ready_tree(self):
        tree = self.maps / ".tw-trees" / "wt1"
        self.git("worktree", "add", "-q", "-b", "tw/wt1", str(tree), "master")
        (self.maps / ".git" / "worktrees" / "wt1" / gemini_agent.TREE_MARKER).write_text("{}", encoding="utf-8")
        return tree

    def test_busy_or_interrupted_tree_never_moves(self):
        tree = self.ready_tree()
        with mock.patch.object(gemini_agent, "sh") as merge:
            state = dict(self.state, pid=123, status="running")
            gemini_agent.save_json(self.state_path, state)
            with mock.patch.object(gemini_agent.run_history, "same_process", return_value=True):
                self.assertIn("w1-1", gemini_agent.tree_unready(tree, refresh=True))
                for updates in (dict(status="done"), dict(pid=os.getpid())):
                    gemini_agent.save_json(self.state_path, {**state, **updates})
                    self.assertIsNone(gemini_agent.tree_unready(tree, refresh=True))
            for marker in ("rebase-merge", "rebase-apply", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "tw-finish"):
                path = twpaths.git_dir(tree) / marker
                path.touch()
                for behind in (0, 885):
                    with mock.patch.object(gemini_agent.handoff, "master_counts", return_value=(0, behind)):
                        self.assertIn(marker, gemini_agent.tree_unready(tree, refresh=True))
                path.unlink()
            merge.assert_not_called()

    def test_refresh_before_spawning(self):
        tree = self.ready_tree()
        a = argparse.Namespace(name="w1", tree="wt1", new_tree=False, brief=self.brief, timeout=30,
                               task=None, effort="", game=None, model="m", trial=False)
        with (mock.patch.object(gemini_agent, "sh") as merge,
              mock.patch.object(gemini_agent, "spawn_detached") as spawn,
              mock.patch.object(gemini_agent.win_pin, "pin_self"),
              mock.patch.object(gemini_agent.handoff, "master_counts", return_value=(0, 885)) as counts,
              redirect_stdout(io.StringIO()) as output):
            merge.return_value = (1, "index locked")
            self.assertEqual(gemini_agent.start(a), 1)
            merge.assert_called_once_with(["git", "merge", "--ff-only", "master"], cwd=tree)
            self.assertIn("index locked", output.getvalue())
            merge.side_effect = subprocess.TimeoutExpired("git", 600, stderr=b"waiting on lock")
            self.assertEqual(gemini_agent.start(a), 1)
            self.assertIn("waiting on lock", output.getvalue())
            spawn.assert_not_called()
            merge.reset_mock(side_effect=True)
            merge.return_value = (0, "ok")
            counts.return_value = (0, 1)
            self.assertEqual(gemini_agent.start(a), 0)
            merge.assert_called_once()
            spawn.assert_called_once()
            merge.reset_mock()
            counts.return_value = (1, 101)
            self.assertEqual(gemini_agent.start(a), 0)
            (tree / "local.txt").write_text("work", encoding="utf-8")
            for behind in (100, 101):
                counts.return_value = (0, behind)
                self.assertEqual(gemini_agent.start(a), 0)
            merge.assert_not_called()
            self.assertEqual(output.getvalue().count("warning: wt1 is 101 commits behind"), 2)
            self.assertNotIn("100 commits behind", output.getvalue())

    def test_tree_made_at_a_commit_is_not_moved(self):
        tree = self.ready_tree()
        agent_tree = (Path(__file__).resolve().parents[1] / "checks" / "agent-tree.mjs").as_uri()

        def mark(start):
            code = f"import * as m from {json.dumps(agent_tree)};m.markMadeAt(process.argv[1], process.argv[2]);"
            subprocess.run(["node", "--input-type=module", "-e", code, str(tree), start], check=True,
                           capture_output=True, **gemini_agent.hidden())

        with (mock.patch.object(gemini_agent, "sh", return_value=(0, "")) as merge,
              mock.patch.object(gemini_agent.handoff, "master_counts", return_value=(0, 5)),
              redirect_stdout(io.StringIO()) as output):
            mark("master")
            self.assertIsNone(gemini_agent.tree_unready(tree, refresh=True))
            merge.assert_called_once()
            merge.reset_mock()
            mark("HEAD")
            self.assertIsNone(gemini_agent.tree_unready(tree, refresh=True))
            merge.assert_not_called()
        head = gemini_agent.handoff.git(tree, "rev-parse", "HEAD").strip()
        self.assertEqual(output.getvalue(), f"wt1 was made at {head[:9]}: not moved to master\n")

    def test_diagnosis_start_and_report(self):
        tree = self.maps / ".tw-trees" / "wt1"
        self.git("worktree", "add", "-q", "-b", "tw/wt1", str(tree), "master")
        (self.maps / ".git" / "worktrees" / "wt1" / gemini_agent.TREE_MARKER).write_text("{}", encoding="utf-8")
        source = tree / "a.txt"
        source.write_bytes(b"builder")
        argv = ["agent", "start", "w1", "--tree", "wt1", "--task", "T-1", "--brief", str(self.brief), "--diagnosis"]
        with mock.patch.object(sys, "argv", argv):
            a = gemini_agent.parse_agent_cli("", "neon")
        self.assertIn("--diagnosis", gemini_agent.run_args(__file__, a, self.run_dir))
        self.state.update(model="opus", started="2026-12-15 10:00:00")
        gemini_agent.save_json(self.state_path, self.state)

        def start():
            alias = self.run_dir / ".." / self.run_dir.name
            return gemini_agent.prepare_run(a, tree, alias, self.state.copy(), self.state_path, self.fail)

        build = self.run_dir.parent / "build"
        build.mkdir()
        with mock.patch.object(gemini_agent, "sh") as board:
            with self.assertRaisesRegex(RuntimeError, "No build"):
                start()
            for builder, model, expected in [("opus", "astra", "neon"), ("neon", "neon", "opus")]:
                gemini_agent.save_json(build / "state.json", dict(self.state, tree="WT1", model=builder, started="2026-12-15 09:00:00"))
                a.model = model
                with self.assertRaisesRegex(RuntimeError, expected):
                    start()
            a.model = "opus"
            with mock.patch.object(gemini_agent.run_history, "tree_snapshot", return_value=None), \
                    self.assertRaisesRegex(RuntimeError, "snapshot"):
                start()
            board.assert_not_called()
        a.task = None
        brief, _ = start()
        self.assertTrue(brief.endswith(gemini_agent.DIAGNOSIS_RULES))
        self.assertEqual((self.run_dir / "brief.md").read_text(encoding="utf-8"), brief)
        state = gemini_agent.load_json(self.state_path, {})
        self.assertEqual(state["diagnosis"], {"builder": "neon", "start": gemini_agent.run_history.tree_snapshot(tree)})
        note = tree / "trainworld" / "notes" / "T-1.md"
        note.parent.mkdir(parents=True)
        note.write_text("evidence", encoding="utf-8")
        self.assertIsNone(gemini_agent.report_held(tree, self.fail, state))
        source.write_bytes(b"print")
        resumed = gemini_agent.continued(state, "more", gemini_agent.now())
        self.assertIn("a.txt", gemini_agent.report_held(tree, self.fail, resumed))
        report, status = gemini_agent.runner_report("wrap-up", "timeout", "foot", [], tree, "T-1", "w1", resumed, self.fail)
        self.assertEqual(status, "timeout")
        self.assertIn("a.txt", report)
        self.assertIn("wrap-up", report)
        source.write_bytes(b"builder")
        self.assertIsNone(gemini_agent.report_held(tree, self.fail, resumed))
        with mock.patch.object(gemini_agent.run_history, "tree_snapshot", return_value=None):
            self.assertIn("could not compare", gemini_agent.report_held(tree, self.fail, resumed))
        env = gemini_agent.worker_env(self.run_dir, tree, base={}, diagnosis=True)
        self.assertEqual(env["TW_WORKER_DIAGNOSIS"], "1")
        self.assertNotIn("TW_WORKER_DIAGNOSIS", gemini_agent.worker_env(self.run_dir, tree, base=env))

    def test_only_a_live_full_run_holds_its_worktree(self):
        cargo = gemini_agent.agent_cargo
        tree = self.maps / ".tw-trees" / "wt1"
        (tree / ".git").mkdir(parents=True)
        args = argparse.Namespace(name="w1", tree="wt1", trial=False, new_tree=False)
        out = io.StringIO()

        def hashing():
            with redirect_stdout(out), mock.patch.object(gemini_agent, "runs_in", return_value=[
                dict(self.state, dir=str(self.run_dir), conversation="chat")
            ]):
                self.assertEqual(gemini_agent.start(args), 1)
                self.assertEqual(gemini_agent.resume(args), 1)
            run = gemini_agent.run_history.busy_trees(self.root)["wt1"]
            self.assertIn(f"test --full in wt1 (pid {os.getpid()})", run)
            self.assertEqual([run in line for line in out.getvalue().splitlines()], [True, True])
            self.assertIn(run, gemini_agent.tree_unready(tree))
            self.assertIsNone(cargo.full_run(tree.parent / "wt2"))
            with mock.patch.object(cargo, "_pid_alive", return_value=False):
                self.assertIsNone(cargo.full_run(tree))
            raise SystemExit(0)

        with mock.patch.object(cargo, "SIM", str(tree / "trainworld" / "sim")), \
                mock.patch.object(cargo, "sim_changed_files", return_value=[]), \
                mock.patch.object(cargo, "sim_tree", side_effect=hashing) as hashed, self.assertRaises(SystemExit):
            cargo._run("test", ["--full"])
        hashed.assert_called_once()
        self.assertIsNone(cargo.full_run(tree))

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
        with mock.patch.object(gemini_agent.run_history, "same_process", return_value=is_alive), redirect_stdout(buf):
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
        self.assertIn("within seconds of its current tool call ending", out)
        lines = (self.run_dir / gemini_agent.MESSAGES).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["text"], "switch to the small save")

        buf = io.StringIO()
        with mock.patch.object(gemini_agent.run_history, "same_process", return_value=True), redirect_stdout(buf):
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

    def test_wrong_runner_cannot_diagnose(self):
        import codex_agent
        for runner, model in ((codex_agent, "neon"), (codex_agent, "opus"), (gemini_agent, "opus")):
            for cmd in ("start", "run"):
                argv = ["worker", cmd, "w1", "--brief", __file__, "--model", model, "--diagnosis"]
                with self.subTest(argv=argv), mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(sys, "stderr", io.StringIO()) as err, \
                        mock.patch.object(runner, cmd) as launch, self.assertRaises(SystemExit):
                    runner.main()
                self.assertIn("cannot diagnose", err.getvalue())
                launch.assert_not_called()

    def test_direct_worker_model_names(self):
        for cmd in ("start", "run"):
            for name, expected in (("astra", "gpt-6.3-astra"), ("carbon", "gemini-4-carbon-medium"),
                                   ("fable", "claude-fable-5-2"), ("gemini-4-carbon-high", "gemini-4-carbon-high")):
                argv = ["worker", cmd, "w1", "--brief", __file__, "--model", name]
                with self.subTest(cmd=cmd, model=name), mock.patch.object(sys, "argv", argv):
                    self.assertEqual(gemini_agent.parse_agent_cli("", expected).model, expected)

    def test_parse_agent_cli_defaults_game_by_brief_kind(self):
        with tempfile.TemporaryDirectory() as td:
            ui = Path(td) / "ui.md"
            ui.write_text("Task T-1.\nKind: UI, text, CSS.\n", encoding="utf-8")
            logic = Path(td) / "logic.md"
            logic.write_text("Task T-2.\nKind: App logic.\n", encoding="utf-8")
            tooling = Path(td) / "tooling.md"
            tooling.write_text("Task T-3.\nKind: Tooling.\n", encoding="utf-8")
            for p, want in ((ui, "nyc"), (logic, "nyc"), (tooling, None)):
                with mock.patch.object(sys, "argv", ["codex_agent.py", "run", "w1", "--brief", str(p)]):
                    a = gemini_agent.parse_agent_cli("", "gpt-6.3-astra")
                self.assertEqual(a.game, want, p.name)
            with mock.patch.object(sys, "argv", ["codex_agent.py", "run", "w1", "--brief", str(ui), "--game", "ldn"]):
                self.assertEqual(gemini_agent.parse_agent_cli("", "gpt-6.3-astra").game, "ldn")
            with mock.patch.object(sys, "argv", ["codex_agent.py", "run", "w1", "--brief", str(ui), "--resume"]):
                self.assertIsNone(gemini_agent.parse_agent_cli("", "gpt-6.3-astra").game)
            missing = Path(td) / "missing.md"
            with mock.patch.object(sys, "argv", ["codex_agent.py", "run", "w1", "--brief", str(missing)]), \
                    mock.patch.object(Path, "is_file", return_value=True):
                self.assertIsNone(gemini_agent.parse_agent_cli("", "gpt-6.3-astra").game)


class QuestionTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.run_dir = gemini_agent.runs_dir() / "t1-1"
        self.run_dir.mkdir(parents=True)
        self.state_path = self.run_dir / "state.json"
        self.state = {"name": "t1", "pid": 123, "status": "running", "started": "2026-12-09 10:00:00", "tree": "t1"}
        gemini_agent.save_json(self.state_path, self.state)
        self.said = []
        self.sent = []

    def make_args(self, name="t1", task="T-1", pool=None):
        return argparse.Namespace(name=name, task=task, pool=pool)

    def write_q(self, n, text="which option should I take: (a) keep X or (b) drop X? I would pick (a)"):
        gemini_agent.save_json(self.run_dir / question.QUESTION, {"n": n, "at": "2026-12-09 10:05:00", "text": text})

    def append_msg(self, text, at="2026-12-09 10:06:00"):
        with open(self.run_dir / gemini_agent.MESSAGES, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"at": at, "text": text}) + "\n")

    def fake_send(self, msg, roles=inbox.ROLES_ORDER):
        self.sent.append((msg, roles))
        return roles[0]

    def test_question_sent_once_to_trainworld_first(self):
        self.write_q(1)
        a = self.make_args()
        until = time.time() + 3600
        sess = FakeSession([])
        with mock.patch.object(inbox, "send", side_effect=self.fake_send):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append, sess=sess)
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append, sess=sess)
        self.assertEqual(len(self.sent), 1)
        msg, roles = self.sent[0]
        self.assertEqual(roles, ("main", "world"))
        self.assertTrue(msg.startswith('[question, automatic] t1 (T-1): "'))
        self.assertIn('gemini_agent.py say t1 "<answer>"', msg)
        saved = gemini_agent.load_json(self.state_path, {})
        self.assertEqual(saved["questions"][0]["sent_to"], "main")
        self.assertTrue(any("question 1: sent to main" in n for n in sess.notes))

    def test_world_task_question_goes_to_world_first(self):
        self.write_q(1)
        a = self.make_args(pool="world")
        until = time.time() + 3600
        with mock.patch.object(inbox, "send", side_effect=self.fake_send):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0][1], ("world", "main"))

    def test_say_after_question_is_the_reply(self):
        self.append_msg("earlier note", at="10:01")
        self.write_q(1)
        a = self.make_args()
        until = time.time() + 3600
        sess = FakeSession([])
        with mock.patch.object(inbox, "send", side_effect=self.fake_send):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append, sess=sess)
            self.append_msg("pick option (b)", at="10:06")
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append, sess=sess)
        rep = gemini_agent.load_json(self.run_dir / question.REPLY, {})
        self.assertEqual(rep["n"], 1)
        self.assertIn("earlier note", rep["text"])
        self.assertIn("pick option (b)", rep["text"])
        self.assertIn("Carry on with your task in this session.", rep["text"])
        self.assertEqual(worker_messages.delivered(self.run_dir, self.state), 2)
        self.assertEqual(self.state["questions"][0]["reply"], "answer")
        self.assertIsNone(gemini_agent.turn_end(False, self.run_dir, self.state, self.state_path, sess, self.root, self.said.append))

    def test_old_message_alone_is_not_an_answer(self):
        self.append_msg("earlier note", at="10:01")
        self.write_q(1)
        a = self.make_args()
        until = time.time() + 3600
        with mock.patch.object(inbox, "send", side_effect=self.fake_send):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
        self.assertFalse((self.run_dir / question.REPLY).exists())
        self.assertNotIn("reply", self.state["questions"][0])

    def test_no_answer_after_wait_or_before_wrapup(self):
        self.write_q(1)
        a = self.make_args()
        t0 = 1_700_000_000.0
        until = t0 + 3600
        with mock.patch.object(inbox, "send", side_effect=self.fake_send), \
                mock.patch.object(gemini_agent.time, "time", return_value=t0):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
        with mock.patch.object(gemini_agent.time, "time", return_value=t0 + question.WAIT_MIN * 60 + 1):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
        rep = gemini_agent.load_json(self.run_dir / question.REPLY, {})
        self.assertEqual(rep["n"], 1)
        self.assertEqual(rep["text"], question.NO_ANSWER)
        self.assertEqual(self.state["questions"][0]["reply"], "none")

        # Separate run: until is 2 minutes away (< END_BEFORE_S) -> skips inbox.send and replies NO_ANSWER at once.
        self.sent.clear()
        self.state["questions"] = []
        self.write_q(2)
        with mock.patch.object(inbox, "send", side_effect=self.fake_send), \
                mock.patch.object(gemini_agent.time, "time", return_value=t0):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, t0 + 120, self.said.append)
        self.assertEqual(self.sent, [])
        rep2 = gemini_agent.load_json(self.run_dir / question.REPLY, {})
        self.assertEqual(rep2["n"], 2)
        self.assertEqual(rep2["text"], question.NO_ANSWER)
        self.assertEqual(self.state["questions"][0]["reply"], "none")

    def test_new_question_replaces_waiting_one(self):
        self.write_q(1, "first question that is long enough to pass")
        a = self.make_args()
        until = time.time() + 3600
        with mock.patch.object(inbox, "send", side_effect=self.fake_send):
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
            self.write_q(2, "second question replacing the first one now")
            gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
        rep = gemini_agent.load_json(self.run_dir / question.REPLY, {})
        self.assertEqual(rep["n"], 1)
        self.assertIn("Replaced", rep["text"])
        self.assertEqual(self.state["questions"][0]["reply"], "replaced")
        self.assertEqual(len(self.sent), 2)
        self.assertIn("replaces earlier question", self.sent[1][0])
        saved = gemini_agent.load_json(self.state_path, {})
        self.assertEqual(saved["questions"][1]["sent_to"], "main")

    def test_question_round_trip(self):
        q_path = self.run_dir / question.QUESTION

        def reply(_delay):
            self.assertEqual(clock.sleep.call_count, 1, "the first reply should finish the request")
            self.assertTrue(q_path.exists())
            a = self.make_args()
            until = time.time() + 3600
            with mock.patch.object(inbox, "send", side_effect=self.fake_send):
                gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)
                self.append_msg("green", at="10:07")
                gemini_agent.pump_question(self.run_dir, self.state, self.state_path, a, until, self.said.append)

        out = io.StringIO()
        with mock.patch.dict(os.environ, {twpaths.WORKER_QUESTION: str(q_path)}), \
                mock.patch.object(question, "time", wraps=time) as clock, \
                mock.patch.object(out, "reconfigure", create=True), redirect_stdout(out):
            clock.sleep.side_effect = reply
            self.assertEqual(question.main(["trial: which colour should I report, blue or green? I would pick blue."]), 0)
        self.assertIn("green", out.getvalue())
        self.assertIn("Carry on with your task in this session.", out.getvalue())

    def test_question_refused_outside_a_run(self):
        env = {k: v for k, v in os.environ.items() if k != twpaths.WORKER_QUESTION}
        r = subprocess.run([sys.executable, str(TOOLS / "question.py"), "is this question long enough to ask?"],
                           env=env, capture_output=True, text=True, encoding="utf-8", timeout=10,
                           **gemini_agent.hidden())
        self.assertEqual(r.returncode, 2)
        self.assertIn("only inside a Neon, Astra or Claude worker run", r.stdout)

        env2 = dict(env, **{twpaths.WORKER_QUESTION: str(self.run_dir / question.QUESTION)})
        r2 = subprocess.run([sys.executable, str(TOOLS / "question.py"), "too short"],
                            env=env2, capture_output=True, text=True, encoding="utf-8", timeout=10,
                            **gemini_agent.hidden())
        self.assertEqual(r2.returncode, 2)
        self.assertIn("say what is unclear", r2.stdout)

    def test_worker_env_question_only_for_gemini_run(self):
        q_path = self.run_dir / question.QUESTION
        env_with = gemini_agent.worker_env(self.run_dir, self.root / "t1", base={}, question=q_path)
        self.assertEqual(env_with.get(twpaths.WORKER_QUESTION), str(q_path))
        env_without = gemini_agent.worker_env(self.run_dir, self.root / "t1",
                                              base={twpaths.WORKER_QUESTION: str(q_path)})
        self.assertNotIn(twpaths.WORKER_QUESTION, env_without)

    def test_list_say_summary_and_continued_with_questions(self):
        self.state["questions"] = [{"n": 1, "asked": "2026-12-09 10:05:00", "asked_at": time.time(), "seen": 0}]
        gemini_agent.save_json(self.state_path, self.state)

        buf = io.StringIO()
        with mock.patch.object(gemini_agent.run_history, "same_process", return_value=True), redirect_stdout(buf):
            gemini_agent.list_runs(gemini_agent.runs_dir())
        self.assertIn("  question waiting", buf.getvalue())

        buf = io.StringIO()
        with mock.patch.object(gemini_agent.run_history, "same_process", return_value=True), redirect_stdout(buf):
            rc = gemini_agent.say_cmd(argparse.Namespace(name="t1", text="go with option a"))
        self.assertEqual(rc, 0)
        self.assertIn("a question is waiting, so it gets this within 5 seconds as its answer", buf.getvalue())

        sess = FakeSession([])
        with mock.patch.object(gemini_agent, "sh", return_value=(0, "")):
            s = gemini_agent.summary(sess, self.root, 5, 0, [{"n": 1, "reply": "answer"}, {"n": 2, "reply": "none"}])
        self.assertIn("2 questions (1 answered)", s)

        reopened = gemini_agent.continued(self.state, "resuming", "2026-12-09 11:00:00")
        self.assertNotIn("questions", reopened)


class SpinningAndAnnounceTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-1 [P2] {L:checks} Main task. Open.\n"
            "- T-2 [P2] {L:world-rebuild} World task. Open.\n",
            encoding="utf-8",
        )
        self.tree = self.root.parent / ".tw-trees" / "t1"
        (self.tree / "trainworld" / "sim").mkdir(parents=True)
        self.run_dir = gemini_agent.runs_dir() / "a1-new"
        self.run_dir.mkdir(parents=True)
        self.sent = []

    def fake_send(self, msg, tw=None, roles=inbox.ROLES_ORDER):
        self.sent.append((msg, tw, roles))
        return roles[0]

    def test_pump_spinning_counts_current_run_cap_and_pass_reset(self):
        ac = gemini_agent.agent_cargo
        log = ac.runs_log(str(self.tree / "trainworld" / "sim"))

        def log_runs(folder, key, times, rc=101, refused=False):
            with mock.patch.dict(os.environ, {"TW_WORKER_RUN": folder}):
                for _ in range(times):
                    ac.log_run(log, key, rc, 1.0, refused=refused)

        with mock.patch.object(inbox, "send", side_effect=self.fake_send):
            log_runs("a1-old", "foo", ac.RERUN_SOFT)
            self.assertEqual(gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1"), [])
            self.assertEqual(self.sent, [])

            log_runs(self.run_dir.name, "foo", ac.RERUN_SOFT - 1)
            self.assertEqual(gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1"), [])

            log_runs(self.run_dir.name, "foo", 1)
            gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1")
            self.assertEqual(len(self.sent), 1)
            msg, _, roles = self.sent[0]
            self.assertEqual(roles, ("main", "world"))
            self.assertTrue(msg.startswith("[spinning, automatic] a1 (T-1) ran `agent_cargo.py test foo` 3 times"))
            self.assertNotIn("refuses", msg)

            # 4th failure does not repeat; 6th sends once with "refuses".
            log_runs(self.run_dir.name, "foo", 1)
            gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1")
            self.assertEqual(len(self.sent), 1)

            log_runs(self.run_dir.name, "foo", 2)
            gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1")
            self.assertEqual(len(self.sent), 2)
            self.assertIn("6 times", self.sent[1][0])
            self.assertIn("refuses", self.sent[1][0])

            # Refused row does not repeat; pass clears spinning-told.json.
            log_runs(self.run_dir.name, "foo", 1, rc=None, refused=True)
            gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1")
            self.assertEqual(len(self.sent), 2)

            log_runs(self.run_dir.name, "foo", 1, rc=0)
            gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-1")
            self.assertEqual(len(self.sent), 2)
            self.assertEqual(gemini_agent.load_json(self.run_dir / gemini_agent.SPINNING_TOLD, None), [])

            # World task routes to world first, and filter is clipped to 80 chars.
            long_key = "k" * 120
            log_runs(self.run_dir.name, long_key, ac.RERUN_SOFT)
            gemini_agent.pump_spinning(self.run_dir, self.tree, "a1", "T-2")
            self.assertEqual(len(self.sent), 3)
            self.assertEqual(self.sent[2][2], ("world", "main"))
            self.assertIn("k" * gemini_agent.SPINNING_KEY_MAX, self.sent[2][0])
            self.assertNotIn("k" * (gemini_agent.SPINNING_KEY_MAX + 1), self.sent[2][0])

    def test_run_timeout_announces_once_with_report_id_and_no_report_text(self):
        class FakeRunSession:
            def __init__(self, *_a, **_kw):
                self.conversation = None
                self.ended = "timeout"
                self.partial = "secret worker text that must not be sent"
                self.steps = []
                self.turns = 1
                self.busy = False
                self.stop_check = None

            def start(self):
                return 999

            def close(self, grace=20):
                pass

            def note(self, text):
                pass

            def refused(self):
                return []

        a = argparse.Namespace(name="a1", brief="b.md", task="T-1", tree="t1", new_tree=False,
                               model="gemini-4-neon-medium", effort="", game=None, timeout=30,
                               trial=False, run_dir=str(self.run_dir), resume=False, note=None, pool=None)
        with mock.patch.object(gemini_agent.win_pin, "pin_self"), \
                mock.patch.object(gemini_agent, "prepare_run", return_value=("Do T-1.", gemini_agent.GAME_NONE)), \
                mock.patch.object(gemini_agent.run_history, "tree_snapshot", return_value={}), \
                mock.patch.object(gemini_agent.run_history, "changed_since", return_value=[]), \
                mock.patch.object(gemini_agent.agy_session, "ensure_agent"), \
                mock.patch.object(gemini_agent.agy_session, "Session", FakeRunSession), \
                mock.patch.object(gemini_agent.agy_session, "work", return_value=(None, 0)), \
                mock.patch.object(gemini_agent, "close_game"), \
                mock.patch.object(gemini_agent, "release_cores"), \
                mock.patch.object(gemini_agent, "sh", return_value=(0, "")), \
                mock.patch.object(gemini_agent, "release_from_board") as release_board, \
                mock.patch.object(inbox, "send", side_effect=self.fake_send):
            gemini_agent.run(a)

        release_board.assert_not_called()
        state = gemini_agent.load_json(self.run_dir / "state.json", {})
        self.assertEqual(state["status"], "timeout")
        self.assertEqual(len(self.sent), 1)
        msg, _, roles = self.sent[0]
        self.assertEqual(roles, ("main", "world"))
        self.assertTrue(msg.startswith("[report, automatic] a1 (T-1) timeout: " + state["report"]))
        self.assertNotIn("secret worker text", msg)


class ReusedPidTests(unittest.TestCase):
    """T-6092: reused pids read dead?, and stop_runs / close_game never taskkill another process."""

    def setUp(self):
        self.root = testroot.make(self)
        self.run_dir = gemini_agent.runs_dir() / "reused-20261210-1000"
        self.run_dir.mkdir(parents=True)
        self.pid = os.getpid()
        self.real_born = gemini_agent.run_history.born(self.pid)
        self.assertIsNotNone(self.real_born)

    def test_reused_pid_shows_dead_and_stop_does_not_taskkill(self):
        state = {
            "name": "reused", "status": "running", "pid": self.pid, "born": self.real_born - 3600,
            "started": gemini_agent.now(), "tree": "reused", "task": "T-1", "model": "gemini-4-neon-medium",
        }
        gemini_agent.save_json(self.run_dir / "state.json", state)

        rows, _ = gemini_agent.run_rows(gemini_agent.runs_dir(), all_=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "dead?")

        with mock.patch.object(gemini_agent, "TW", self.root), \
                mock.patch.object(gemini_agent, "sh", return_value=(0, "")) as sh, \
                mock.patch.object(gemini_agent, "close_game"), \
                redirect_stdout(io.StringIO()):
            rc = gemini_agent.stop_runs(gemini_agent.runs_dir(), "reused", "gemini", "agy.log", "Gemini")
        self.assertEqual(rc, 0)
        sh.assert_not_called()
        saved = gemini_agent.load_json(self.run_dir / "state.json", {})
        self.assertEqual(saved["status"], "stopped")

    def test_old_record_without_born_stays_running_when_process_preceded_it(self):
        state = {
            "name": "legacy-live", "status": "running", "pid": self.pid,
            "started": gemini_agent.now(), "tree": "legacy-live", "task": "T-1", "model": "gemini-4-neon-medium",
        }
        gemini_agent.save_json(self.run_dir / "state.json", state)
        rows, _ = gemini_agent.run_rows(gemini_agent.runs_dir(), all_=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "running")

    def test_close_game_skips_taskkill_for_wrong_or_missing_vite_born(self):
        for game in (
            {"port": 6150, "vite_pid": self.pid, "vite_born": self.real_born - 3600},
            {"port": 6150, "vite_pid": self.pid},
        ):
            said = []
            with mock.patch.object(gemini_agent, "sh", return_value=(0, "")) as sh:
                gemini_agent.close_game(self.root, game, said.append)
            cmds = [c.args[0][0] for c in sh.call_args_list]
            self.assertNotIn("taskkill", cmds)
            self.assertTrue(any("not running, or not the process this run started" in s for s in said), said)

    def test_close_game_taskkills_matching_vite_born(self):
        said = []
        game = {"port": 6150, "vite_pid": self.pid, "vite_born": self.real_born}
        with mock.patch.object(gemini_agent, "sh", return_value=(0, "")) as sh:
            gemini_agent.close_game(self.root, game, said.append)
        cmds = [c.args[0] for c in sh.call_args_list]
        self.assertIn(["taskkill", "/F", "/T", "/PID", str(self.pid)], cmds)

    def test_close_other_games_stops_only_own_tree_and_skips_hosted_port(self):
        pdir = self.root / "tw-play"
        pdir.mkdir()
        said = []
        with mock.patch.object(gemini_agent, "play_dir", return_value=pdir), \
                mock.patch.object(gemini_agent, "sh") as sh:
            self.assertEqual(gemini_agent.close_other_games(self.root, 6104, said.append), [])
            sh.assert_not_called()

        (pdir / "6161.json").write_text("{}", encoding="utf-8")
        tree = self.root / "tree, a"
        other_tree = self.root / "other"
        status_out = "\n".join([
            f":6104 nyc ready, pid 10, 3 cores, since 7:35:56 AM, tree {tree}",
            f":6161 nyc waiting-core, pid 11, 2 cores, since 7:46:41 AM, tree {tree}",
            f":6162 my, save.save ready, pid 12, 2 cores, since 7:47:00 AM, tree {str(tree).upper()}",
            f":6178 nyc ready, pid 13, 3 cores, since 7:26:58 AM, tree {other_tree}",
        ])

        def fake_sh(cmd, cwd=None, timeout=600):
            if cmd[-1] == "status":
                return 0, status_out
            if cmd[-1] == "6161":
                return 0, '{"ok":true}'
            if cmd[-1] == "6162":
                return 1, "cannot verify"
            raise AssertionError(f"unexpected cmd {cmd}")

        with mock.patch.object(gemini_agent, "play_dir", return_value=pdir), \
                mock.patch.object(gemini_agent, "sh", side_effect=fake_sh) as sh:
            res = gemini_agent.close_other_games(tree, 6104, said.append)
        self.assertEqual(res, [(6161, True), (6162, False)])
        stopped = [c.args[0][-1] for c in sh.call_args_list if "stop" in c.args[0]]
        self.assertEqual(stopped, ["6161", "6162"])


class InterruptTests(unittest.TestCase):
    """T-6194: unread messages interrupt a running worker at the first quiet moment, in the same conversation."""

    def setUp(self):
        self.root = testroot.make(self)
        self.run_dir = gemini_agent.runs_dir() / "w1-20261211-1600"
        self.run_dir.mkdir(parents=True)
        self.tree = gemini_agent.trees_dir() / "w1"
        self.tree.mkdir(parents=True)

    def append_msg(self, text, at="2026-12-11 16:05:00"):
        with open(self.run_dir / gemini_agent.MESSAGES, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"at": at, "text": text}) + "\n")

    def run_with_fakes(self, work_fn, times_fn=None, *, resume=False):
        sessions = []

        class FakeRunSession:
            def __init__(self, *_a, **kw):
                self.conversation = kw.get("conversation")
                self.agent = kw.get("agent")
                self.ended = None
                self.partial = ""
                self.steps = []
                self.turns = 0
                self.busy = False
                self.stop_check = None
                self.notes = []
                self.closed_grace = []
                self.sent = []
                sessions.append(self)

            def start(self):
                return 1000 + len(sessions)

            def note(self, text):
                self.notes.append(text)

            def close(self, grace=20):
                self.closed_grace.append(grace)

            def refused(self):
                return []

        a = argparse.Namespace(name="w1", brief="b.md", task="T-1", tree="w1", new_tree=False,
                               model="gemini-4-neon-medium", effort="", game=None, timeout=30,
                               trial=False, run_dir=str(self.run_dir), resume=resume, note=None, pool=None)
        patches = [
            mock.patch.object(gemini_agent.win_pin, "pin_self"),
            mock.patch.object(gemini_agent, "prepare_run", return_value=("Do T-1.", gemini_agent.GAME_NONE)),
            mock.patch.object(gemini_agent.run_history, "tree_snapshot", return_value={}),
            mock.patch.object(gemini_agent.run_history, "changed_since", return_value=[]),
            mock.patch.object(gemini_agent.agy_session, "ensure_agent"),
            mock.patch.object(gemini_agent.agy_session, "Session", FakeRunSession),
            mock.patch.object(gemini_agent.agy_session, "work", side_effect=work_fn),
            mock.patch.object(gemini_agent, "pump_spinning"),
            mock.patch.object(gemini_agent, "close_game"),
            mock.patch.object(gemini_agent, "sh", return_value=(0, "")),
            mock.patch.object(gemini_agent, "release_from_board"),
            mock.patch.object(worker_messages, "ASK_ROUNDS", 0),
            mock.patch.object(inbox, "send", return_value="main"),
        ]
        if times_fn is not None:
            patches.append(mock.patch.object(gemini_agent.worker_clock, "times", side_effect=times_fn))
        from contextlib import ExitStack
        with ExitStack() as stack, mock.patch.object(gemini_agent, "release_cores") as release:
            for p in patches:
                stack.enter_context(p)
            gemini_agent.run(a)
        release.assert_called_once_with(a.tree, mock.ANY)
        return sessions

    @mock.patch.object(gemini_agent.brief, "closing_lines", return_value=[])
    def test_resume_old_conversation(self, closing):
        path = self.run_dir / "state.json"
        old = dict(name="w1", tree="w1", task="T-1", status="stopped", conversation="old",
                   changed=["old.py"], messages_delivered=1, trial=True, timeout=15, effort="high",
                   questions=[{"n": 1, "sent_to": "main"}])
        gemini_agent.save_json(path, old)
        pending = {"n": 1, "text": "Which fruit?"}
        gemini_agent.save_json(self.run_dir / question.QUESTION, pending)
        self.append_msg("already read")
        (self.run_dir / "steps.txt").write_text("previous", encoding="utf-8")

        def work(sess, prompt, marker, deadline, **kwargs):
            return {"response": "Complete.\nFate: done\n" + marker}, 0

        sessions = self.run_with_fakes(work, resume=True)
        self.assertEqual(sessions[0].conversation, "old")
        state = gemini_agent.load_json(path, {})
        self.assertEqual(set(state), (set(old) - {"messages_delivered", "questions"}) |
                         {"pid", "born", "resumed", "idle_s", "continued", "ended", "report"})
        self.assertFalse((self.run_dir / question.QUESTION).exists())
        self.assertEqual(gemini_agent.load_json(self.run_dir / "question-1.json", {}), pending)
        self.assertEqual(state["pid"], os.getpid())
        self.assertEqual(state["effort"], "high")
        self.assertEqual(state["status"], "done")
        self.assertTrue(state["trial"])
        self.assertEqual(state["changed"], ["old.py"])
        self.assertEqual(state["timeout"], 30)
        self.assertEqual(state["continued"][0]["after"], "stopped")
        self.assertEqual(worker_messages.delivered(self.run_dir, state), 1)
        self.assertEqual((self.run_dir / "steps-1.txt").read_text(encoding="utf-8"), "previous")
        self.assertTrue((self.run_dir / "steps.txt").exists())

    def test_message_waits_for_idle_then_restarts_same_conversation(self):
        checks = []
        delivered_before_second_turn = []

        def fake_work(sess, prompt, marker, _deadline, **_kw):
            sess.sent.append(prompt)
            if len(delivered_before_second_turn) == 0 and sess.conversation is None:
                self.append_msg("stop patching and read the spec")
                # Before init (no conversation): must not interrupt.
                checks.append(("no_conv", sess.stop_check()))
                sess.conversation = "conv-123"
                # While a tool step is ACTIVE (busy): must not interrupt.
                sess.busy = True
                checks.append(("busy", sess.stop_check()))
                # Once the tool step is DONE (not busy): interrupts.
                sess.busy = False
                checks.append(("idle", sess.stop_check()))
                sess.steps.append({"name": "run_command", "args": "git status", "state": "DONE", "error": ""})
                sess.turns = 2
                sess.ended = "stopped"
                return None, 0
            state_now = gemini_agent.load_json(self.run_dir / "state.json", {})
            delivered_before_second_turn.append(worker_messages.delivered(self.run_dir, state_now))
            # Second session's first stop_check must not loop on the already-delivered message.
            checks.append(("second_turn_check", sess.stop_check()))
            return {"response": "acted on message\n" + marker}, 0

        sessions = self.run_with_fakes(fake_work)
        self.assertEqual(checks, [("no_conv", False), ("busy", False), ("idle", True), ("second_turn_check", False)])
        self.assertEqual(len(sessions), 2)
        s1, s2 = sessions
        self.assertEqual(s1.closed_grace, [0])
        self.assertEqual(s1.notes, [])
        self.assertEqual(s2.conversation, "conv-123")
        self.assertEqual(s2.turns, 2)
        self.assertEqual(len(s2.steps), 1)
        self.assertEqual(delivered_before_second_turn, [1])
        self.assertEqual(len(s2.sent), 1)
        self.assertIn("stop patching and read the spec", s2.sent[0])
        self.assertIn(gemini_agent.INTERRUPTED, s2.sent[0])
        self.assertEqual(s2.notes, ["orchestrator message 1: stop patching and read the spec"])
        state = gemini_agent.load_json(self.run_dir / "state.json", {})
        self.assertEqual(state["status"], "done")
        self.assertEqual(worker_messages.delivered(self.run_dir, state), 1)

    def test_two_messages_go_in_one_turn(self):
        def fake_work(sess, prompt, marker, _deadline, **_kw):
            sess.sent.append(prompt)
            if sess.conversation is None:
                sess.conversation = "conv-two"
                self.append_msg("first note", at="2026-12-11 16:05:00")
                self.append_msg("second note", at="2026-12-11 16:05:05")
                self.assertTrue(sess.stop_check())
                sess.ended = "stopped"
                return None, 0
            return {"response": "done\n" + marker}, 0

        sessions = self.run_with_fakes(fake_work)
        self.assertEqual(len(sessions), 2)
        self.assertIn("first note", sessions[1].sent[0])
        self.assertIn("second note", sessions[1].sent[0])
        self.assertIn(gemini_agent.INTERRUPTED, sessions[1].sent[0])
        state = gemini_agent.load_json(self.run_dir / "state.json", {})
        self.assertEqual(worker_messages.delivered(self.run_dir, state), 2)

    def test_warn_and_message_together_give_one_turn_with_both(self):
        def fake_work(sess, prompt, marker, _deadline, **_kw):
            sess.sent.append(prompt)
            if sess.conversation is None:
                sess.conversation = "conv-both"
                self.append_msg("finish up the test only")
                self.assertTrue(sess.stop_check())
                sess.ended = "stopped"
                return None, 0
            # Neither warn nor message should re-trigger on the restarted session.
            self.assertFalse(sess.stop_check())
            return {"response": "done\n" + marker}, 0

        # warn_at is already in the past, until is in the future.
        sessions = self.run_with_fakes(fake_work, times_fn=lambda t0, _m: (t0 - 10, t0 + 600, t0 + 900))
        self.assertEqual(len(sessions), 2)
        sent = sessions[1].sent[0]
        self.assertIn("finish up the test only", sent)
        self.assertIn("Time warning:", sent)
        self.assertIn(gemini_agent.INTERRUPTED, sent)
        state = gemini_agent.load_json(self.run_dir / "state.json", {})
        self.assertEqual(worker_messages.delivered(self.run_dir, state), 1)

    def test_past_limit_message_does_not_restart_and_footer_notes_undelivered(self):
        def fake_work(sess, prompt, marker, _deadline, **_kw):
            sess.sent.append(prompt)
            if sess.agent == gemini_agent.AGENT:
                sess.conversation = "conv-limit"
                self.append_msg("too late")
                self.assertTrue(sess.stop_check())
                sess.ended = "stopped"
                return None, 0
            return {"response": "scribe wrap-up\n" + marker}, 0

        # until is already in the past, so limit fires instead of message.
        sessions = self.run_with_fakes(fake_work, times_fn=lambda t0, _m: (t0 - 60, t0 - 1, t0 + 300))
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0].agent, gemini_agent.AGENT)
        self.assertEqual(sessions[1].agent, gemini_agent.SCRIBE)
        self.assertNotIn("too late", sessions[1].sent[0])
        report_text = (self.run_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("1 message not delivered", report_text)
        state = gemini_agent.load_json(self.run_dir / "state.json", {})
        self.assertEqual(worker_messages.delivered(self.run_dir, state), 0)


if __name__ == "__main__":
    unittest.main()
