"""board/actions.py: owner routing, direct announcements, quiet/repeat timers, handoff listing, and ask/message roles (T-6034).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/board/test_actions.py
"""
import io
import json
import os
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import testroot  # noqa: E402
import actions  # noqa: E402
import asks  # noqa: E402
import handoff  # noqa: E402
import tell  # noqa: E402


def stamp(ago):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - ago))


class FakeTimer:
    def __init__(self, delay, fn):
        self.delay = delay
        self.fn = fn
        self.started = False
        self.cancelled = False
        self.fired = False
        self.daemon = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if self.cancelled or self.fired:
            return
        self.fired = True
        self.fn()


class ActionsTest(unittest.TestCase):
    W = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    T = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def setUp(self):
        self.root = testroot.make(self)
        self.inbox = self.root / "notes" / "board-inbox.jsonl"
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-100 [P2] {L:world-rebuild} Rebuild Spain. Open.\n"
            "- T-200 [P2] {L:checks} Fix board watch. Open.\n",
            encoding="utf-8",
        )
        (self.root / "notes" / "handoff.md").write_text(
            f"# Handoff\nOrchestrator: session {self.T}, name main-orch\n", encoding="utf-8")
        (self.root / "notes" / "handoff-world.md").write_text(
            f"# World\nOrchestrator: session {self.W}, name world-orch\n", encoding="utf-8")
        self.timers = []
        self.sent = []
        self.send_result = "ok"

    def make_timer(self, delay, fn):
        t = FakeTimer(delay, fn)
        self.timers.append(t)
        return t

    def live_timers(self):
        return [t for t in self.timers if t.started and not t.cancelled and not t.fired]

    def fake_send(self, text, tw=None, roles=None):
        self.sent.append((text, roles))
        if self.send_result == "ok":
            return roles[0] if roles else "main"
        return self.send_result

    def add(self, **row):
        with open(self.inbox, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def announcer(self):
        return actions.Announcer(self.inbox, self.root, timer=self.make_timer)

    def test_owner_routing(self):
        (self.root / "notes" / "asks.json").write_text(json.dumps([
            {"id": "a-2026-12-10-1", "title": "World ask", "text": "?", "since": "2026-12-10", "by": "w", "role": "world"},
            {"id": "a-2026-12-10-2", "title": "Main ask", "text": "?", "since": "2026-12-10", "by": "m"},
        ]), encoding="utf-8")
        (self.root / "notes" / "asks-log.jsonl").write_text(
            json.dumps({"event": "add", "id": "a-2026-12-09-1", "role": "world"}) + "\n", encoding="utf-8")
        (self.root / "notes" / "orch-messages.jsonl").write_text(
            json.dumps({"id": "m-2026-12-10-1", "text": "hi", "role": "world"}) + "\n"
            + json.dumps({"id": "m-2026-12-10-2", "text": "hi"}) + "\n",
            encoding="utf-8",
        )
        ctx = actions.owner_context(self.root)
        self.assertEqual(actions.owner({"type": "answer", "task": "T-100"}, *ctx), "world")
        self.assertEqual(actions.owner({"type": "reorder", "line": "new-countries"}, *ctx), "world")
        self.assertEqual(actions.owner({"type": "ask-answer", "ask": "a-2026-12-10-1"}, *ctx), "world")
        self.assertEqual(actions.owner({"type": "ask-answer", "ask": "a-2026-12-09-1"}, *ctx), "world")
        self.assertEqual(actions.owner({"type": "orch-reply", "reply_to": "m-2026-12-10-1"}, *ctx), "world")
        self.assertEqual(actions.owner({"type": "answer", "task": "T-200"}, *ctx), "main")
        self.assertEqual(actions.owner({"type": "pad-send", "text": "notes"}, *ctx), "main")
        self.assertEqual(actions.owner({"type": "text-ack"}, *ctx), "main")
        self.assertEqual(actions.owner({"type": "ask-answer", "ask": "a-2026-12-10-2"}, *ctx), "main")
        self.assertEqual(actions.owner({"type": "orch-reply", "reply_to": "m-2026-12-10-2"}, *ctx), "main")

    def test_task_roles(self):
        self.assertEqual(actions.task_roles(self.root, "T-100"), ("world", "main"))
        self.assertEqual(actions.task_roles(self.root, "T-200,T-100"), ("world", "main"))
        self.assertEqual(actions.task_roles(self.root, "T-200"), ("main", "world"))
        self.assertEqual(actions.task_roles(self.root, "T-999"), ("main", "world"))
        self.assertEqual(actions.task_roles(self.root, None), ("main", "world"))
        self.assertEqual(actions.task_roles(self.root, ""), ("main", "world"))

    def test_immediate_actions_announce_at_once_by_owner(self):
        ann = self.announcer()
        with mock.patch.object(actions.inbox, "send", side_effect=self.fake_send):
            for kind, extra, why in (
                ("send-now", {}, "send now"),
                ("pad-send", {"text": "filed"}, "scratch pad"),
                ("orch-reply", {"reply_to": "m-1", "text": "ok"}, "orch reply"),
            ):
                self.inbox.write_text("", encoding="utf-8")
                self.sent.clear()
                self.timers.clear()
                self.add(type="answer", task="T-100", id="a1", at=stamp(5))
                self.add(type="comment", task="T-200", id="a2", at=stamp(5))
                row = self.add(type=kind, id="a3", at=stamp(0), **extra)
                ann.posted(row)
                live = self.live_timers()
                self.assertEqual(len(live), 1)
                self.assertEqual(live[0].delay, 0)
                live[0].fire()
                self.assertEqual(len(self.sent), 2)
                self.assertEqual(self.sent[0][1], ("world", "main"))
                self.assertIn(f"batch ready ({why}): 1 pending: a1", self.sent[0][0])
                self.assertEqual(self.sent[1][1], ("main", "world"))
                expected_main = "1 pending: a2" if kind == "send-now" else "2 pending: a2, a3"
                self.assertIn(f"batch ready ({why}): {expected_main}", self.sent[1][0])

    def test_quiet_coalesces_comments_into_one_180s_timer(self):
        ann = self.announcer()
        with mock.patch.object(actions.inbox, "send", side_effect=self.fake_send):
            r1 = self.add(type="comment", task="T-200", id="a1", at=stamp(10))
            ann.posted(r1)
            r2 = self.add(type="comment", task="T-200", id="a2", at=stamp(0))
            ann.posted(r2)
            live = self.live_timers()
            self.assertEqual(len(live), 1)
            self.assertEqual(live[0].delay, actions.QUIET_S)
            self.assertEqual(self.sent, [])
            live[0].fire()
            self.assertEqual(len(self.sent), 1)
            self.assertIn("batch ready (idle 3 min): 2 pending: a1, a2", self.sent[0][0])

    def test_repeat_arms_900s_when_delivered_and_stops_when_handled_or_backlogged(self):
        ann = self.announcer()
        with mock.patch.object(actions.inbox, "send", side_effect=self.fake_send):
            self.add(type="comment", task="T-200", id="a1", at=stamp(10))
            ann.announce("send now")
            live = self.live_timers()
            self.assertEqual(len(live), 1)
            self.assertEqual(live[0].delay, actions.REPEAT_S)
            live[0].fire()
            self.assertIn("still unhandled after 15 min", self.sent[-1][0])

            # All handled -> repeat fires and arms nothing.
            self.add(handled="a1", by="main-orch", at=stamp(0))
            live = self.live_timers()
            self.assertEqual(len(live), 1)
            live[0].fire()
            self.assertEqual(self.live_timers(), [])

            # Backlog (send returns None) -> arms nothing.
            self.send_result = None
            self.add(type="comment", task="T-200", id="a2", at=stamp(0))
            ann.announce("send now")
            self.assertEqual(self.live_timers(), [])

    def test_started_announces_only_when_pending(self):
        ann = self.announcer()
        with mock.patch.object(actions.inbox, "send", side_effect=self.fake_send):
            ann.started()
            self.assertEqual(self.sent, [])
            self.add(type="comment", task="T-200", id="a1", at=stamp(10))
            ann.started()
            self.assertEqual(len(self.sent), 1)
            self.assertIn("batch ready (server start): 1 pending: a1", self.sent[0][0])

    def test_ids_only_never_includes_her_text(self):
        ann = self.announcer()
        with mock.patch.object(actions.inbox, "send", side_effect=self.fake_send):
            self.add(type="comment", task="T-200", text="publish now", id="a1", at=stamp(0))
            ann.announce("send now")
            self.assertEqual(len(self.sent), 1)
            self.assertNotIn("publish now", self.sent[0][0])

    def test_handoff_lists_unhandled_with_age_and_world_tag(self):
        out = []
        handoff.section_actions(str(self.root), out)
        self.assertEqual(out, ["unhandled board actions: none"])
        (self.root / "notes" / "asks.json").write_text(json.dumps([
            {"id": "q-w", "title": "W", "text": "?", "since": "2026-12-10", "by": "w", "role": "world"},
        ]), encoding="utf-8")
        self.add(type="ask-answer", ask="q-1", text="any\nshore", id="a1", at=stamp(7200))
        self.add(type="ask-answer", ask="q-w", text="world\nshore", id="a4", at=stamp(7200))
        self.add(type="send-now", id="a2", at=stamp(7200))
        self.add(type="comment", id="a3", at=stamp(7200))
        self.add(handled="a3", by="o")
        out = []
        with redirect_stdout(io.StringIO()):
            handoff.section_actions(str(self.root), out)
        self.assertEqual(out[1:], [
            "  a1 ask-answer, 2.0 h old: q-1 any shore",
            "  a4 ask-answer (world data), 2.0 h old: q-w world shore",
        ])

    def test_asks_and_tell_record_session_role(self):
        s = asks.Store(str(self.root))
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": self.W}), redirect_stdout(io.StringIO()):
            self.assertEqual(asks.cmd_add(s, SimpleNamespace(title="Spain fit", text="ok?", by="w", new=True)), 0)
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": ""}), redirect_stdout(io.StringIO()):
            self.assertEqual(asks.cmd_add(s, SimpleNamespace(title="Button colour", text="blue?", by="m", new=True)), 0)
        stored_asks = s.asks()
        self.assertEqual(stored_asks[0].get("role"), "world")
        self.assertNotIn("role", stored_asks[1])

        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": self.W}), redirect_stdout(io.StringIO()):
            self.assertEqual(
                tell.cmd_send(str(self.root), SimpleNamespace(sender="w", file="", message="world hi", title="", need=False)),
                0,
            )
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": ""}), redirect_stdout(io.StringIO()):
            self.assertEqual(
                tell.cmd_send(str(self.root), SimpleNamespace(sender="m", file="", message="main hi", title="", need=False)),
                0,
            )
        msg_rows = tell.read_rows(tell.messages_path(self.root))
        self.assertEqual(msg_rows[0].get("role"), "world")
        self.assertNotIn("role", msg_rows[1])

    def test_watch_cli_pending_includes_owner_and_handled_marks(self):
        import watch
        self.add(type="answer", task="T-100", id="a1", at=stamp(5))
        self.add(type="comment", task="T-200", id="a2", at=stamp(5))
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch.object(
            sys, "argv", ["watch.py", "pending", "--inbox", str(self.inbox), "--root", str(self.root)]
        ):
            watch.main()
        got = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual([(r["id"], r["owner"]) for r in got], [("a1", "world"), ("a2", "main")])

        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch.object(
            sys, "argv", ["watch.py", "handled", "a1", "--by", "world-orch", "--inbox", str(self.inbox), "--root", str(self.root)]
        ):
            watch.main()
        self.assertIn("marked 1 handled", buf.getvalue())
        self.assertEqual([r["id"] for r in actions.state(self.inbox)[0]], ["a2"])

    def test_serve_inbox_announcer_wires_twboard(self):
        maps_root = str(HERE.parents[1])
        if maps_root not in sys.path:
            sys.path.insert(0, maps_root)
        import serve
        with mock.patch.dict(serve.INBOX_ANNOUNCERS, {}, clear=True):
            ann = serve.inbox_announcer("twboard")
            self.assertIsInstance(ann, actions.Announcer)
            self.assertEqual(ann.inbox, serve.HERE / serve.INBOXES["twboard"])
            self.assertEqual(ann.root, serve.HERE / "trainworld")
            self.assertIsNone(serve.inbox_announcer("other"))

    def test_serve_script_loop_runs_the_watch_tick_without_a_window(self):
        maps_root = str(HERE.parents[1])
        if maps_root not in sys.path:
            sys.path.insert(0, maps_root)
        import serve

        class Stop(Exception):
            pass

        with mock.patch.object(serve.subprocess, "run") as run, mock.patch.object(serve.time, "sleep", side_effect=Stop):
            with self.assertRaises(Stop):
                serve.script_loop(serve.WATCH_SCRIPT, ["tick"], 60, 1800)
        cmd, kw = run.call_args[0][0], run.call_args[1]
        self.assertEqual(cmd[1:], [str(serve.WATCH_SCRIPT), "tick"])
        self.assertEqual(kw["timeout"], 1800)
        self.assertEqual(kw["creationflags"], getattr(serve.subprocess, "CREATE_NO_WINDOW", 0))

    def test_serve_on_another_port_starts_no_watch_loop(self):
        maps_root = str(HERE.parents[1])
        if maps_root not in sys.path:
            sys.path.insert(0, maps_root)
        import serve
        started = []

        class FakeThread:
            def __init__(self, target=None, args=(), daemon=None):
                started.append(args[0] if args else target)

            def start(self):
                pass

        class StopServe(Exception):
            pass

        httpd = mock.MagicMock()
        httpd.__enter__.side_effect = StopServe
        for port in (8801, 8800):
            started.clear()
            with mock.patch.object(serve.threading, "Thread", FakeThread), \
                    mock.patch.object(serve, "Server", return_value=httpd), \
                    mock.patch.object(serve, "INBOX_ANNOUNCE", []), mock.patch.object(serve, "PORT", serve.PORT):
                with self.assertRaises(StopServe):
                    serve.serve(port)
            self.assertIn(serve.HISTORY_SCRIPT, started)
            self.assertEqual(serve.WATCH_SCRIPT in started, port == 8800)


if __name__ == "__main__":
    unittest.main()
