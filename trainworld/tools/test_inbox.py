"""tools/inbox.py: recording an orchestrator's pipe, sending auth+user in one write, fallback and unsent backlog (T-6002).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_inbox.py
"""
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testroot  # noqa: E402
import inbox  # noqa: E402


class Inbox(unittest.TestCase):
    W = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    T = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    X = "cccccccc-cccc-cccc-cccc-cccccccccccc"

    def setUp(self):
        self.root = testroot.make(self)
        (self.root / "notes" / "handoff.md").write_text(
            f"# Handoff\nOrchestrator: session {self.T}, name main-orch\n", encoding="utf-8")
        (self.root / "notes" / "handoff-world.md").write_text(
            f"# World\nOrchestrator: session {self.W} (app local_abc), name world-orch\n", encoding="utf-8")
        self.idir = inbox.inbox_dir()
        self.idir.mkdir(parents=True, exist_ok=True)
        # Tests use temp files inside the testroot instead of real named pipes.
        p = mock.patch.object(inbox, "PIPE_PREFIX", str(self.idir))
        p.start()
        self.addCleanup(p.stop)

    def make_pipe_file(self, name):
        p = self.idir / name
        p.write_bytes(b"")
        return p

    def test_inbox_dir_outside_maps_root_in_live_mode(self):
        import twpaths
        fake_home = str(self.root / "fake-home")
        with mock.patch.dict(os.environ, {twpaths.OVERRIDE: "", "USERPROFILE": fake_home}), \
                mock.patch.object(twpaths, "in_test", return_value=False):
            got = inbox.inbox_dir()
        self.assertEqual(got, Path(fake_home) / inbox.INBOX_DIR_NAME)

    def test_record_only_for_the_line_session(self):
        pipe = self.make_pipe_file("pipe-world.bin")
        # Session on no Orchestrator line -> writes nothing.
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.X,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-x",
        }):
            self.assertEqual(inbox.record(), [])
        self.assertFalse((self.idir / "inbox-world.json").exists())
        self.assertFalse((self.idir / "inbox-main.json").exists())

        # Missing token env var -> writes nothing even for a live orchestrator.
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "",
        }):
            self.assertEqual(inbox.record(), [])
        self.assertFalse((self.idir / "inbox-world.json").exists())

        # World orchestrator with all three env vars -> writes inbox-world.json only.
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-w",
        }):
            self.assertEqual(inbox.record(), [])
        rec = json.loads((self.idir / "inbox-world.json").read_text(encoding="utf-8"))
        self.assertEqual((rec["sid"], rec["pipe"], rec["token"]), (self.W, str(pipe), "tok-w"))
        self.assertFalse((self.idir / "inbox-main.json").exists())

    def test_send_payload_one_write(self):
        pipe = self.make_pipe_file("pipe-world.bin")
        (self.idir / "inbox-world.json").write_text(json.dumps({
            "sid": self.W, "pipe": str(pipe), "token": "tok-123", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        writes = []
        real_open = open

        class CountingFile:
            def __init__(self, f):
                self._f = f
            def write(self, data):
                writes.append(data)
                return self._f.write(data)
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return self._f.__exit__(*a)

        def fake_open(path, mode="r", *args, **kw):
            f = real_open(path, mode, *args, **kw)
            return CountingFile(f) if str(path) == str(pipe) else f

        with mock.patch("builtins.open", side_effect=fake_open):
            got = inbox.send("[rebuildq, automatic] j1 (T-1) failed: \"exit 1\"")
        self.assertEqual(got, "world")
        self.assertEqual(len(writes), 1)
        expected = (json.dumps({"type": "auth", "token": "tok-123"}) + "\n"
                    + json.dumps({"type": "user", "message": {"role": "user", "content": "[rebuildq, automatic] j1 (T-1) failed: \"exit 1\""}})
                    + "\n").encode("utf-8")
        self.assertEqual(pipe.read_bytes(), expected)

    def test_send_skips_stale_sid_not_matching_handoff(self):
        stale_pipe = self.make_pipe_file("pipe-old-world.bin")
        main_pipe = self.make_pipe_file("pipe-main.bin")
        # inbox-world.json holds old session X while handoff-world.md names W -> must skip stale world pipe.
        (self.idir / "inbox-world.json").write_text(json.dumps({
            "sid": self.X, "pipe": str(stale_pipe), "token": "tok-old", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        (self.idir / "inbox-main.json").write_text(json.dumps({
            "sid": self.T, "pipe": str(main_pipe), "token": "tok-m", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        self.assertEqual(inbox.send("[rebuildq, automatic] j1 failed"), "main")
        self.assertEqual(stale_pipe.read_bytes(), b"")
        self.assertIn("[rebuildq, automatic] j1 failed", main_pipe.read_text(encoding="utf-8"))

    def test_send_falls_back_then_unsent(self):
        # Corrupt world inbox -> falls back to main with the pass-it-on note.
        (self.idir / "inbox-world.json").write_text("{corrupt", encoding="utf-8")
        main_pipe = self.make_pipe_file("pipe-main.bin")
        (self.idir / "inbox-main.json").write_text(json.dumps({
            "sid": self.T, "pipe": str(main_pipe), "token": "tok-m", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        self.assertEqual(inbox.send("[rebuildq, automatic] j1 failed"), "main")
        lines = main_pipe.read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[0]), {"type": "auth", "token": "tok-m"})
        content = json.loads(lines[1])["message"]["content"]
        self.assertIn("[rebuildq, automatic] j1 failed", content)
        self.assertIn(inbox.FALLBACK_NOTE.format("world-data"), content)

        # Both pipes missing -> appends to inbox-unsent.jsonl.
        (self.idir / "inbox-main.json").write_text(json.dumps({
            "sid": self.T, "pipe": str(self.idir / "no-such-pipe"), "token": "tok-m",
        }), encoding="utf-8")
        # backlog=False returns None without writing inbox-unsent.jsonl.
        self.assertIsNone(inbox.send("[watch, automatic] idle: test", roles=("main",), backlog=False))
        self.assertFalse((self.idir / "inbox-unsent.jsonl").exists())

        self.assertIsNone(inbox.send("[rebuildq, automatic] j2 failed"))
        unsent = (self.idir / "inbox-unsent.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(unsent), 1)
        self.assertEqual(json.loads(unsent[0])["text"], "[rebuildq, automatic] j2 failed")

    def test_send_never_raises_and_prints_to_stderr_on_backlog_failure(self):
        err = io.StringIO()
        with mock.patch.object(inbox.shared_lock, "held", side_effect=OSError("disk full")), \
                mock.patch.object(sys, "stderr", err):
            got = inbox.send("[rebuildq, automatic] j9 failed")
        self.assertIsNone(got)
        self.assertIn("disk full", err.getvalue())
        self.assertIn("[rebuildq, automatic] j9 failed", err.getvalue())

    def test_non_pipe_path_and_int_fd_refused(self):
        regular = self.idir / "important.txt"
        regular.write_text("keep me", encoding="utf-8")
        with mock.patch.object(inbox, "PIPE_PREFIX", "\\\\.\\pipe\\"):
            with self.assertRaises(OSError):
                inbox._post(str(regular), "tok", "hi")
            with self.assertRaises(OSError):
                inbox._post(1, "tok", "hi")
        self.assertEqual(regular.read_text(encoding="utf-8"), "keep me")

    def test_record_flushes_unsent_outside_lock_and_no_double_send_on_unlink_fail(self):
        # Queue two unsent messages.
        self.assertIsNone(inbox.send("[rebuildq, automatic] j1 failed"))
        self.assertIsNone(inbox.send("[rebuildq, automatic] j2 faulted"))
        unsent_path = self.idir / "inbox-unsent.jsonl"
        sending_path = self.idir / "inbox-unsent.sending"
        self.assertTrue(unsent_path.exists())

        # Flush failure: returns backlog lines and keeps .sending for retry.
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(self.idir / "missing-pipe"),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-w",
        }):
            leftover = inbox.record()
        self.assertEqual(leftover, ["[rebuildq, automatic] j1 failed", "[rebuildq, automatic] j2 faulted"])
        self.assertTrue(sending_path.exists())

        # Flush success: sends outside the inbox lock, starts with MSG_PREFIX, and even if unlink fails,
        # truncating .sending prevents a second record() from re-sending.
        pipe = self.make_pipe_file("pipe-world.bin")
        lock_held_during_post = []
        real_post = inbox._post

        def spy_post(p, tok, txt):
            lock_held_during_post.append(inbox.shared_lock.is_held("inbox", root=self.root))
            return real_post(p, tok, txt)

        real_unlink = Path.unlink
        def fail_sending_unlink(path_self, *a, **kw):
            if path_self == sending_path:
                raise PermissionError("locked")
            return real_unlink(path_self, *a, **kw)

        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-w",
        }), mock.patch.object(inbox, "_post", side_effect=spy_post), \
                mock.patch.object(Path, "unlink", fail_sending_unlink):
            leftover = inbox.record()
        self.assertEqual(leftover, [])
        self.assertEqual(lock_held_during_post, [False])
        lines = pipe.read_text(encoding="utf-8").splitlines()
        content = json.loads(lines[1])["message"]["content"]
        self.assertTrue(content.startswith(inbox.BACKLOG_HEAD))
        self.assertIn("[rebuildq, automatic] j1 failed", content)
        self.assertIn("[rebuildq, automatic] j2 faulted", content)

        # Second record() must NOT re-send even though sending_path was not unlinked.
        pipe.write_bytes(b"")
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-w",
        }):
            self.assertEqual(inbox.record(), [])
        self.assertEqual(pipe.read_bytes(), b"")

    def test_worker_env_and_spawn_detached_strip_inbox_vars(self):
        import gemini_agent
        base = {
            "CLAUDE_CODE_MESSAGING_SOCKET": r"\\.\pipe\claude-secret",
            "CLAUDE_CODE_MESSAGING_TOKEN": "secret-token",
            "KEEP_ME": "1",
        }
        env = gemini_agent.worker_env(self.root / "run", self.root / "tree", base=base)
        self.assertNotIn("CLAUDE_CODE_MESSAGING_SOCKET", env)
        self.assertNotIn("CLAUDE_CODE_MESSAGING_TOKEN", env)
        self.assertEqual(env["KEEP_ME"], "1")

        # spawn_detached strips inbox vars from the runner process (and its Vite/cargo children).
        run_dir = self.root / "detached-run"
        run_dir.mkdir(parents=True, exist_ok=True)
        seen_envs = []
        with mock.patch.dict(os.environ, base), \
                mock.patch.object(gemini_agent.subprocess, "Popen", side_effect=lambda *a, **kw: seen_envs.append(kw.get("env") or {})):
            gemini_agent.spawn_detached(run_dir, ["python", "x.py"])
        self.assertEqual(len(seen_envs), 1)
        self.assertNotIn("CLAUDE_CODE_MESSAGING_SOCKET", seen_envs[0])
        self.assertNotIn("CLAUDE_CODE_MESSAGING_TOKEN", seen_envs[0])
        self.assertEqual(seen_envs[0]["KEEP_ME"], "1")

    def test_handoff_record_inbox_survives_bad_utf8_handoff_file(self):
        import handoff
        (self.root / "notes" / "handoff-world.md").write_bytes(b"\xff\xfe bad utf8")
        pipe = self.make_pipe_file("pipe-world.bin")
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-w",
        }):
            self.assertEqual(handoff._record_inbox(self.root), [])

    def test_send_roles_order(self):
        world_pipe = self.make_pipe_file("pipe-world.bin")
        main_pipe = self.make_pipe_file("pipe-main.bin")
        (self.idir / "inbox-world.json").write_text(json.dumps({
            "sid": self.W, "pipe": str(world_pipe), "token": "tok-w", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        (self.idir / "inbox-main.json").write_text(json.dumps({
            "sid": self.T, "pipe": str(main_pipe), "token": "tok-m", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        # Both live with ("main", "world") -> main answers with no fallback note.
        self.assertEqual(inbox.send("[question, automatic] t1 (T-1): \"hi\"", roles=("main", "world")), "main")
        content = json.loads(main_pipe.read_text(encoding="utf-8").splitlines()[1])["message"]["content"]
        self.assertEqual(content, '[question, automatic] t1 (T-1): "hi"')
        self.assertEqual(world_pipe.read_bytes(), b"")

        # Stale main -> falls back to world, note names "trainworld".
        (self.idir / "inbox-main.json").write_text(json.dumps({
            "sid": self.X, "pipe": str(main_pipe), "token": "tok-old", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        self.assertEqual(inbox.send("[question, automatic] t1 (T-1): \"hi\"", roles=("main", "world")), "world")
        content_w = json.loads(world_pipe.read_text(encoding="utf-8").splitlines()[1])["message"]["content"]
        self.assertIn(inbox.FALLBACK_NOTE.format("trainworld"), content_w)

    def test_session_roles(self):
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": self.W}):
            self.assertEqual(inbox.session_roles(self.root), ["world"])
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": self.T}):
            self.assertEqual(inbox.session_roles(self.root), ["main"])
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": self.X}):
            self.assertEqual(inbox.session_roles(self.root), [])
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": ""}):
            self.assertEqual(inbox.session_roles(self.root), [])

    def test_live_sessions_and_cli_send(self):
        self.assertEqual(set(inbox.live_sessions(self.root)), {self.T, self.W})
        world_pipe = self.make_pipe_file("pipe-world.bin")
        main_pipe = self.make_pipe_file("pipe-main.bin")
        (self.idir / "inbox-world.json").write_text(json.dumps({
            "sid": self.W, "pipe": str(world_pipe), "token": "tok-w", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")
        (self.idir / "inbox-main.json").write_text(json.dumps({
            "sid": self.T, "pipe": str(main_pipe), "token": "tok-m", "at": "2026-12-09T10:00:00",
        }), encoding="utf-8")

        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = inbox.main(["send", "--role", "main", "[load-invariants, automatic] failed"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "main")
        self.assertIn("[load-invariants, automatic] failed", main_pipe.read_text(encoding="utf-8"))
        self.assertEqual(world_pipe.read_bytes(), b"")

        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = inbox.main(["send", "--role", "world", "[rebuildq, automatic] world note"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "world")
        self.assertIn("[rebuildq, automatic] world note", world_pipe.read_text(encoding="utf-8"))

    def test_reports_show_records_new_pipe_skips_same_and_ignores_non_orchestrator(self):
        import rebuildq
        import reports
        rec = reports.Box(str(self.root)).add("fix-a", "All clear.", task="T-7")
        pipe1 = self.make_pipe_file("pipe-world-1.bin")
        pipe2 = self.make_pipe_file("pipe-world-2.bin")
        pipe3 = self.make_pipe_file("pipe-world-3.bin")
        other_pipe = self.make_pipe_file("pipe-other.bin")

        # Initial refresh writes inbox-world.json; a repeat with the same sid/pipe/token skips the write.
        env1 = {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe1),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-1",
        }
        with mock.patch.dict(os.environ, env1):
            self.assertEqual(inbox.refresh(), ["world"])
            with mock.patch.object(inbox.shared_lock, "write_atomic") as write_mock:
                self.assertEqual(inbox.refresh(), ["world"])
            write_mock.assert_not_called()

        def run_show(env):
            buf = io.StringIO()
            buf.reconfigure = lambda **kw: None
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(sys, "argv", ["reports.py", "--root", str(self.root), "show", rec["id"]]), \
                    mock.patch.object(sys, "stdout", buf):
                self.assertEqual(reports.main(), 0)

        # After a resume with a new pipe, the next reports.py show records it.
        run_show({
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe2),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-2",
        })
        got = json.loads((self.idir / "inbox-world.json").read_text(encoding="utf-8"))
        self.assertEqual((got["sid"], got["pipe"], got["token"]), (self.W, str(pipe2), "tok-2"))

        # rebuildq.py status --json (used by board/build.py) records nothing.
        with mock.patch.dict(os.environ, {
            "CLAUDE_CODE_SESSION_ID": self.W,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(pipe3),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-3",
        }), mock.patch.object(sys, "stdout", io.StringIO()):
            rebuildq.main(["status", "--json"])
        got_json = json.loads((self.idir / "inbox-world.json").read_text(encoding="utf-8"))
        self.assertEqual((got_json["sid"], got_json["pipe"], got_json["token"]), (self.W, str(pipe2), "tok-2"))

        # A session that is no orchestrator records nothing.
        run_show({
            "CLAUDE_CODE_SESSION_ID": self.X,
            "CLAUDE_CODE_MESSAGING_SOCKET": str(other_pipe),
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok-x",
        })
        got_after = json.loads((self.idir / "inbox-world.json").read_text(encoding="utf-8"))
        self.assertEqual((got_after["sid"], got_after["pipe"], got_after["token"]), (self.W, str(pipe2), "tok-2"))
        self.assertFalse((self.idir / "inbox-main.json").exists())


if __name__ == "__main__":
    unittest.main()
