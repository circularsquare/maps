"""Unit tests for reports.py's 30-line show and Ask Anita lift (T-5502).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_reports_asks.py
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import asks  # noqa: E402
import reports  # noqa: E402

REPORT = "\n".join([f"line {i}" for i in range(1, 39)] + ["Ask Anita: keep the old fare table for ferries?",
                                                          "Detail in notes/T-7-extra.md"])


class Out(io.StringIO):
    def reconfigure(self, **_):   # main() sets utf-8 on the real stdout
        pass


class AnitaAsks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "notes").mkdir()
        (self.root / "notes" / "T-7.md").write_text("# T-7\n- Ask Anita whether the ferry tool stays.\n", encoding="utf-8")
        (self.root / "notes" / "T-7-extra.md").write_text("ask anita: colour of the new button\nnothing\n", encoding="utf-8")
        # Legacy unread mail still needs the manual filing path.
        with mock.patch.object(reports, "file_asks"):
            self.rec = reports.Box(str(self.root)).add("fix-a", REPORT, task="T-7")

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args):
        buf = Out()
        with redirect_stdout(buf), mock.patch.object(sys, "argv", ["reports.py", "--root", str(self.root), *args]):
            code = reports.main()
        return code, buf.getvalue()

    def test_yes_requires_named_goal_and_her_words(self):
        (self.root / "GOALS.md").write_text("## Track\n1. Stay.\n10. Turn.\n", encoding="utf-8")
        store = asks.Store(self.root)
        store.save([{"id": "a-1", "text": "Is T10 achieved?"}])
        with redirect_stdout(Out()):
            for ids, note in [("T10,T2", "yes"), ("T1", "yes"), ("T10", " ")]:
                self.assertEqual(asks.cmd_answer(store, SimpleNamespace(id="a-1", yes=ids, note=note, by="")), 1)
            self.assertEqual(store.logged(), [])
            self.assertEqual(asks.cmd_answer(store, SimpleNamespace(id="a-1", yes="T10", note="yes", by="")), 0)
        self.assertEqual(store.logged()[0]["goals_true"], [{"id": "T10", "sentence": "Turn."}])

    def test_finds_report_and_linked_note_lines(self):
        found = reports.anita_asks(str(self.root), self.rec)
        self.assertEqual([w for w, _ in found], ["report", "notes/T-7-extra.md", "notes/T-7.md"])

    def test_show_prints_30_lines_and_the_asks(self):
        self.assertEqual(reports.SHOW_LINES, 30)
        code, out = self.cli("show", "T-7")
        self.assertEqual(code, 0)
        self.assertIn("line 30\n", out)
        self.assertNotIn("line 31\n", out)
        self.assertIn("10 more lines cut", out)
        self.assertEqual(out.count("ASK ANITA ("), 3)

    def test_list_is_loud(self):
        _, out = self.cli("list")
        self.assertIn("ASK ANITA (report): Ask Anita: keep the old fare table", out)
        self.assertIn("3 ASK ANITA line(s) above", out)

    def test_file_asks_once(self):
        self.assertEqual(self.cli("show", "T-7", "--file-asks")[0], 2)
        _, out = self.cli("show", "T-7", "--file-asks", "--by", "orch")
        self.assertIn("filed a-", out)
        saved = json.loads((self.root / "notes" / "asks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["title"], "keep the old fare table for ferries?")
        self.assertIn(self.rec["id"], saved[0]["text"])
        _, out = self.cli("show", "T-7", "--file-asks", "--by", "orch")
        self.assertIn("no new asks to file", out)

    def test_read_refuses_unfiled_and_passes_after_filed_or_answered(self):
        other = reports.Box(str(self.root)).add("fix-b", "All clear.", task="T-8")
        code, out = self.cli("read", self.rec["id"], other["id"], "--by", "orch")
        self.assertEqual(code, 1)
        self.assertIn(self.rec["id"], out)
        self.assertIn("keep the old fare table", out)
        self.assertIn("--file-asks", out)
        # Neither report was marked read.
        self.assertEqual(len(reports.Box(str(self.root)).unread()), 2)

        # File the ask, then answer it: it still counts as filed, read passes, and --file-asks does not re-file.
        self.assertEqual(self.cli("show", "T-7", "--file-asks", "--by", "orch")[0], 0)
        s = asks.Store(str(self.root))
        aid = s.asks()[0]["id"]
        with redirect_stdout(Out()):
            self.assertEqual(asks.cmd_answer(s, SimpleNamespace(id=aid, note="keep it", by="orch")), 0)
        self.assertEqual(s.asks(), [])
        _, out = self.cli("show", "T-7", "--file-asks", "--by", "orch")
        self.assertIn("no new asks to file", out)
        self.assertEqual(s.asks(), [])
        code, _ = self.cli("read", self.rec["id"], other["id"], "--by", "orch")
        self.assertEqual(code, 0)
        self.assertEqual(reports.Box(str(self.root)).unread(), [])

    def test_ask_line_filters_non_asks_and_strips_markdown_for_title(self):
        for nope in (
            "Ask Anita: none.",
            "Ask Anita: nothing.",
            "Ask Anita: no",
            "No `Ask Anita:` items.",
            "### Ask Anita (from Opus review)",
            "Prose mentioning Ask Anita in the middle.",
        ):
            self.assertFalse(reports.ask_line(nope), nope)
        rec = reports.Box(str(self.root)).add(
            "fix-md",
            "> **Ask Anita:** keep the ferry?\n- `Ask Anita:` colour of the icon\nAsk Anita: none.\n",
            task="T-9",
        )
        self.assertEqual(reports.file_asks(str(self.root), rec, "orch"), [])
        titles = [a["title"] for a in asks.Store(str(self.root)).asks()]
        self.assertEqual(titles, ["keep the ferry?", "colour of the icon"])

    def test_repeat_on_arrival_counts_as_settled(self):
        box = reports.Box(str(self.root))
        box.add("first", "Ask Anita: change station colours?")
        first = asks.Store(str(self.root)).asks()[0]["id"]
        rec = box.add("second", "Ask Anita: keep station colours instead?", task="T-8")
        self.assertEqual(len(asks.Store(str(self.root)).asks()), 1)
        code, out = self.cli("show", "T-8", "--file-asks", "--by", "orch")
        self.assertEqual(code, 0)
        self.assertNotIn("no new asks to file", out)
        self.assertIn("refused (keep station colours instead?):", out)
        self.assertIn("Asked before:", out)
        self.assertIn(f"{first} (", out)
        self.assertIn("change station colours?: still open", out)
        self.assertIn(f"different question? rerun with --new {first}", out)
        self.assertEqual(len(asks.Store(str(self.root)).asks()), 1)
        self.assertEqual(self.cli("read", rec["id"], "--by", "orch")[0], 0)

    def test_finish_reads_only_the_landed_tree(self):
        box = reports.Box(str(self.root))
        box.add("worker", "Ready", tree="landed")
        box.add("landed", "Different tree", tree="other")
        box.add("landed", "Earlier report")
        self.assertEqual(self.cli("read", "--tree", "landed", "--by", "finish")[0], 0)
        self.assertEqual({r["text"] for r in box.unread()}, {REPORT, "Different tree"})
        self.assertEqual(self.cli("read", "--tree", "landed", "--by", "finish")[0], 0)

    def test_report_caps(self):
        import gemini_agent
        box = reports.Box(str(self.root))
        box.add("fits", "x" * 6000)
        for text in ("x" * 6001, "\n".join(["x"] * 41)):
            with self.assertRaisesRegex(ValueError, "6,000 characters and 40 lines"):
                box.add("long", text)
            body, status = gemini_agent.runner_report(text, "done", "footer", [], self.root, None, "long")
            self.assertEqual(status, "failed")
            self.assertIn("6,000 characters and 40 lines", body)
            self.assertNotIn(text, body)
        self.assertEqual(len(box.unread()), 2)

    def test_add_refuses_a_repeat_and_shows_her_answer(self):
        s = asks.Store(str(self.root))
        add = lambda title, new=None: asks.cmd_add(s, SimpleNamespace(title=title, text="?", by="o", new=new))
        with redirect_stdout(Out()) as buf:
            self.assertEqual(add("Retry limit for agents"), 0)
            first = s.logged()[-1]["id"]
            asks.cmd_answer(s, SimpleNamespace(id=first, note="keep 3", by=""))
            self.assertEqual(add("the retry-limit counter"), 1)
            self.assertEqual(add("the retry-limit counter", new=""), 1)
            self.assertEqual(add("the retry-limit counter", new="a-1999-01-01-1"), 1)
            self.assertEqual(add("the retry-limit counter", new=f"{first},a-1999-01-01-1"), 1)
            self.assertEqual(add("a new tram colour"), 0)
            self.assertEqual(add("retry-limit counter again", new=first), 0)
            second = s.logged()[-1]["id"]
            self.assertEqual(add("retry-limit counter third", new=first), 1)
            self.assertEqual(add("retry-limit counter third", new=f"{first},{second}"), 0)
            third = s.logged()[-1]["id"]
        out = buf.getvalue()
        self.assertIn(f"Retry limit for agents: keep 3\ndifferent question? rerun with --new {first}", out)
        self.assertIn(f"different question? rerun with --new {second},{first}", out)
        code, cli_out = self._asks_cli("add", "--title", "retry-limit bare flag", "--text", "?", "--by", "o", "--new")
        self.assertEqual(code, 1)
        self.assertIn("Asked before:", cli_out)
        self.assertIn(f"different question? rerun with --new {third},{second},{first}", cli_out)
        self.assertEqual(len(s.asks()), 3)
        code, cli_out = self._asks_cli(
            "add", "--title", "retry-limit cli flag", "--text", "?", "--by", "o", "--new", f"{third},{second},{first}"
        )
        self.assertEqual(code, 0)
        self.assertIn(": added (4 open)", cli_out)
        self.assertNotIn("Asked before:", cli_out)
        self.assertEqual(len(s.asks()), 4)

    def test_add_shows_all_matches_and_names_newest_five(self):
        s = asks.Store(str(self.root))
        ids = []
        with redirect_stdout(Out()):
            for n in range(1, 7):
                self.assertEqual(
                    asks.cmd_add(s, SimpleNamespace(title=f"Unique {n}", text="T-999", by="o", new=",".join(ids[-5:]) or None)), 0
                )
                ids.append(s.logged()[-1]["id"])
            asks.cmd_answer(s, SimpleNamespace(id=ids[0], note="already settled", by=""))
        oldest, newest_five = ids[0], list(reversed(ids[1:]))
        code, out = self._asks_cli("add", "--title", "Seventh", "--text", "T-999", "--by", "o")
        self.assertEqual(code, 1)
        for aid in ids:
            self.assertIn(f"  {aid} (", out)
        self.assertIn("Unique 1: already settled", out)
        self.assertIn(f"different question? rerun with --new {','.join(newest_five)}", out)
        self.assertNotIn(f"--new {','.join(newest_five)},{oldest}", out)
        code, _ = self._asks_cli(
            "add", "--title", "Seventh", "--text", "T-999", "--by", "o", "--new", ",".join(reversed(ids))
        )
        self.assertEqual(code, 1)
        self.assertEqual(len(s.asks()), 5)
        code, out = self._asks_cli(
            "add", "--title", "Seventh", "--text", "T-999", "--by", "o", "--new", ",".join(newest_five)
        )
        self.assertEqual(code, 0)
        self.assertIn(": added (6 open)", out)
        self.assertNotIn("Asked before:", out)
        self.assertEqual(len(s.asks()), 6)

    def _asks_cli(self, *args):
        buf = Out()
        with redirect_stdout(buf), mock.patch.object(sys, "argv", ["asks.py", "--root", str(self.root), *args]):
            try:
                code = asks.main()
            except SystemExit as exc:
                code = exc.code
        return code, buf.getvalue()

    def test_hook_marks_helper_read_and_keeps_builder_unread(self):
        import builder
        import inbox
        sid = "11111111-1111-1111-1111-111111111111"
        (self.root / "notes" / "handoff.md").write_text(f"# Handoff\nOrchestrator: session {sid}, name orch\n", encoding="utf-8")
        (self.root / "notes" / "board-live.json").write_text(
            json.dumps({"agents": [{"name": "b1", "task": "T-1", "tree": "t1"}], "upnext": []}),
            encoding="utf-8",
        )
        box = reports.Box(str(self.root))
        box.register(sid)

        def run_stop(agent_id, desc, agent_type, text):
            tr = self.root / f"agent-{agent_id}.jsonl"
            tr.write_text(json.dumps({"type": "user", "message": {"role": "user", "content": desc}}) + "\n", encoding="utf-8")
            tr.with_suffix(".meta.json").write_text(
                json.dumps({"description": desc, "agentType": agent_type, "spawnDepth": 1}),
                encoding="utf-8",
            )
            payload = json.dumps({
                "session_id": sid,
                "agent_id": agent_id,
                "agent_transcript_path": str(tr),
                "last_assistant_message": text,
            })
            stdin = mock.Mock()
            stdin.buffer.read.return_value = payload.encode("utf-8")
            with mock.patch.object(sys, "stdin", stdin), mock.patch("tasks.refresh_board"):
                code, _ = self.cli("hook")
            self.assertEqual(code, 0)

        with mock.patch.object(inbox, "send") as send:
            # Helper on T-1 (which has board agent b1): still goes to read/.
            run_stop("a-helper", "T-1 review", "general-purpose", "Helper findings.")
            run_stop("a-helper-ask", "T-1 ask review", "general-purpose", "Findings.\nAsk Anita: keep old fare?")
            # tw-builder on T-1 (matched on board) and T-2 (no board row): both stay unread.
            run_stop("a-builder", "b1: T-1 build", builder.AGENT_TYPE, "Builder report.")
            run_stop("a-builder-unmatched", "b2: T-2 build", builder.AGENT_TYPE, "Unmatched builder report.")
            send.assert_not_called()

        unread_ids = {r["agent_id"]: r for r in box.unread()}
        self.assertIn("a-builder", unread_ids)
        self.assertIn("a-builder-unmatched", unread_ids)
        self.assertNotIn("a-helper-ask", unread_ids)
        self.assertEqual(asks.Store(str(self.root)).asks()[0]["title"], "keep old fare?")
        self.assertNotIn("a-helper", unread_ids)
        read_recs = {r["agent_id"]: r for r in box.load(box.readdir)}
        self.assertIn("a-helper", read_recs)
        self.assertIn("a-helper-ask", read_recs)
        self.assertNotIn("a-builder", read_recs)
        self.assertNotIn("a-builder-unmatched", read_recs)
        self.assertEqual(read_recs["a-helper"]["board"], ["b1"])
        self.assertEqual(read_recs["a-helper"]["read_by"], "hook")
        self.assertEqual(read_recs["a-helper"]["read_note"], "delivered to the session that started it")
        self.assertTrue(read_recs["a-helper"].get("read_at"))


class StopHookDeliveries(unittest.TestCase):
    SID = "22222222-2222-2222-2222-222222222222"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "notes").mkdir()
        (self.root / "notes" / "handoff.md").write_text(
            f"# Handoff\nOrchestrator: session {self.SID}, name orch\n",
            encoding="utf-8",
        )
        self.box = reports.Box(str(self.root))
        self.box.register(self.SID)
        (self.root / "projects" / "proj" / self.SID / "subagents").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _transcript(self, agent_id, entries, agent_type="tw-builder", desc="b1: T-10 build"):
        tr = self.root / "projects" / "proj" / self.SID / "subagents" / f"agent-{agent_id}.jsonl"
        tr.write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in entries), encoding="utf-8")
        tr.with_suffix(".meta.json").write_text(
            json.dumps({"description": desc, "agentType": agent_type, "spawnDepth": 1}),
            encoding="utf-8",
        )
        return tr

    def _tool_use(self, call_id, name, inp, ts="2026-12-24T05:00:00Z"):
        return {"type": "assistant", "timestamp": ts, "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": call_id, "name": name, "input": inp},
        ]}}

    def _tool_result(self, call_id, content, is_error=False, ts="2026-12-24T05:00:02Z"):
        block = {"type": "tool_result", "tool_use_id": call_id, "content": content}
        if is_error:
            block["is_error"] = True
        return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": [block]}}

    def _run_hook(self, agent_id, tr):
        payload = json.dumps({
            "session_id": self.SID,
            "agent_id": agent_id,
            "agent_transcript_path": str(tr),
            "last_assistant_message": "stray working text",
        })
        stdin = mock.Mock()
        stdin.buffer.read.return_value = payload.encode("utf-8")
        buf = Out()
        with mock.patch.object(sys, "stdin", stdin), \
                redirect_stdout(buf), \
                mock.patch.object(sys, "argv", ["reports.py", "--root", str(self.root), "hook"]), \
                mock.patch("agent_tokens.add_from_stop"), \
                mock.patch("tasks.refresh_board"):
            code = reports.main()
        self.assertEqual(code, 0)

    def test_handback_without_result_recorded_on_stop(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build (delivered through SubagentHandback)"}},
            self._tool_use("tu-1", "SubagentHandback", {"message": "Built T-10."}),
        ]
        self._run_hook("a-pending", self._transcript("a-pending", es))
        unread = self.box.unread()
        self.assertEqual([(r["kind"], r["text"]) for r in unread], [("handback", "Built T-10.")])

    def test_handback_recorded_once_when_result_arrives_later(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build"}},
            self._tool_use("tu-1", "SubagentHandback", {"message": "Built T-10."}),
        ]
        tr = self._transcript("a-once", es)
        self._run_hook("a-once", tr)
        es.append(self._tool_result("tu-1", [{"type": "text", "text": json.dumps({"success": True})}]))
        self._transcript("a-once", es)
        self._run_hook("a-once", tr)
        with mock.patch.object(reports, "projects_dirs", return_value=[str(self.root / "projects")]):
            made = reports.sweep(self.box, [self.SID], None)
        self.assertEqual(made, [])
        self.assertEqual(len(self.box.all()), 1)

    def test_refused_repeat_handback_is_not_recorded(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build"}},
            self._tool_use("tu-1", "SubagentHandback", {"message": "Duplicate report."}),
            self._tool_result(
                "tu-1",
                [{"type": "text", "text": json.dumps({"success": False, "message": "Nothing was sent"})}],
            ),
        ]
        self._run_hook("a-repeat", self._transcript("a-repeat", es))
        self.assertEqual(self.box.all(), [])

    def test_hook_refused_handback_is_not_recorded(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build"}},
            self._tool_use("tu-1", "SubagentHandback", {"message": "Draft held."}),
            self._tool_result(
                "tu-1",
                'PreToolUse:SubagentHandback hook error: Your report was not taken yet ({"success":true}).',
                is_error=True,
            ),
        ]
        self._run_hook("a-denied", self._transcript("a-denied", es))
        self.assertEqual(self.box.all(), [])

    def test_send_message_to_main_without_result_recorded_on_stop(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build"}},
            self._tool_use("tu-1", "SendMessage", {"to": "main", "message": "Follow-up."}),
        ]
        self._run_hook("a-msg", self._transcript("a-msg", es))
        self.assertEqual([(r["kind"], r["text"]) for r in self.box.unread()], [("message", "Follow-up.")])

    def test_refused_send_message_is_not_recorded(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build (delivered through SubagentHandback)"}},
            self._tool_use("tu-1", "SendMessage", {"to": "main", "message": "Blocked follow-up."}),
            self._tool_result("tu-1", "PreToolUse:SendMessage hook error: refused", is_error=True),
        ]
        self._run_hook("a-msg-err", self._transcript("a-msg-err", es))
        self.assertEqual(self.box.all(), [])

    def test_sweep_skips_handback_without_result_until_written(self):
        es = [
            {"type": "user", "message": {"role": "user", "content": "T-10 build"}},
            self._tool_use("tu-1", "SubagentHandback", {"message": "In flight."}),
        ]
        self._transcript("a-inflight", es)
        with mock.patch.object(reports, "projects_dirs", return_value=[str(self.root / "projects")]):
            self.assertEqual(reports.sweep(self.box, [self.SID], None), [])
            es.append(self._tool_result("tu-1", [{"type": "text", "text": json.dumps({"success": True})}]))
            self._transcript("a-inflight", es)
            made = reports.sweep(self.box, [self.SID], None)
        self.assertEqual([(r["kind"], r["text"]) for r in made], [("handback", "In flight.")])


if __name__ == "__main__":
    unittest.main()
