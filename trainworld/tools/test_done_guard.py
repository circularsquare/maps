"""Unit tests for tasks.py done's not-done guard and --rest (T-5839).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_done_guard.py
"""
import argparse
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import testroot  # noqa: E402
import reports  # noqa: E402
import tasks  # noqa: E402
from test_quiet import _make_root  # noqa: E402

TASKS_MD = ("# Tasks\n\n## Interface\n\n- T-7 [P2] {L:checks} Some task\n  - Context: x.\n"
            "- T-8 [P3] {L:checks} The rest of it\n  - Context: y.\n")
ARCHIVE_MD = "# Archive\n\n" + tasks.ARCHIVE_ANCHOR + "\n- T-3 [P3] {L:checks} Old (2026-11-01): done.\n"


class DoneGuard(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        self.r, _ = _make_root(str(self.tw.parent), [])
        (self.tw / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        (self.tw / "ARCHIVE.md").write_text(ARCHIVE_MD, encoding="utf-8")

    def report(self, text, kind="claude", name="w", agent_type=None):
        self.n = getattr(self, "n", 0) + 1
        reports.Box(str(self.tw)).write({"id": f"r-{self.n}", "at": f"2026-12-08T10:00:0{self.n}Z", "name": name, "task": "T-7",
                                         "kind": kind, "text": text, "agent_type": agent_type})

    def done(self, rest=None, dry_run=False, tree=None, close_check=None):
        a = argparse.Namespace(id="T-7", outcome="did it", notes=None, rest=rest, dry_run=dry_run, tree=tree,
                               close_check=close_check)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.finish(self.r, a, "done")
        return code, buf.getvalue()

    def archived(self):
        return "- T-7 [" in (self.tw / "ARCHIVE.md").read_text(encoding="utf-8")

    def test_done_lists_open_mentions_after_dropping_tags(self):
        path = self.tw / "TASKS.md"
        remaining = ("- T-8 [P3] {L:checks} The rest of it\n  - Context: Waiting on T-7.\n  - Goal: Check T-7 again.\n"
                     "- T-9 [P2] {L:checks} Follow up on T-7\n"
                     "- T-70 [P2] {L:checks} {after:T-7} Check T-71\n")
        path.write_text(TASKS_MD.split("- T-8")[0] + remaining, encoding="utf-8")
        code, out = self.done()
        self.assertEqual(code, 0, out)
        self.assertIn("{after:T-7} dropped from T-70", out.splitlines())
        self.assertIn("Open tasks mentioning T-7: T-8, T-9", out.splitlines())
        self.assertTrue(path.read_text(encoding="utf-8").endswith(remaining.replace("{after:T-7} ", "")))

    def test_queue_blocks_done_rest_dry_run_and_close(self):
        testroot.rebuildq.QUEUE.write_text('{"jobs":[{"id":"zone","task":"T-7"}]}', encoding="utf-8")
        for kwargs in ({}, dict(rest="T-8"), dict(dry_run=True)):
            code, text = self.done(**kwargs)
            self.assertEqual(code, 1)
            self.assertIn("rebuildq.py drop zone", text)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tasks.finish(self.r, argparse.Namespace(id="T-7"), "close"), 1)
        self.assertFalse(self.archived())

    def file_task(self, priority, section=None, line="workflow"):
        (self.tw / "LINES.md").write_text(
            "## Tools {area:tools}\n- workflow | Workflow\n- checks | Checks\n"
            "## Track {area:track}\n- rail | Rail\n", encoding="utf-8")
        path = self.tw / "TASKS.md"
        path.write_text(TASKS_MD + "\n## Other\n- T-4 [P3] {L:checks} Another task\n\n## Last\n\n"
                        "## Someday\n### Interface\n- T-5 [P4] {L:checks} Later\n", encoding="utf-8")
        a = argparse.Namespace(id="T-9", line=line, title="Fix gaps", context="Gap.", priority=priority,
                               need=None, goal=None, after=None, other=None, section=section, dry_run=False)
        with redirect_stdout(io.StringIO()) as out:
            code = tasks.cmd_add(self.r, a)
        return code, out.getvalue(), path.read_text(encoding="utf-8")

    def test_add_empty_line_follows_largest_area_group(self):
        code, message, text = self.file_task("P3")
        self.assertEqual(code, 0, message)
        self.assertIn("  - Context: y.\n- T-9 [P3] {L:workflow} Fix gaps\n  - Context: Gap.\n\n## Other", text)

    def test_add_empty_area_uses_last_section_before_someday(self):
        code, message, text = self.file_task("P3", line="rail")
        self.assertEqual(code, 0, message)
        self.assertIn("## Last\n- T-9 [P3] {L:rail} Fix gaps\n  - Context: Gap.\n\n## Someday", text)

    def test_add_last_neighbour_precedes_area_choice(self):
        code, message, text = self.file_task("P3", line="checks")
        self.assertEqual(code, 0, message)
        self.assertIn("Another task\n- T-9 [P3]", text)

    def test_add_empty_line_p4_ends_someday(self):
        code, message, text = self.file_task("P4")
        self.assertEqual(code, 0, message)
        self.assertTrue(text.endswith("Later\n- T-9 [P4] {L:workflow} Fix gaps\n  - Context: Gap.\n"))

    def test_add_explicit_p4_uses_first_repeated_heading(self):
        code, message, text = self.file_task("P4", "Interface")
        self.assertEqual(code, 0, message)
        self.assertIn("first 'Interface' heading at line 3", message)
        self.assertIn("  - Context: y.\n- T-9 [P4]", text)

    def test_add_refusal_returns_error_and_ends_with_reason(self):
        code, message, text = self.file_task("P3", "Someday")
        self.assertEqual(code, 1)
        self.assertEqual(message.splitlines()[-1], "T-9: Someday holds P4 tasks only")
        self.assertNotIn("T-9", text)

    def test_add_checks_goal_ids_before_filing(self):
        (self.tw / "GOALS.md").write_text("## Track\n5. Stay.\n## Lines\n2. No gaps.\n", encoding="utf-8")
        a = argparse.Namespace(id="T-9", line="workflow", title="Fix gaps", context="Gap.", priority="P2",
                               need=None, goal=None, after=None, other=None, section="Interface", dry_run=False, serves="T5,L3")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tasks.cmd_add(self.r, a), 1)
            a.serves = "T5,L2"
            self.assertEqual(tasks.cmd_add(self.r, a), 0)
        self.assertIn("{goal:T5,L2} Fix", tasks.task_block(self.r, a.id))

    def test_add_next_skips_an_id_that_only_a_note_has(self):
        first = tasks.next_id(self.r, [(self.tw / "TASKS.md").read_text(encoding="utf-8")])
        (self.tw / "notes").mkdir(exist_ok=True)
        (self.tw / "notes" / f"{first}-plan.md").write_text("taken\n", encoding="utf-8")
        a = argparse.Namespace(id="next", line="workflow", title="Fix gaps", context="Gap.", priority="P2",
                               need=None, goal=None, after=None, other=None, section="Interface", dry_run=False, serves=None)
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(tasks.cmd_add(self.r, a), 0)
        self.assertEqual(a.id, f"T-{int(first[2:]) + 1}")
        self.assertIn(f"{a.id}: filed", out.getvalue())

    def test_goal_survives_left_and_done_without_approval(self):
        path = self.tw / "TASKS.md"
        path.write_text(TASKS_MD.replace("Some task", "{goal:T5} Some task"), encoding="utf-8")
        a = argparse.Namespace(id="T-7", context="Finish.", title="Remaining work", goal=None, dry_run=False)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tasks.cmd_left(self.r, a), 0)
        self.assertIn("{goal:T5} Remaining work", path.read_text(encoding="utf-8"))
        self.assertEqual(self.done()[0], 0)
        self.assertIn("{goal:T5} Remaining work", (self.tw / "ARCHIVE.md").read_text(encoding="utf-8"))

    def test_coverage_advisory_and_unknown_goal_error(self):
        (self.tw / "LINES.md").write_text("## Rails {area:track}\n- checks | Checks | Work\n", encoding="utf-8")
        (self.tw / "GOALS.md").write_text("## Track\n5. Stay.\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(tasks.cmd_check(self.r, argparse.Namespace()), 0)
        self.assertIn("served by no open task", out.getvalue())
        self.assertIn("T-7: open track task without a goal tag", out.getvalue())
        (self.tw / "TASKS.md").write_text(TASKS_MD.replace("Some task", "{goal:T8} Some task"), encoding="utf-8")
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(tasks.cmd_check(self.r, argparse.Namespace()), 1)
        self.assertIn("unknown goal 'T8'", out.getvalue())

    def test_fate_left_refused(self):
        self.report("Changed x.\nFate: left: the y half\nEND OF REPORT")
        code, out = self.done()
        self.assertEqual(code, 1)
        self.assertIn("fate: left: the y half", out)
        self.assertIn('--left T-7 "<what is left>"', out)
        self.assertFalse(self.archived())

    def test_newest_report_decides(self):
        self.report("Fate: left: y")
        box = reports.Box(str(self.tw))
        box.mark_read(box.unread()[0], "orch")
        self.report("**Fate:** done", name="w2")
        self.assertEqual(self.done()[0], 0)
        self.assertTrue(self.archived())

    def test_builder_handback_replaces_worker_fate_in_both_directions(self):
        self.report("Fate: left: tests", kind="gemini")
        self.report("Fate: done", "handback", "b", "tw-builder")
        self.report("Fate: left: figures", "handback", "helper", "general-purpose")
        self.assertEqual(self.done(dry_run=True)[0], 0)
        self.report("Fate: left: fix", "final-text", "b", "tw-builder")
        self.assertIn("fate: left: fix", self.done()[1])
        self.report("Fate: done", kind="codex")
        self.assertEqual(self.done()[0], 0)

    def test_old_not_done_line_refused(self):
        self.report("Summary.\n**Not done:** the y half.\n")
        self.report("Fate: left: y", kind="message", name="w2")
        self.assertEqual(self.done()[0], 1)
        self.report("All of it landed.", kind="gemini", name="w3")
        self.assertEqual(self.done()[0], 0)

    def test_code_written_report_skipped(self):
        self.report("Not done: tests")
        self.report("Code written; tests next.", name="w2")
        self.assertEqual(self.done()[0], 1)

    def test_notes_heading_refused_in_tree_too(self):
        tree = self.tw.parent / "tree"
        (tree / "trainworld" / "notes").mkdir(parents=True)
        (tree / "trainworld" / "notes" / "T-7.md").write_text("# T-7\n## Stage 2: NOT DONE\n", encoding="utf-8")
        self.assertEqual(self.done(dry_run=True)[0], 0)
        code, out = self.done(dry_run=True, tree=str(tree))
        self.assertEqual(code, 1)
        self.assertIn(":2 has the heading '## Stage 2: NOT DONE'", out)
        (self.tw / "notes" / "T-7.md").write_text("# T-7\n\n## Not done\n- y\n", encoding="utf-8")
        self.assertEqual(self.done()[0], 1)

    def test_rest_passes_and_is_named(self):
        self.report("Fate: left: y")
        code, out = self.done(rest="T-8")
        self.assertEqual(code, 0, out)
        self.assertIn("did it. Rest: T-8.", (self.tw / "ARCHIVE.md").read_text(encoding="utf-8"))

    def test_close_check_sentence_ends_the_archive_line(self):
        self.assertEqual(self.done(close_check="Close check (Neon): done")[0], 0)
        self.assertIn("): did it. Close check (Neon): done.\n", (self.tw / "ARCHIVE.md").read_text(encoding="utf-8"))

    def test_rest_naming_a_closed_task_refused(self):
        self.report("Fate: left: y")
        for rest in ("T-3", "T-7", "T-99"):
            code, out = self.done(rest=rest)
            self.assertEqual(code, 1, rest)
            self.assertIn("not an open task", out)
        self.assertFalse(self.archived())

    def test_dry_run_changes_nothing(self):
        self.report("Fate: done")
        code, out = self.done(dry_run=True)
        self.assertEqual((code, out.strip()), (0, "T-7: may be archived as done"))
        self.assertFalse(self.archived())

    def test_left_is_not_guarded(self):
        self.report("Fate: left: y")
        a = argparse.Namespace(id="T-7", context="x done; y is left.", title=None, goal=None, dry_run=True)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tasks.cmd_left(self.r, a), 0)

    def test_unfiled_ask_refuses_done_dry_run_and_close_until_filed(self):
        with mock.patch.object(reports, "file_asks"):
            self.report("Changed x.\nAsk Anita: keep the old fare table?\nFate: done")
        for dry_run in (True, False):
            code, out = self.done(dry_run=dry_run)
            self.assertEqual(code, 1, dry_run)
            self.assertIn("unfiled Ask Anita", out)
            self.assertIn("--file-asks", out)
            self.assertFalse(self.archived())
        # close refuses too, changing nothing.
        ca = argparse.Namespace(id="T-7", reason="superseded", notes=None, declined=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.finish(self.r, ca, "close")
        self.assertEqual(code, 1)
        self.assertIn("unfiled Ask Anita", buf.getvalue())
        self.assertFalse(self.archived())
        # Once filed, dry-run and done both pass.
        rec = reports.Box(str(self.tw)).unread()[0]
        self.assertEqual(len(reports.file_asks(str(self.tw), rec, "orch")), 1)
        self.assertEqual(self.done(dry_run=True)[0], 0)
        self.assertEqual(self.done()[0], 0)
        self.assertTrue(self.archived())


if __name__ == "__main__":
    unittest.main()
