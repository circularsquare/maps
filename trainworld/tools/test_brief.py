"""Tests for brief.py's line-limit warning (T-5552), gates line (T-5701) and what it collects by task id (T-5845).

Run from the maps root:
    venv\Scripts\python.exe -m unittest trainworld/tools/test_brief.py
"""
import argparse
import contextlib
import io
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brief  # noqa: E402
import testroot  # noqa: E402

ROOT = os.path.dirname(HERE)


class GateLine(unittest.TestCase):
    def test_changes_are_the_gates_own(self):
        with open(os.path.join(ROOT, "checks", "gates.mjs"), encoding="utf-8") as f:
            listed = re.search(r"export const CHANGES = \[(.*?)\];", f.read()).group(1)
        self.assertEqual(brief.CHANGES, tuple(re.findall(r"\w+", listed)))

    def line(self, kind, change=None):
        return brief.gate_line(argparse.Namespace(change=change), kind)

    def test_names_the_change_when_known(self):
        self.assertTrue(self.line("Tooling").endswith("gates.mjs --change tooling"))
        self.assertTrue(self.line("App logic", "feature").endswith("--change feature"))
        self.assertIn("--change <kind> <kind> is what the work is: fix,", self.line("App logic"))


class FiledUnderTheId(unittest.TestCase):
    """Everything filed about a task reaches the brief by its id (T-5845)."""

    def setUp(self):
        self.root = testroot.make(self)
        self.art = self.root.parent / "artifacts" / "trainworld"
        self.write("TASKS.md", "# Tasks\n\n- T-100 [P1] {L:checks} {after:T-90} The task\n  - Context: see notes/T-80-plan.md\n"
                               "- T-1000 [P1] Another\n")

    def write(self, rel, body, base=None):
        p = (base or self.root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        return p

    def brief(self, kind="tooling"):
        a = argparse.Namespace(task="T-100", kind=kind, model="m", tree="t100", port=6100, ids="none", decisions=None,
                               invariant=False, todo=None, change=None)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = brief.build(a, str(self.root))
        return out, err.getvalue()

    def test_nothing_filed_nothing_added(self):
        out, err = self.brief()
        for absent in ("Plan:", "Other plans", "Earlier findings", "repeat ask", "Her words", "Edit time"):
            self.assertNotIn(absent, out)
        self.assertEqual(err, "")
        a = argparse.Namespace(task="T-100", tree="t100", model="m")
        self.assertIn('--trivial "<why>"', brief.launch_line(str(self.root), a))

    def test_plan_approved_only_with_a_passing_check(self):
        self.write("notes/T-100-plan.md", "plan")
        self.assertNotIn("--trivial", brief.launch_line(str(self.root), argparse.Namespace(task="T-100", tree="t100", model="m")))
        out, err = self.brief()
        self.assertIn("Plan: trainworld/notes/T-100-plan.md is a draft plan", out)
        self.assertIn("T-100's plan has no passing check", err)
        self.write("notes/T-100-check.md", "VERDICT: simpler exists: one file\n")
        self.assertIn("draft plan", self.brief()[0])
        self.write("notes/T-100-check.md", "# Check\nVERDICT: simplest\nedit time ok\n")
        out, err = self.brief()
        self.assertIn("Plan: build trainworld/notes/T-100-plan.md as written; it is approved", out)
        self.assertIn("Fix every gap its check lists (trainworld/notes/T-100-check.md)", out)
        self.assertEqual(err, "")

    def test_names_plans_the_entry_mentions_and_its_after_tasks(self):
        self.write("notes/T-80-plan.md", "plan")
        self.write("notes/T-90-plan.md", "plan")
        self.write("notes/T-90-check.md", "VERDICT: simplest")
        out, err = self.brief()
        self.assertIn("Other plans this task shares or follows (read what touches it): trainworld/notes/T-80-plan.md (draft plan), "
                      "trainworld/notes/T-90-plan.md (approved).", out)
        self.assertIn("T-80's plan has no passing check", err)
        self.assertNotIn("T-90's plan", err)

    def test_earlier_findings_newest_first_capped_with_their_verdicts(self):
        for i in range(7):
            p = self.write(f"review/t100-diag-{i}.md", f"# diag\nVERDICT: FAIL {i}\n", self.art)
            os.utime(p, (1000 + i, 1000 + i))
        os.utime(self.write("gemini/t100-review-2026.md", "no verdict here", self.art), (2000, 2000))
        self.write("gemini/t100-notes.md", "not a review", self.art)
        os.utime(self.write("claude-reviews/T-100-2026.md", "**VERDICT: PASS**", self.art), (3000, 3000))
        self.write("review/t1000-other.md", "VERDICT: other task", self.art)
        out = self.brief()[0]
        listed = re.findall(r"^- .*$", out, re.M)
        self.assertEqual(len(listed), brief.FILED_CAP)
        self.assertIn("claude-reviews/T-100-2026.md: **VERDICT: PASS**", listed[0])
        self.assertTrue(listed[1].endswith("gemini/t100-review-2026.md"))
        self.assertTrue(listed[2].endswith("review/t100-diag-6.md: VERDICT: FAIL 6"))
        self.assertNotIn("t1000", out)
        self.assertNotIn("t100-notes", out)

    def test_pastes_the_repeats_entry_naming_the_task(self):
        self.write("notes/repeats.md", "# Repeat asks\n\nThe next brief carries the whole entry.\n\n## Other\n- Open: T-1000.\n\n"
                                       "## Gaps in drawn lines\n- Her words: gaps.\n- Open: `T-100` [P1].\n")
        out = self.brief()[0]
        self.assertIn("start by saying why the last fix didn't reach her", out)
        self.assertIn("## Gaps in drawn lines\n- Her words: gaps.\n- Open: `T-100` [P1].\n", out)
        self.assertNotIn("## Other", out)

    def test_her_words_naming_the_task_capped(self):
        words = "".join(f"- ~16:{i:02}: \"word {i}\" -> T-100\n" for i in range(7))
        self.write("notes/handoff.md", "# Handoff\n\n## Next\n1. T-100 running.\n\n## Her words (12-08)\n" + words
                   + "- ~15:00: \"about T-1000\"\n")
        out = self.brief()[0]
        self.assertIn("Her words on T-100 (trainworld/notes/handoff.md, newest first):\n- ~16:00:", out)
        self.assertIn("word 4", out)
        self.assertNotIn("word 5", out)
        self.assertNotIn("T-100 running", out)
        self.assertNotIn("T-1000", out)

    def test_edit_time_line_reads_the_plan_checks_question(self):
        line = brief.edit_time_line(ROOT, brief.KINDS["edit"])
        self.assertEqual(len(line), 1)
        self.assertIn("a whole-world scan inside a loop over stops, pairs or lines; a cache or cheap gate skipped", line[0])
        self.assertEqual(brief.edit_time_line(ROOT, brief.KINDS["ui"]), [])
        self.assertEqual([len(brief.edit_time_line(ROOT, brief.KINDS[k])) for k in ("sim", "logic")], [1, 1])


class LineLimitWarning(unittest.TestCase):
    def test_names_only_files_over_the_limit(self):
        w = brief.line_limit_warning(ROOT, ["fix sim/src/diagram.rs and tools/brief.py"])
        self.assertEqual(len(w), 1)
        self.assertTrue(w[0].startswith("sim/src/diagram.rs is "))
        self.assertIn("over the 2,000-line limit", w[0])

    def test_nothing_mentioned_no_warning(self):
        self.assertEqual(brief.line_limit_warning(ROOT, ["no paths here", ""]), [])


if __name__ == "__main__":
    unittest.main()
