"""Unit tests for recurring.py and its call from the orchestrator watchdog (T-5746).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_recurring.py
"""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS), str(TOOLS / "ops")):
    if p not in sys.path:
        sys.path.insert(0, p)

import testroot  # noqa: E402
import recurring  # noqa: E402
import tasks  # noqa: E402
import orch_watchdog  # noqa: E402

TASKS_MD = ("# Tasks\n\n## Interface\n\n- T-7 [P2] {L:checks} Some open task\n  - Context: x.\n\n"
            "## Code health\n\n- T-9 [P3] {L:code-health} Another open task\n  - Context: y.\n\n## Someday\n")
LINES_MD = "# Lines\n\n- region-redraws | Region redraws | r.\n- workflow | Workflow | w.\n- checks | Checks | c.\n- code-health | Code health | h. | done:2026-12-03\n"
ARCHIVE_MD = "# Archive\n\n" + tasks.ARCHIVE_ANCHOR + "\n- T-40 [P3] {L:checks} Old (2026-11-01): done.\n"


class Recurring(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        (self.tw / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        (self.tw / "LINES.md").write_text(LINES_MD, encoding="utf-8")
        (self.tw / "ARCHIVE.md").write_text(ARCHIVE_MD, encoding="utf-8")
        (self.tw / "notes" / "T-41.md").write_text("given out early\n", encoding="utf-8")
        self.r = tasks.Root(str(self.tw))

    def run_on(self, day, file=True):
        with redirect_stdout(io.StringIO()):
            return recurring.run(self.r, (datetime if "T" in day else date).fromisoformat(day), file=file)

    def tasks_text(self):
        return (self.tw / "TASKS.md").read_text(encoding="utf-8")

    def state(self):
        return json.loads((self.tw / "notes" / "recurring.json").read_text(encoding="utf-8"))

    def test_jobs_pass_tasks_add(self):
        names = [j["name"] for j in recurring.JOBS]
        self.assertNotIn("settings-matrix", names)
        self.assertEqual(len(names), len(set(names)))
        out = self.run_on("2027-06-01")
        self.assertTrue(all(": filed T-" in ln for ln in out), out)
        for job in recurring.JOBS:
            self.assertIn(job["title"], self.tasks_text())

    def test_not_due_before_since(self):
        out = self.run_on("2026-12-08")
        self.assertEqual(self.tasks_text(), TASKS_MD)
        self.assertTrue(all("not due" in ln for ln in out), out)
        self.assertFalse((self.tw / "notes" / "recurring.json").exists())

    def test_files_once_with_next_unused_ids(self):
        out = self.run_on("2026-12-13")
        self.assertIn("code-health: filed T-42 (since 2026-11-28, due 2026-12-12)", out)
        text = self.tasks_text()
        self.assertIn("- T-42 [P3] {L:code-health} Fortnightly code health review", text)
        self.assertLess(text.index("## Code health"), text.index("- T-42 "))
        self.assertLess(text.index("- T-42 "), text.index("## Someday"))
        self.assertNotIn("done:", (self.tw / "LINES.md").read_text(encoding="utf-8"))
        self.assertEqual(self.state()["code-health"], {"id": "T-42", "filed": "2026-12-13"})
        # still open a month later: not filed again
        out = self.run_on("2027-01-20")
        self.assertIn("code-health: not due (T-42 still open)", out)
        self.assertEqual(self.tasks_text().count("Fortnightly code health review"), 1)

    def test_file_one_files_once_while_open(self):
        def file():
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(recurring.main(["--root", str(self.tw), "file", "--key", "standing:x",
                                                 "--line", "checks", "--title", "Repair x",
                                                 "--context", "Failed twice.", "--goal", "Pass on master."]), 0)
            return out.getvalue().splitlines()[-1]

        self.assertEqual(file(), "filed T-42")
        self.assertEqual(file(), "open T-42")
        self.assertEqual(self.tasks_text().count("Repair x"), 1)
        (self.tw / "ARCHIVE.md").write_text(ARCHIVE_MD + "- T-42 closed\n", encoding="utf-8")
        (self.tw / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        self.assertEqual(file(), "filed T-43")

    def test_refiles_every_days_after_the_last_filing_once_closed(self):
        self.run_on("2026-12-13")
        lines = self.tasks_text().split("\n")
        i = tasks.find_head(lines, "T-42")[0]
        head, lines[i:tasks.block_end(lines, i)] = lines[i], []
        (self.tw / "TASKS.md").write_text("\n".join(lines), encoding="utf-8")
        with open(self.tw / "ARCHIVE.md", "a", encoding="utf-8") as f:
            f.write(head + " (2026-12-20): done.\n")
        self.assertIn("code-health: not due (filed 2026-12-13, due 2026-12-27)", self.run_on("2026-12-26"))
        out = self.run_on("2026-12-27")
        self.assertTrue(any(ln.startswith("code-health: filed T-") for ln in out), out)

    # docs/orchestrator/handover.md, Handing over
    def test_second_tree_review_waits_twelve_hours_on_the_same_day(self):
        self.run_on("2027-01-02T07:23")
        first = self.state()["tree-review"]
        self.assertEqual(first["filed"], "2027-01-02T07:23:00")
        lines = self.tasks_text().splitlines()
        i = tasks.find_head(lines, first["id"])[0]
        del lines[i:tasks.block_end(lines, i)]
        (self.tw / "TASKS.md").write_text("\n".join(lines), encoding="utf-8")
        for clock, result in (("19:22", "not due"), ("19:23", "filed T-")):
            out = self.run_on("2027-01-02T" + clock)
            self.assertTrue(any(line.startswith("tree-review: " + result) for line in out), out)

    def test_dry_listing_files_nothing(self):
        out = self.run_on("2027-06-01", file=False)
        self.assertTrue(all(": due (" in ln for ln in out), out)
        self.assertEqual(self.tasks_text(), TASKS_MD)

    def test_watchdog_files_on_every_run(self):
        hand = self.tw / "notes" / "handoff.md"
        hand.write_text("# Handoff\n", encoding="utf-8")
        state = self.tw / "watchdog.json"
        argv = ["--now", "2026-12-13T12:00:00Z", "--notes", str(hand.parent),
                "--board", str(self.tw / "notes" / "b.json"), "--log", str(self.tw / "notes" / "log.md"), "--projects", str(self.tw / "projects"),
                "--tw-root", str(self.tw), "--state", str(state)]
        with redirect_stdout(io.StringIO()):
            self.assertIn("ok: no Orchestrator line", orch_watchdog.main(argv + ["--dry-run"]))
        self.assertEqual(self.tasks_text(), TASKS_MD)
        with redirect_stdout(io.StringIO()):
            orch_watchdog.main(argv)
        self.assertIn("Fortnightly code health review", self.tasks_text())
        self.assertIn("code-health: filed T-42", json.loads(state.read_text())["recurring"])


if __name__ == "__main__":
    unittest.main()
