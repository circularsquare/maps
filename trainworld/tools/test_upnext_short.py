"""Unit tests for tasks.py upnext add's plan gate and order, upnext short and the board watch's idle line.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_upnext_short.py
"""
import io
import json
import os
import sys
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS), str(TOOLS.parent / "board")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tasks  # noqa: E402
import testroot  # noqa: E402
import watch  # noqa: E402

TASKS_MD = "# Tasks\n\n- T-1 [P2] {L:x} First task. Open.\n- T-2 [P2] {L:x} Second task. Open.\n"


class UpnextShort(unittest.TestCase):
    def setUp(self):
        root = testroot.make(self)
        (root / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        self.r = tasks.Root(str(root))
        self.set_agents(1)

    def set_agents(self, n):
        Path(self.r.live).write_text(json.dumps({"agents": [{"name": chr(97 + i), "task": ""} for i in range(n)],
                                                 "upnext": []}), encoding="utf-8")

    def run_cmd(self, fn, **kw):
        with redirect_stdout(io.StringIO()):
            return fn(self.r, SimpleNamespace(**kw))

    def short(self, *words):
        return self.run_cmd(tasks.cmd_upnext, action="short", ids=list(words), at=None)

    def add(self, *ids, trivial=None):
        return self.run_cmd(tasks.cmd_upnext, action="add", ids=list(ids), at=None, trivial=trivial)

    def plan(self, tid, text="Change trainworld/tools/tasks.py.", at=None):
        p = Path(self.r.root, "notes", f"{tid}-plan.md")
        p.write_text(text, encoding="utf-8")
        if at is not None:
            os.utime(p, (at, at))

    def land(self, tid, at):
        with open(Path(self.r.root, "notes", "landings.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": datetime.fromtimestamp(at, timezone.utc).isoformat(), "tasks": [tid]}) + "\n")

    def test_watch_idle_below_target_only(self):
        self.plan("T-1")
        self.assertEqual(self.add("T-1"), 0)
        with mock.patch.object(tasks, "free_cores", return_value=(16, 12)), \
                mock.patch.object(tasks, "overlap_refusal", return_value="") as overlap, \
                mock.patch.object(watch, "tw", return_value=Path(self.r.root)):
            line = watch.idle_line()
            self.assertIn("running 1 agents", line)
            self.assertIn("tasks.py launch t1 --task T-1 --tree t1 --files trainworld/tools/tasks.py", line)
            self.assertIn("Up next has 1 startable", line)
            self.assertIn("plan needed: T-2", line)
            overlap.return_value = "launch refused: x"
            self.assertIn("no free Up next task", watch.idle_line())
            self.set_agents(tasks.TARGET_AGENTS)
            self.assertIsNone(watch.idle_line())

    def test_longest_chain_first(self):
        more = ("- T-3 [P3] {L:x} Third task. Open.\n- T-4 [P3] {L:x} {after:T-3} Fourth task. Open.\n"
                "- T-5 [P3] {L:x} {after:T-4 and T-2} Fifth task. Open.\n")
        Path(self.r.root, "TASKS.md").write_text(TASKS_MD + more, encoding="utf-8")
        self.assertEqual(tasks.waiting_counts(tasks.open_heads(self.r)), {"T-1": 0, "T-2": 1, "T-3": 2, "T-4": 1, "T-5": 0})
        self.add("T-1", "T-2", trivial="test tasks")
        self.assertEqual(self.r.board()["upnext"], ["T-2", "T-1"])
        _, upnext, others, _ = tasks.start_candidates(self.r)
        self.assertEqual((upnext, others), (["T-2", "T-1"], ["T-3"]))
        with mock.patch.object(tasks, "UPNEXT_MIN", 2):   # a full Up next still names the head of a longer chain
            self.assertIn("plan needed: T-3", watch.refill_line(self.r, upnext, others))

    def test_add_needs_fresh_plan(self):
        now = time.time()
        self.assertEqual(self.add("T-1"), 1)                       # no plan
        self.plan("T-1", at=now - 100)
        self.land("T-2", now - 50)                                 # a task its block doesn't name: no matter
        self.assertEqual(self.add("T-1"), 0)
        self.plan("T-2", at=now - 100)
        self.land("T-2", now - 50)                                 # its own landing after the plan
        self.assertEqual(self.add("T-2"), 1)
        self.assertEqual(self.add("T-2", trivial="ok"), 2)
        self.assertEqual(self.add("T-2", trivial="a one-line fix"), 0)
        self.assertEqual(self.r.board()["upnext"], ["T-1", "T-2"])

    def test_plan_field_in_block(self):
        Path(self.r.root, "TASKS.md").write_text(TASKS_MD + "  - Context: Left: stage 3. Plan: notes/elsewhere.md.\n",
                                                 encoding="utf-8")
        self.assertIsNotNone(tasks.plan_problem(self.r, "T-2"))
        Path(self.r.root, "notes", "elsewhere.md").write_text("plan", encoding="utf-8")
        self.assertIsNone(tasks.plan_problem(self.r, "T-2"))

    def test_upnext_short(self):
        # T-1 and T-2 are ready but not queued: Up next holds 0 of UPNEXT_MIN
        self.assertEqual(self.short("ok"), 2)
        self.assertEqual(self.short("everything", "else", "waits", "on", "T-1"), 0)
        self.assertEqual(tasks.active_upnext_short(self.r), "everything else waits on T-1")
        # a new startable task ends it
        with open(self.r.root + "/TASKS.md", "a", encoding="utf-8") as f:
            f.write("- T-3 [P2] {L:x} Third task. Open.\n")
        self.assertIsNone(tasks.active_upnext_short(self.r))
        # a task leaving the ready set does not
        self.assertEqual(self.short("T-3", "is", "fine", "too"), 0)
        Path(self.r.root, "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        self.assertIsNotNone(tasks.active_upnext_short(self.r))

    def test_upnext_short_refused_when_full(self):
        ids = [f"T-{i}" for i in range(1, tasks.UPNEXT_MIN + 1)]
        Path(self.r.root, "TASKS.md").write_text("# Tasks\n\n" + "".join(f"- {t} [P2] {{L:x}} A task. Open.\n" for t in ids),
                                                 encoding="utf-8")
        self.add(*ids, trivial="test tasks")
        self.assertEqual(self.short("nothing", "to", "excuse"), 1)
        self.assertNotIn("upnext_short", self.r.board())


if __name__ == "__main__":
    unittest.main()
