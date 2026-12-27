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


def clear_of(r, items):
    """overlap_answers with no owner in anyone's way."""
    return [{"files": [], "refused": [], "blocks": []} for _ in items]


BLOCK = "## Production files\n- trainworld/tools/tasks.py\n\nVERDICT: simplest\n"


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

    def plan(self, tid, text=BLOCK):
        Path(self.r.root, "notes", f"{tid}-plan.md").write_text(text, encoding="utf-8")

    @mock.patch.object(tasks, "UPNEXT_MIN", 2)
    def test_watch_idle_below_target_only(self):
        self.plan("T-1")
        self.assertEqual(self.add("T-1"), 0)
        with mock.patch.object(tasks, "free_cores", return_value=(16, 12)), \
                mock.patch.object(tasks, "overlap_answers", clear_of), \
                mock.patch.object(watch, "tw", return_value=Path(self.r.root)):
            line = watch.idle_line()
            self.assertIn("running 1 agents", line)
            self.assertIn("start T-1: brief.py T-1", line)
            self.assertNotIn("--files trainworld/", line)
            self.assertIn("Up next has 1 startable", line)
            self.assertIn("plan needed: T-2", line)
            self.set_agents(tasks.TARGET_AGENTS)
            self.assertIsNone(watch.idle_line())

    @mock.patch.object(tasks, "UPNEXT_MIN", 2)
    def test_a_task_waiting_for_files_does_not_count(self):
        self.plan("T-1")
        self.plan("T-2", "no Production files block\nVERDICT: simplest\n")
        self.add("T-1", "T-2")

        def held(r, items):
            return [{"files": [], "refused": [], "blocks": [{"owner": "a", "what": "tools/tasks.py", "line": "held"}]}
                    for _ in items]

        with mock.patch.object(tasks, "overlap_answers", held):
            startable, waits = tasks.startable_upnext(self.r, ["T-1", "T-2"])
            self.assertEqual(startable, [])
            self.assertEqual(waits["T-1"], "waits for a: tools/tasks.py")
            self.assertIn("needs a Production files block", waits["T-2"])
            with mock.patch.object(watch, "tw", return_value=Path(self.r.root)):
                line = watch.upnext_line()
            self.assertIn("Up next has 0 startable (keep 2)", line)
            self.assertIn("T-1 waits for a: tools/tasks.py", line)
            self.assertEqual(self.short("all", "blocked"), 0)
        with mock.patch.object(tasks, "overlap_answers", clear_of):
            self.assertEqual(tasks.startable_upnext(self.r, ["T-1"]), (["T-1"], {}))

    def test_trivial_reason_goes_in_the_command_and_leaves_with_the_task(self):
        self.plan("T-1", "## Production files\n- trainworld/tools/tasks.py\n")
        self.add("T-1", trivial="a one-line fix")
        with mock.patch.object(tasks, "overlap_answers", clear_of):
            self.assertEqual(tasks.startability(self.r, ["T-1"])["T-1"], ([], 'brief.py T-1 --trivial "a one-line fix"'))
        self.run_cmd(tasks.cmd_upnext, action="remove", ids=["T-1"], at=None)
        self.assertEqual(self.r.board()["upnext_trivial"], {})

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

    @mock.patch.object(tasks, "UPNEXT_MIN", 2)
    def test_plan_needed_names_own_top_tasks(self):
        more = ("- T-3 [P2] {L:world-rebuild} World task. Open.\n- T-4 [P2] {L:x} {L:new-countries} Shared task. Open.\n"
                "- T-5 [P2] {L:x} Fifth task. Open.\n- T-6 [P2] {L:x} Sixth task. Open.\n- T-7 [P2] {L:x} Seventh task. Open.\n")
        Path(self.r.root, "TASKS.md").write_text(TASKS_MD + more, encoding="utf-8")
        self.plan("T-2")
        _, upnext, others, _ = tasks.start_candidates(self.r)
        line = watch.refill_line(self.r, upnext, others)
        self.assertIn("add T-2 (tasks.py upnext add)", line)
        with mock.patch.object(tasks, "UPNEXT_MIN", 4):
            line = watch.refill_line(self.r, upnext, others)
        self.assertTrue(line.endswith("plan needed: T-1, T-4, T-5, T-6"), line)   # T-3 is world data's; UPNEXT_MIN 4

    def test_add_needs_plan(self):
        self.assertEqual(self.add("T-1"), 1)                       # no plan
        self.plan("T-1")
        with open(Path(self.r.root, "notes", "landings.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": "2099-01-01T00:00:00+00:00", "tasks": ["T-1"]}) + "\n")
        self.assertEqual(self.add("T-1"), 0)                       # a later landing doesn't age the plan
        self.assertEqual(self.add("T-2"), 1)
        self.assertEqual(self.add("T-2", trivial="ok"), 2)
        self.assertEqual(self.add("T-2", trivial="a one-line fix"), 0)
        self.assertEqual(self.r.board()["upnext"], ["T-1", "T-2"])

    def test_old_plan_cautions(self):
        self.plan("T-1")
        self.plan("T-2")
        old = time.time() - (tasks.PLAN_OLD_DAYS + 1) * 86400
        os.utime(Path(self.r.root, "notes", "T-2-plan.md"), (old, old))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(tasks.cmd_upnext(self.r, SimpleNamespace(action="add", ids=["T-1", "T-2"], at=None, trivial=None)), 0)
        self.assertNotIn("T-1's plan", out.getvalue())
        self.assertIn("caution: T-2's plan is 3 days old", out.getvalue())

    def test_plan_field_in_block(self):
        Path(self.r.root, "TASKS.md").write_text(TASKS_MD + "  - Context: Left: stage 3. Plan: notes/elsewhere.md.\n",
                                                 encoding="utf-8")
        self.assertIsNotNone(tasks.plan_problem(self.r, "T-2"))
        Path(self.r.root, "notes", "elsewhere.md").write_text("Is this the simplest model?", encoding="utf-8")
        self.assertIn("not checked", tasks.plan_problem(self.r, "T-2"))
        Path(self.r.root, "notes", "elsewhere.md").write_text("plan\nVERDICT: simplest\n", encoding="utf-8")
        self.assertIsNone(tasks.plan_problem(self.r, "T-2"))

    def test_plan_verdict_formatting(self):
        self.plan("T-1", "1. **VERDICT: simplest** — dropping the copy is the simplest model.\n")
        self.assertIsNone(tasks.plan_problem(self.r, "T-1"))
        self.plan("T-1", "1. verdict: Simplest — case-insensitive.\n")
        self.assertIsNone(tasks.plan_problem(self.r, "T-1"))
        self.plan("T-1", "VERDICT: simpler exists: one file\n")
        self.assertIn("not checked", tasks.plan_problem(self.r, "T-1"))
        self.plan("T-1", "1. **VERDICT: simplest** — wait, actually simpler exists: store it once.\n")
        self.assertIn("not checked", tasks.plan_problem(self.r, "T-1"))
        self.plan("T-1", "Prompt says simpler exists or VERDICT: simplest.\n")
        self.assertIn("not checked", tasks.plan_problem(self.r, "T-1"))
        self.plan("T-1", "Looks good overall, no verdict here.\n")
        self.assertIn("not checked", tasks.plan_problem(self.r, "T-1"))

    def test_launch_needs_checked_plan(self):
        def launch(tid, tree, **kw):
            buf = io.StringIO()
            with redirect_stdout(buf), mock.patch.object(tasks, "overlap_refusal", return_value=""):
                code = tasks.cmd_launch(self.r, SimpleNamespace(
                    names=[tree], task=tid, tree=tree, model=None, diagnosis=None, **kw))
            return code, buf.getvalue()

        code, out = launch("T-1", "t1")
        self.assertEqual(code, 2)
        self.assertIn("--trivial", out)
        self.plan("T-1", "draft without verdict\n")
        self.assertEqual(launch("T-1", "t1")[0], 2)
        self.plan("T-1")
        self.assertEqual(launch("T-1", "t1")[0], 0)
        self.assertEqual(launch("T-2", "t2", trivial="ok")[0], 2)
        for flag in ("review", "design"):
            self.assertEqual(launch("T-2", f"t2-{flag}", **{flag: True})[0], 0)
            tasks.release(self.r, {f"t2-{flag}"}, match_tree=False)
        self.assertEqual(launch("T-2", "t2", trivial="one-line fix")[0], 0)
        self.assertEqual(tasks.run_history.jsonl(str(Path(self.r.root, tasks.run_history.LAUNCHES)))[-1]["trivial"], "one-line fix")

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
        for t in ids:
            self.plan(t)
        self.add(*ids)
        with mock.patch.object(tasks, "overlap_answers", clear_of):
            self.assertEqual(self.short("nothing", "to", "excuse"), 1)
        self.assertNotIn("upnext_short", self.r.board())


if __name__ == "__main__":
    unittest.main()
