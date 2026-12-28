"""Task waits across the queue, filing commands and live board."""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS), str(TOOLS.parent / "board")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build  # noqa: E402
import tasks  # noqa: E402
import testroot  # noqa: E402

ASK = "a-2026-12-15-3"
ANSWERED = "a-2026-12-15-2"


class TaskWaits(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.r = tasks.Root(str(self.root))
        self.write("LINES.md", "## Ops {area:ops}\n- x | X | about\n")
        self.write("ARCHIVE.md", "- T-9 [P2] {L:x} Old task\n")
        self.write("notes/board-live.json", '{"agents":[]}')
        self.write("notes/asks.json", json.dumps([dict(id=ASK, title="Which route?", text="Pick a route")]))
        self.write("notes/asks-log.jsonl", "\n".join(json.dumps(dict(id=i)) for i in (ASK, ANSWERED)))
        self.write("changelog/v0.5.0.2.json", "{}")
        self.task("")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def task(self, tags):
        text = ("- T-1 [P2] {L:x} First task\n  - Context: Test\n"
                f"- T-2 [P2] {{L:x}} {tags} Second task\n  - Context: Test\n")
        self.write("TASKS.md", text)
        return text

    def command(self, fn, **kwargs):
        with redirect_stdout(io.StringIO()) as out:
            code = fn(self.r, SimpleNamespace(**kwargs))
        return code, out.getvalue()

    def test_hold_and_unhold(self):
        def run(cmd, reason=""):
            return self.command(tasks.cmd_hold, cmd=cmd, id="T-2", reason=reason)[0]

        for reason in ("cores are full", "a quiet computer", "the speed run", "waits for landing", "Anita", "x} {after:T-1"):
            self.assertEqual(run("hold", reason), 2, reason)
        self.assertEqual(run("hold", "her earlier hold"), 0)
        head = tasks.open_heads(self.r)["T-2"]
        self.assertIn("{waits:her earlier hold} Second task", head)
        self.assertEqual(tasks.blocker("T-2", head, tasks.ends_of(self.r, [])), "waits for her earlier hold")
        self.assertNotIn("T-2", sum(tasks.start_candidates(self.r)[1:3], []))
        held = build.parse_tasks((self.root / "TASKS.md").read_text(encoding="utf-8"))[1]
        self.assertEqual(build.wait_status(held, None), "after")   # a hold is not a question for her
        self.assertEqual(run("unhold"), 0)
        self.assertIn("T-2", tasks.start_candidates(self.r)[2])
        self.task("{waits:Anita}")
        self.assertEqual((run("hold", "her earlier hold"), run("unhold")), (1, 1))
        self.assertIn("{waits:Anita}", tasks.open_heads(self.r)["T-2"])

    def test_add(self):
        def add(after):
            return self.command(tasks.cmd_add, id="T-3", line="x", title="Third task", context="Test",
                                after=after, need=None, goal=None, priority="P2", section=None, other=None, dry_run=True)

        for item in ("next week", "T-9", ANSWERED, "v0.5.0.2", "v0.4", "T-1} {after:T-2", "a-2026-12-15-99"):
            code, message = add(item)
            self.assertEqual(code, 1, message)
            self.assertIn(item, message)
            self.assertIn(tasks.WAIT_FORMS, message)
        for item in ("T-1", ASK, "v0.5.0.10", f"T-1, {ASK} and v0.6"):
            code, message = add(item)
            self.assertEqual(code, 0, message)
            self.assertIn(f"{{after:{item}}}", message)

    def test_mixed_wait_and_answer(self):
        self.assertEqual(tasks.drop_after_ids(f"{{ after : T-1, {ASK} and v0.6}} Title", {"T-1"}),
                         f"{{after:{ASK} and v0.6}} Title")
        text = self.task(f"{{after:T-1 and {ASK}}}")
        ends = tasks.ends_of(self.r)
        card = build.parse_tasks(text, ends)[1]
        self.assertEqual(card["after"], [f"T-1 and {ASK}"])
        self.assertEqual([w["kind"] for w in card["wait_items"]], ["task", "ask"])
        self.assertEqual(build.task_status(card, {}, ends), "you")
        self.assertEqual(build.task_status(card, {}), "after")
        text = self.task(f"{{after:{ASK}}}")
        self.assertIn("Which route?", tasks.blocker("T-2", text, ends))
        self.assertNotIn("T-2", tasks.start_candidates(self.r)[2])
        self.write("notes/asks.json", "[]")
        ends = tasks.ends_of(self.r)
        self.assertIsNone(tasks.blocker("T-2", text, ends))
        self.assertIn("T-2", tasks.start_candidates(self.r)[2])
        card = build.parse_tasks(text, ends)[1]
        self.assertEqual(build.task_status(card, {}, ends), "ready")
        self.assertEqual(build.wait_status(card, ends), "ready")

    def test_release(self):
        tag = "{after:v0.5.0.3}"
        self.assertEqual(tasks.blocker("T-2", tag, tasks.ends_of(self.r)), "waits for v0.5.0.3")
        for version in ("v0.6", "v0.5.0.3"):
            path = f"changelog/{version}.json"
            self.write(path, "{}")
            self.assertIsNone(tasks.blocker("T-2", tag, tasks.ends_of(self.r)))
            (self.root / path).unlink()

    def test_queue(self):
        job = dict(id="build-x", task="T-2", hold=dict(until=["T-1"], why="waiting for data"))
        self.write("notes/rebuildq.json", json.dumps(dict(jobs=[job])))
        ends = tasks.ends_of(self.r)
        rows = [dict(job, status="waits", why="until T-1: waiting for data")]
        self.assertEqual(ends["jobs"], tasks.ends_of(self.r, rows)["jobs"])
        self.assertIn("build-x is in the queue: until T-1: waiting for data", tasks.blocker("T-2", "", ends))
        card = build.parse_tasks(self.task(""), ends)[1]
        self.assertEqual(build.task_status(card, {}, ends), "after")
        self.assertEqual(build.task_status(card, {}), "ready")
        for status in ("done", "failed"):
            state = {"jobs": {job["id"]: {"status": status}}}
            self.write("data/work/rebuildq/state.json", json.dumps(state))
            self.assertIsNone(tasks.blocker("T-2", "", tasks.ends_of(self.r)))
        self.write("notes/rebuildq.json", "{")
        with redirect_stderr(io.StringIO()) as err:
            self.assertFalse(tasks.ends_of(self.r)["jobs"])
        self.assertEqual(len(err.getvalue().splitlines()), 1)

    def test_invalid_head(self):
        for tag, problem in (("{after:next week}", "next week"), ("{after:T-1} {after:v0.6}", "second")):
            self.task(tag)
            code, message = self.command(tasks.cmd_left, id="T-2", title=None, context="Left", goal=None, dry_run=True)
            self.assertEqual(code, 1, message)
            self.assertIn(problem, message)
        self.task(f"{{after:next week and {ANSWERED}}} {{after:v0.5 and T-9}}")
        code, message = self.command(tasks.cmd_launch, task="T-2", names=["agent"], tree=None)
        self.assertEqual(code, 2, message)
        self.assertIn("next week", message)
        code, message = self.command(tasks.cmd_check)
        self.assertEqual(code, 1, message)
        for problem in ("next week", ANSWERED, "second {after:", "names v0.5", "names T-9"):
            self.assertIn(problem, message)
