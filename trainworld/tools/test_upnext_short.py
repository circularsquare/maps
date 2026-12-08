"""Unit tests for tasks.py upnext short and the board watch's idle line.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_upnext_short.py
"""
import io
import json
import sys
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

    def test_watch_idle_below_target_only(self):
        with mock.patch.object(tasks, "free_cores", return_value=(16, 12)), \
                mock.patch.object(watch, "tw", return_value=Path(self.r.root)):
            self.assertIn("running 1 agents", watch.idle_line())
            self.set_agents(tasks.TARGET_AGENTS)
            self.assertIsNone(watch.idle_line())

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
        self.run_cmd(tasks.cmd_upnext, action="add", ids=["T-1", "T-2"], at=None)
        self.assertEqual(self.short("nothing", "to", "excuse"), 1)
        self.assertNotIn("upnext_short", self.r.board())


if __name__ == "__main__":
    unittest.main()
