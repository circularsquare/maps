"""Unit tests for the agent target/floor and tasks.py allow-fewer (Anita 12-03).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_allow_fewer.py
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
for p in (str(TOOLS), str(TOOLS.parent / "board")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tasks  # noqa: E402
import watch  # noqa: E402

TASKS_MD = "# Tasks\n\n- T-1 [P2] {L:x} First task. Open.\n- T-2 [P2] {L:x} Second task. Open.\n"


class AllowFewer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "notes").mkdir()
        (root / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        self.r = tasks.Root(str(root))
        self.set_agents(["a", "b"])

    def tearDown(self):
        self.tmp.cleanup()

    def set_agents(self, names, extra=None):
        b = {"agents": [{"name": n, "task": ""} for n in names], "upnext": []}
        b.update(extra or {})
        Path(self.r.live).write_text(json.dumps(b), encoding="utf-8")

    def run_cmd(self, fn, **kw):
        with redirect_stdout(io.StringIO()):
            return fn(self.r, SimpleNamespace(**kw))

    def allow(self, reason="nothing zero-conflict is ready"):
        return self.run_cmd(tasks.cmd_allow_fewer, reason=reason)

    def test_knobs(self):
        self.assertEqual((tasks.MIN_AGENTS, tasks.TARGET_AGENTS), (3, 5))
        self.assertEqual((tasks.MAX_AGENTS, tasks.SPARE_CORES, tasks.UPNEXT_MIN), (8, 6, 0))

    def test_wants_start(self):
        self.assertTrue(tasks.wants_start(0, None, allowed=True))   # hard floor: no bypass
        self.assertTrue(tasks.wants_start(1, None, allowed=True))
        self.assertTrue(tasks.wants_start(2, None))
        self.assertTrue(tasks.wants_start(3, None))
        self.assertFalse(tasks.wants_start(2, None, allowed=True))
        self.assertFalse(tasks.wants_start(3, 3, allowed=True))
        self.assertFalse(tasks.wants_start(2, 20, allowed=True))    # a standing reason quiets the spare-cores ask
        self.assertFalse(tasks.wants_start(3, 7, allowed=True))
        self.assertTrue(tasks.wants_start(0, 20, allowed=True))
        self.assertFalse(tasks.wants_start(4, None))
        self.assertTrue(tasks.wants_start(4, 7))
        self.assertFalse(tasks.wants_start(8, 20))

    def test_set_and_read(self):
        self.assertIsNone(tasks.active_allow_fewer(r=self.r))
        self.assertEqual(self.allow(), 0)
        b = self.r.board()
        self.assertEqual(b["allow_fewer"]["agents"], ["a", "b"])
        self.assertEqual(tasks.active_allow_fewer(r=self.r), "nothing zero-conflict is ready")
        self.assertEqual(tasks.active_allow_fewer(b), "nothing zero-conflict is ready")

    def test_rejects_trivial_reason(self):
        self.assertEqual(self.allow("  ok  "), 2)
        self.assertEqual(self.allow(""), 2)
        self.assertNotIn("allow_fewer", self.r.board())

    def test_rejects_outside_range(self):
        self.set_agents(["a"])
        self.assertEqual(self.allow(), 1)
        self.set_agents(["a", "b", "c", "d"])
        self.assertEqual(self.allow(), 1)
        self.assertNotIn("allow_fewer", self.r.board())

    def test_agent_set_change_invalidates(self):
        self.allow()
        stored = self.r.board()["allow_fewer"]
        self.set_agents(["a", "c"], {"allow_fewer": stored})        # same count, different agent
        self.assertIsNone(tasks.active_allow_fewer(r=self.r))
        b = self.r.board()
        self.r.save_board(b)                                        # any save drops a stale one
        self.assertNotIn("allow_fewer", self.r.board())

    def test_launch_clears(self):
        self.allow()
        self.run_cmd(tasks.cmd_launch, names=["c"], task=None, tree=None, model=None, what=None)
        self.assertNotIn("allow_fewer", self.r.board())

    def test_launch_existing_name_still_clears(self):
        self.allow()
        self.run_cmd(tasks.cmd_launch, names=["a"], task=None, tree=None, model=None, what=None)
        self.assertNotIn("allow_fewer", self.r.board())

    def test_release_clears(self):
        self.set_agents(["a", "b", "c"])
        self.allow()
        self.run_cmd(tasks.cmd_release, keys=["c"])
        self.assertNotIn("allow_fewer", self.r.board())
        self.assertIsNone(tasks.active_allow_fewer(r=self.r))

    def test_reaching_target_clears(self):
        self.set_agents(["a", "b", "c"])
        self.allow()
        stored = self.r.board()["allow_fewer"]
        self.set_agents(["a", "b", "c", "d"], {"allow_fewer": dict(stored, agents=["a", "b", "c", "d"])})
        self.assertIsNone(tasks.active_allow_fewer(r=self.r))
        self.r.save_board(self.r.board())
        self.assertNotIn("allow_fewer", self.r.board())

    def idle(self, free):
        with mock.patch.object(watch, "TW", Path(self.r.root)), \
                mock.patch.object(tasks, "free_cores", return_value=(16, free)):
            return watch.idle_line()

    def test_watch_idle_respects_allow_fewer(self):
        self.set_agents(["a", "b"])
        self.assertIsNotNone(self.idle(12))
        self.allow()
        self.assertIsNone(self.idle(12))
        self.set_agents(["a", "b"])                                  # reason gone: the nudge is back
        self.assertIsNotNone(self.idle(12))

    def test_handoff_line(self):
        import handoff
        self.set_agents(["a", "b"])
        self.allow()
        out = []
        handoff.section_agents(self.r.board(), out)
        self.assertEqual(out[0], "  allow-fewer (2/4): nothing zero-conflict is ready")
        out = []
        self.set_agents(["a", "b"])
        handoff.section_agents(self.r.board(), out)
        self.assertFalse(any("allow-fewer" in line for line in out))


if __name__ == "__main__":
    unittest.main()
