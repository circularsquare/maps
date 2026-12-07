"""The orchestrator hook's floor nag (her 12-07): PostToolUse text, rate limited, never a Stop block."""
import importlib.util
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

MAPS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("orch_floor_test", str(MAPS / ".claude" / "hooks" / "orchestrator.py"))
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)

TASKS = SimpleNamespace(MIN_AGENTS=2, TARGET_AGENTS=4, UPNEXT_MIN=2, free_cores=lambda m: (0, 0),
                        active_allow_fewer=lambda r=None: False, active_upnext_short=lambda r: False,
                        wants_start=lambda n, free, allowed: False)
DATA = {"session_id": "sess1", "tool_name": "Bash"}


class FloorNag(unittest.TestCase):
    def run_nag(self, tmp, agents, upnext):
        cands = (agents, upnext, [], {t: "title" for t in upnext})
        tasks = SimpleNamespace(**vars(TASKS), start_candidates=lambda r: cands)
        with mock.patch.object(orch, "STATE_DIR", Path(tmp)), \
                mock.patch.object(orch, "_is_floor_orchestrator", lambda d: True), \
                mock.patch.object(orch, "_floor_tasks", lambda: (tasks, None)):
            return orch.floor_nag(dict(DATA))

    def test_nag_then_rate_limited_then_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = self.run_nag(tmp, [{"name": "a"}], ["T-1", "T-2"])
            self.assertIn("Only 1 agents run on the board", text)
            self.assertIn("Start T-1", text)
            self.assertIsNone(self.run_nag(tmp, [{"name": "a"}], ["T-1", "T-2"]))
            f = Path(tmp) / "sess1.floornag.json"
            st = json.loads(f.read_text())
            st["nagged"] -= orch.FLOOR_NAG_GAP + 1
            st["checked"] -= orch.FLOOR_CHECK_GAP + 1
            f.write_text(json.dumps(st))
            self.assertIsNotNone(self.run_nag(tmp, [{"name": "a"}], ["T-1", "T-2"]))

    def test_refill_and_quiet_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            agents = [{"name": str(i)} for i in range(4)]
            self.assertIn("Up next has 1 startable tasks", self.run_nag(tmp, agents, ["T-1"]))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.run_nag(tmp, agents, ["T-1", "T-2"]))

    def test_stop_never_blocks_for_floor(self):
        tasks = SimpleNamespace(**vars(TASKS), start_candidates=lambda r: ([], [], [], {}))
        with mock.patch.object(orch, "_is_floor_orchestrator", lambda d: True), \
                mock.patch.object(orch, "_floor_tasks", lambda: (tasks, None)), \
                mock.patch.object(orch, "_quiet_block", lambda *a: None), \
                mock.patch.object(orch, "context_tokens", lambda p: 0):
            buf = io.StringIO()
            with redirect_stdout(buf):
                orch.stop(dict(DATA))
            self.assertEqual(buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
