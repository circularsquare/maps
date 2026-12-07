"""The orchestrator hook's Stop check never blocks for the floor (her 12-07)."""
import importlib.util
import io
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


class FloorStop(unittest.TestCase):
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
