"""Unit tests for board-agent quiet detection (T-4948: no-task agents, descriptions, prompts, Gemini logs).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_quiet.py
"""
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
TW = TOOLS.parent
MAPS = TW.parent
for p in (str(TOOLS), str(TW / "board"), str(MAPS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reports  # noqa: E402
import tasks  # noqa: E402
import watch  # noqa: E402


def _iso_ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_root(tmp, agents):
    tw = Path(tmp) / "trainworld"
    (tw / "notes").mkdir(parents=True, exist_ok=True)
    (tw / "TASKS.md").write_text("# Tasks\n", encoding="utf-8")
    (tw / "LINES.md").write_text("- workflow | Workflow\n", encoding="utf-8")
    (tw / "ARCHIVE.md").write_text("New entries go at the top, under this line.\n", encoding="utf-8")
    board = {"orchestrator": "ec380b06 (maps-c9)", "agents": agents, "upnext": []}
    (tw / "notes" / "board-live.json").write_text(json.dumps(board), encoding="utf-8")
    return tasks.Root(str(tw)), board


class AgentKeysTests(unittest.TestCase):
    def test_description_formats(self):
        self.assertIn("waypoints-fix", tasks.agent_keys("waypoints-fix: T-4929 review fixes"))
        self.assertIn("purpose-fix", tasks.agent_keys("purpose-fix T-3973 review fixes"))
        self.assertIn("links-fix", tasks.agent_keys("links-fix T-4826 review fixes"))
        self.assertIn("purpose-fix", tasks.agent_keys("purpose-fix"))
        self.assertIn("purpose-fix", tasks.agent_keys("purpose-fix (T-3973)"))
        self.assertIn("t4754", tasks.agent_keys("T-4754 t4754"))
        self.assertIn("purpose-fix", tasks.agent_keys("T-3973: purpose-fix review fixes"))
        self.assertIn("purpose-fix", tasks.agent_keys("in-flight: purpose-fix T-3973"))
        self.assertNotIn("smoke", tasks.agent_keys("i18n-fix: smoke i18n failure"))
        self.assertNotIn("purpose-fix", tasks.agent_keys("purpose-fix-2: follow-up"))

    def test_prompt_formats(self):
        self.assertIn("links-fix", tasks.agent_keys("review fixes", "Work in C:/Users/anita/projects/maps/.tw-trees/links-fix."))
        self.assertIn("links-fix", tasks.agent_keys("review fixes", r"Work in C:\Users\anita\projects\maps\.tw-trees\links-fix."))
        self.assertIn("links-fix", tasks.agent_keys("review fixes", "run tasks.py start T-1 --agent links-fix"))
        self.assertIn("links-fix", tasks.agent_keys("review fixes", "You are the agent `links-fix`."))
        self.assertIn("links-fix", tasks.agent_keys("review fixes", 'You are Gemini agent "links-fix", running unattended.'))


class QuietMinutesTests(unittest.TestCase):
    def test_gemini_agent_log_keeps_live_and_avoids_prefix_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            dead = {"name": "audit", "task": "", "tree": "audit", "started": _iso_ago(60)}
            live = {"name": "audit-2", "task": "", "tree": "audit-2", "started": _iso_ago(60)}
            r, _ = _make_root(tmp, [dead, live])
            runs = Path(tmp) / "artifacts" / "trainworld" / "gemini" / "agents"
            d_live = runs / "audit-2-20261130-171300"
            d_live.mkdir(parents=True)
            (d_live / "state.json").write_text(json.dumps({"name": "audit-2", "tree": "audit-2"}), encoding="utf-8")
            (d_live / "agy.log").write_text("active\n", encoding="utf-8")
            self.assertLess(tasks.quiet_minutes(r, live), 5)
            self.assertGreater(tasks.quiet_minutes(r, dead), tasks.STALE_MIN)

    def test_agy_cli_log_does_not_mask_quiet(self):
        with tempfile.TemporaryDirectory() as tmp:
            hung = {"name": "t7121", "task": "T-7121", "tree": "t7121", "started": _iso_ago(60)}
            r, _ = _make_root(tmp, [hung])
            run = Path(tmp) / "artifacts" / "trainworld" / "gemini" / "agents" / "t7121-20261219-110000"
            run.mkdir(parents=True)
            (run / "state.json").write_text(json.dumps({"name": "t7121", "tree": "t7121"}), encoding="utf-8")
            old = time.time() - 50 * 60
            for fn in ("agy.log", "runner.txt"):
                p = run / fn
                p.write_text("old\n", encoding="utf-8")
                os.utime(p, (old, old))
            (run / "agy-cli.log").write_text("poll\n", encoding="utf-8")
            self.assertGreater(tasks.quiet_minutes(r, hung), tasks.STALE_MIN)

    def test_builder_guard_log_keeps_live(self):
        """A tw-builder's sign of life is its guard.log (builder.py writes a line per tool call)."""
        with tempfile.TemporaryDirectory() as tmp:
            live = {"name": "b1", "task": "", "tree": "b1", "started": _iso_ago(60)}
            r, _ = _make_root(tmp, [live])
            self.assertGreater(tasks.quiet_minutes(r, live), tasks.STALE_MIN)
            run = Path(tmp) / "artifacts" / "trainworld" / "claude" / "builders" / "b1-20261209-120000"
            run.mkdir(parents=True)
            (run / "state.json").write_text(json.dumps({"name": "b1", "tree": "b1"}), encoding="utf-8")
            (run / "guard.log").write_text("Read allow x\n", encoding="utf-8")
            self.assertLess(tasks.quiet_minutes(r, live), 5)

    def test_check_and_watch_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(2)}
            stale = {"name": "stale-fix", "task": "", "tree": "stale-fix", "started": _iso_ago(60)}
            r, _ = _make_root(tmp, [live, stale])

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = tasks.cmd_check(r, mock.MagicMock())
            out = buf.getvalue()
            self.assertEqual(code, 1)
            self.assertNotIn("purpose-fix", out)
            self.assertIn("stale-fix", out)

            with mock.patch.object(watch, "tw", return_value=Path(r.root)):
                lines = watch.quiet_lines(set())
            self.assertEqual(len(lines), 1)
            line, tids = lines[0]
            self.assertIn("stale-fix", line)
            self.assertNotIn("purpose-fix", line)
            self.assertEqual(tids, [])

    def test_reports_board_agents_uses_shared_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            ag1 = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(10)}
            ag2 = {"name": "links-fix", "task": "", "tree": "links-fix", "started": _iso_ago(10)}
            r, _ = _make_root(tmp, [ag1, ag2])
            box = reports.Box(r.root)
            self.assertEqual(box.board_agents(None, "purpose-fix T-3973 review fixes", "Done."), ["purpose-fix"])
            self.assertEqual(
                box.board_agents(None, "review fixes", r"Work in C:\Users\anita\projects\maps\.tw-trees\links-fix"),
                ["links-fix"],
            )


if __name__ == "__main__":
    unittest.main()
