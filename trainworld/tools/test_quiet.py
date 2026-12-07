"""Unit tests for board-agent quiet detection (T-4948: no-task agents, descriptions, prompts, handoffs, Gemini logs).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_quiet.py
"""
import importlib.util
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

import claude2  # noqa: E402
import reports  # noqa: E402
import tasks  # noqa: E402
import watch  # noqa: E402


def _iso_ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_transcript(proj_dir, sid, aid, desc, prompt, age_min, spawn_depth=1, content_list=False):
    sub = Path(proj_dir) / "maps-proj" / sid / "subagents"
    sub.mkdir(parents=True, exist_ok=True)
    meta = sub / f"agent-{aid}.meta.json"
    jsonl = sub / f"agent-{aid}.jsonl"
    meta.write_text(json.dumps({"description": desc, "spawnDepth": spawn_depth}), encoding="utf-8")
    content = [{"type": "text", "text": prompt}] if content_list else prompt
    jsonl.write_text(json.dumps({"type": "user", "message": {"content": content}}) + "\n", encoding="utf-8")
    ts = time.time() - age_min * 60
    os.utime(jsonl, (ts, ts))
    return jsonl


def _make_root(tmp, agents, orchestrator="ec380b06 (maps-c9)", handoff_text=None):
    tw = Path(tmp) / "trainworld"
    (tw / "notes").mkdir(parents=True, exist_ok=True)
    (tw / "TASKS.md").write_text("# Tasks\n", encoding="utf-8")
    (tw / "LINES.md").write_text("- workflow | Workflow\n", encoding="utf-8")
    (tw / "ARCHIVE.md").write_text("New entries go at the top, under this line.\n", encoding="utf-8")
    board = {"orchestrator": orchestrator, "agents": agents, "upnext": []}
    (tw / "notes" / "board-live.json").write_text(json.dumps(board), encoding="utf-8")
    if handoff_text is not None:
        (tw / "notes" / "handoff.md").write_text(handoff_text, encoding="utf-8")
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
    def test_no_task_space_description_is_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            ag = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(60)}
            r, board = _make_root(tmp, [ag])
            proj = Path(tmp) / "projects"
            _write_transcript(proj, "ec380b06-1111", "a1", "purpose-fix T-3973 review fixes", "Fix findings.", age_min=2)
            with mock.patch.object(claude2, "project_dirs", return_value=[str(proj)]):
                m = tasks.quiet_minutes(r, ag, board)
            self.assertIsNotNone(m)
            self.assertLess(m, 5)

    def test_no_task_prompt_fallback_and_windows_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            ag = {"name": "links-fix", "task": "", "tree": "links-fix", "started": _iso_ago(60)}
            r, board = _make_root(tmp, [ag])
            proj = Path(tmp) / "projects"
            _write_transcript(
                proj, "ec380b06-1111", "a2", "review fixes for archived task",
                r"Work only in C:\Users\anita\projects\maps\.tw-trees\links-fix.",
                age_min=3, content_list=True,
            )
            with mock.patch.object(claude2, "project_dirs", return_value=[str(proj)]):
                m = tasks.quiet_minutes(r, ag, board)
            self.assertIsNotNone(m)
            self.assertLess(m, 5)

    def test_previous_orchestrator_session_after_takeover(self):
        with tempfile.TemporaryDirectory() as tmp:
            ag = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(60)}
            handoff = (
                "Orchestrator: session eb16a892-2222 (maps-d2)\n"
                "Previous: session ec380b06-1111 (maps-c9)\n"
            )
            r, board = _make_root(tmp, [ag], orchestrator="eb16a892 (maps-d2)", handoff_text=handoff)
            proj = Path(tmp) / "projects"
            _write_transcript(proj, "ec380b06-1111", "a3", "purpose-fix T-3973 review fixes", "Fix it.", age_min=1)
            with mock.patch.object(claude2, "project_dirs", return_value=[str(proj)]):
                m = tasks.quiet_minutes(r, ag, board)
            self.assertIsNotNone(m)
            self.assertLess(m, 5)

    def test_spawn_depth_helper_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            ag = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(60)}
            r, board = _make_root(tmp, [ag])
            proj = Path(tmp) / "projects"
            _write_transcript(proj, "ec380b06-1111", "a4", "purpose-fix: helper", "sub-helper", age_min=1, spawn_depth=2)
            with mock.patch.object(claude2, "project_dirs", return_value=[str(proj)]):
                m = tasks.quiet_minutes(r, ag, board)
            self.assertGreater(m, tasks.STALE_MIN)

    def test_dead_agent_still_flagged_despite_other_live_agents(self):
        with tempfile.TemporaryDirectory() as tmp:
            dead = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(70)}
            live = {"name": "purpose-fix-2", "task": "", "tree": "purpose-fix-2", "started": _iso_ago(70)}
            r, board = _make_root(tmp, [dead, live])
            proj = Path(tmp) / "projects"
            _write_transcript(proj, "ec380b06-1111", "a5", "purpose-fix T-3973 review fixes", "old", age_min=55)
            _write_transcript(proj, "ec380b06-1111", "a6", "purpose-fix-2 T-3973 review fixes", "active", age_min=2)
            with mock.patch.object(claude2, "project_dirs", return_value=[str(proj)]):
                self.assertGreater(tasks.quiet_minutes(r, dead, board), tasks.STALE_MIN)
                self.assertLess(tasks.quiet_minutes(r, live, board), 5)

    def test_gemini_agent_log_keeps_live_and_avoids_prefix_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            dead = {"name": "audit", "task": "", "tree": "audit", "started": _iso_ago(60)}
            live = {"name": "audit-2", "task": "", "tree": "audit-2", "started": _iso_ago(60)}
            r, board = _make_root(tmp, [dead, live])
            runs = Path(tmp) / "artifacts" / "trainworld" / "gemini" / "agents"
            d_live = runs / "audit-2-20261130-171300"
            d_live.mkdir(parents=True)
            (d_live / "state.json").write_text(json.dumps({"name": "audit-2", "tree": "audit-2"}), encoding="utf-8")
            (d_live / "agy.log").write_text("active\n", encoding="utf-8")
            with mock.patch.object(claude2, "project_dirs", return_value=[]):
                self.assertLess(tasks.quiet_minutes(r, live, board), 5)
                self.assertGreater(tasks.quiet_minutes(r, dead, board), tasks.STALE_MIN)

    def test_check_watch_and_stop_hook_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = {"name": "purpose-fix", "task": "", "tree": "purpose-fix", "started": _iso_ago(60)}
            stale = {"name": "stale-fix", "task": "", "tree": "stale-fix", "started": _iso_ago(60)}
            r, board = _make_root(tmp, [live, stale])
            proj = Path(tmp) / "projects"
            _write_transcript(proj, "ec380b06-1111", "a7", "purpose-fix T-3973 review fixes", "working", age_min=2)
            _write_transcript(proj, "ec380b06-1111", "a8", "stale-fix T-3973 review fixes", "stopped", age_min=55)

            with mock.patch.object(claude2, "project_dirs", return_value=[str(proj)]):
                # 1. tasks.py check
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = tasks.cmd_check(r, mock.MagicMock())
                out = buf.getvalue()
                self.assertEqual(code, 1)
                self.assertNotIn("purpose-fix", out)
                self.assertIn("stale-fix", out)

                # 2. board/watch.py quiet_lines
                with mock.patch.object(watch, "tw", return_value=Path(r.root)):
                    lines = watch.quiet_lines(set())
                self.assertEqual(len(lines), 1)
                self.assertIn("stale-fix", lines[0])
                self.assertNotIn("purpose-fix", lines[0])

                # 3. .claude/hooks/orchestrator.py _quiet_block
                hook_path = MAPS / ".claude" / "hooks" / "orchestrator.py"
                if hook_path.exists():
                    spec = importlib.util.spec_from_file_location("orch_hook_test", str(hook_path))
                    orch = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(orch)
                    state_dir = Path(tmp) / "hook-state"
                    with mock.patch.object(orch, "STATE_DIR", state_dir):
                        blk = orch._quiet_block(tasks, r, "ec380b06", [live, stale])
                    self.assertIsNotNone(blk)
                    self.assertIn("stale-fix", blk["reason"])
                    self.assertNotIn("purpose-fix", blk["reason"])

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
