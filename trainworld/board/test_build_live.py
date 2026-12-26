"""Unit tests for twboard self-healing: board/build.py live derivation, worker auto-release, and refresh_board.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/board/test_build_live.py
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
from unittest import mock

BOARD = Path(__file__).resolve().parent
TOOLS = BOARD.parent / "tools"
for p in (str(BOARD), str(TOOLS), str(TOOLS / "release")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build  # noqa: E402
import builds as builds_table  # noqa: E402
import gemini_agent  # noqa: E402
import handoff  # noqa: E402
import reports  # noqa: E402
import tasks  # noqa: E402
import testroot  # noqa: E402

LOCAL = "%Y-%m-%d %H:%M:%S"


class BoardSelfHealTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-1 [P2] {L:x} First task. (taking, 2026-12-06, agent alpha)\n"
            "- T-2 [P2] {L:x} Second task. (taking, 2026-12-06, agent alpha-audit)\n",
            encoding="utf-8",
        )
        (self.root / "LINES.md").write_text("## Ops {area:ops}\n- x | X | about\n", encoding="utf-8")

    def _write_state(self, kind, name, status, pid=None, offset_s=0):
        d = self.maps / "artifacts" / "trainworld" / kind / "agents" / f"{name}-{time.time_ns()}"
        d.mkdir(parents=True)
        t0 = time.time() + offset_s
        st = {"name": name, "tree": name, "status": status, "started": time.strftime(LOCAL, time.localtime(t0))}
        if pid is not None:
            st["pid"] = pid
        if status != "running":
            st["ended"] = time.strftime(LOCAL, time.localtime(t0 + 60))
        (d / "state.json").write_text(json.dumps(st), encoding="utf-8")
        return d

    def test_release_from_board_only_releases_named_agent(self):
        r = tasks.Root(str(self.root))
        r.save_board({
            "agents": [
                {"name": "alpha", "tree": "alpha", "task": "T-1"},
                {"name": "alpha-audit", "tree": "alpha", "task": "T-2"},
            ],
            "upnext": [],
        })
        gone = reports.Box(str(self.root)).release_from_board(["alpha"])
        self.assertEqual(gone, ["alpha"])
        remaining = [a["name"] for a in r.board()["agents"]]
        self.assertEqual(remaining, ["alpha-audit"])
        txt = (self.root / "TASKS.md").read_text(encoding="utf-8")
        self.assertNotIn("agent alpha)", txt)
        self.assertIn("agent alpha-audit)", txt)

    def test_release_from_board_keep_with_tree_holds_tree_agents(self):
        r = tasks.Root(str(self.root))
        r.save_board({
            "agents": [
                {"name": "alpha", "tree": "alpha", "task": "T-1"},
                {"name": "alpha-audit", "task": "T-2"},
            ],
            "upnext": [],
        })
        gone = reports.Box(str(self.root)).release_from_board(["alpha", "alpha-audit"], keep_with_tree=True)
        self.assertEqual(gone, ["alpha-audit"])
        self.assertEqual([a["name"] for a in r.board()["agents"]], ["alpha"])
        _, upnext, others, _ = tasks.start_candidates(r)
        self.assertEqual(upnext + others, ["T-2"])

    def test_gemini_release_from_board_swallows_errors(self):
        with mock.patch.object(reports.Box, "release_from_board", side_effect=RuntimeError("lock held")):
            gemini_agent.release_from_board("alpha", self.root)

    def test_stop_runs_releases_stopped_agent_from_board(self):
        r = tasks.Root(str(self.root))
        r.save_board({"agents": [{"name": "alpha", "tree": "alpha", "task": "T-1"}], "upnext": []})
        runs_dir = self.maps / "artifacts" / "trainworld" / "gemini" / "agents"
        self._write_state("gemini", "alpha", "running", pid=99999999)
        with mock.patch.object(gemini_agent, "TW", self.root), \
                mock.patch.object(gemini_agent.run_history, "same_process", return_value=False), \
                mock.patch.object(gemini_agent, "close_game"), \
                redirect_stdout(io.StringIO()):
            rc = gemini_agent.stop_runs(runs_dir, "alpha", "gemini", "agy.log", "Gemini")
        self.assertEqual(rc, 0)
        self.assertEqual(r.board()["agents"], [])

    def test_stop_runs_ends_the_runners_whole_tree(self):
        runs_dir = self.maps / "artifacts" / "trainworld" / "gemini" / "agents"
        self._write_state("gemini", "alpha", "running", pid=4708)
        with mock.patch.object(gemini_agent, "TW", self.root), \
                mock.patch.object(gemini_agent.run_history, "same_process", return_value=True), \
                mock.patch.object(gemini_agent, "sh", return_value=(0, "")) as sh, \
                mock.patch.object(gemini_agent, "close_game"), \
                redirect_stdout(io.StringIO()):
            gemini_agent.stop_runs(runs_dir, "alpha", "gemini", "agy.log", "Gemini")
        self.assertEqual(sh.call_args.args[0], ["taskkill", "/F", "/T", "/PID", "4708"])

    def test_filter_live_agents_drops_finished_and_dead_keeps_live_and_subagents(self):
        self._write_state("gemini", "done-w", "done", pid=os.getpid())
        self._write_state("claude", "dead-w", "running", pid=99999999)
        self._write_state("claude", "live-w", "running", pid=os.getpid())
        self._write_state("gemini", "reused-w", "done", pid=99999999, offset_s=-7200)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        agents = [
            {"name": "done-w", "task": "T-1"},
            {"name": "dead-w", "task": "T-2"},
            {"name": "live-w", "task": ""},
            {"name": "reused-w", "task": "", "started": now_iso},
            {"name": "claude-sub", "task": ""},
        ]
        kept = build.filter_live_agents(agents, root=self.root, alive_fn=lambda pid: pid == os.getpid())
        self.assertEqual([a["name"] for a in kept], ["live-w", "reused-w", "claude-sub"])

    def _write_builds(self, content):
        p = self.root / "tools" / "feedback-inbox" / "builds.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return p

    def _run_build_main(self, live_path, out_path):
        argv = [
            "build.py",
            "--tasks", str(self.root / "TASKS.md"),
            "--lines", str(self.root / "LINES.md"),
            "--live", str(live_path),
            "--asks", str(self.root / "notes" / "asks.json"),
            "--out", str(out_path),
        ]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(build, "git_head", return_value="abc1234"), \
                mock.patch.object(build, "cores", return_value=None), \
                mock.patch.object(build, "rebuild_queue", return_value=None), \
                mock.patch.object(build, "worktrees", return_value=[]), \
                mock.patch.object(build, "index_notes", return_value={}), \
                mock.patch.object(build, "archive_entries", return_value={}), \
                mock.patch.object(build, "requests_data", return_value={"groups": []}), \
                redirect_stdout(io.StringIO()):
            build.main()
        return json.loads(out_path.read_text(encoding="utf-8"))

    def test_main_derives_master_head_and_filters_stale_agents(self):
        self._write_state("gemini", "stale-w", "done")
        live_path = self.root / "notes" / "board-live.json"
        live_path.write_text(json.dumps({
            "builds": {"master": "old0000", "8800": "live8800", "live": "v0.4.7.4"},
            "agents": [
                {"name": "stale-w", "task": "T-1"},
                {"name": "sub-1", "task": "T-2"},
            ],
            "upnext": [],
        }), encoding="utf-8")
        self._write_builds({"builds": {
            "mz000002": "v0.6 beta",
            "my0yp8h3": "v0.5.1",
            "my1szh8z": "v0.5.1.1",
            "mxk13p4r": "v0.4.7.4",
        }})
        tasks.run_history.record_launch(str(self.root), "sub-1", ["T-2"], None)
        out_path = self.root / "data.json"
        data = self._run_build_main(live_path, out_path)
        self.assertEqual(data["head"], "abc1234")
        self.assertEqual(data["live"]["builds"]["master"], "abc1234")
        self.assertEqual(data["live"]["builds"]["8800"], "live8800")
        self.assertEqual(data["live"]["builds"]["live"], "v0.5.1.1")
        self.assertEqual([a["name"] for a in data["live"]["agents"]], ["sub-1"])
        self.assertEqual((data["tasks"]["T-2"]["runs"], data["tasks"]["T-2"]["hours"]), (1, 0.0))
        self.assertEqual(data["tasks"]["T-2"]["launches"], 1)
        self.assertTrue(data["tasks"]["T-2"]["first_launch"])
        self.assertNotIn("runs", data["tasks"]["T-1"])
        self.assertNotIn("launches", data["tasks"]["T-1"])
        self.assertNotIn("first_launch", data["tasks"]["T-1"])

    def test_live_build_missing_unreadable_and_beta_only_omit_live(self):
        live_path = self.root / "notes" / "board-live.json"
        live_path.write_text(json.dumps({
            "builds": {"8800": "live8800", "live": "v0.4.7.4"},
            "agents": [],
            "upnext": [],
        }), encoding="utf-8")
        out_path = self.root / "data.json"

        # Missing builds.json
        data = self._run_build_main(live_path, out_path)
        self.assertNotIn("live", data["live"]["builds"])
        self.assertEqual(data["live"]["builds"]["8800"], "live8800")

        # Unreadable JSON, wrong shape, beta-only, and malformed entries
        for content in ("{not json", "[]", {"builds": []}, {"builds": {"mz000001": "v0.6 Beta "}}):
            p = self._write_builds(content)
            self.assertIsNone(builds_table.live(p))
            data = self._run_build_main(live_path, out_path)
            self.assertNotIn("live", data["live"]["builds"])

        # Valid entry wins over malformed entries and newer beta
        p = self._write_builds({"builds": {
            "mz000009": "v0.6 beta",
            "bad-id": "v9.9",
            "mz000008": 123,
            "mz000007": "   ",
            "my1szh8z": "v0.5.1.1",
        }})
        self.assertEqual(builds_table.live(p), "v0.5.1.1")

        # handoff.section_builds uses live_ver and ignores stale board['builds']['live']
        board = {"builds": {"8800": "live8800", "master": "abc1234", "live": "v0.4.7.4"}}
        with mock.patch.object(handoff, "git", return_value="0"):
            out = []
            handoff.section_builds(board, "live8800", out, live_ver="v0.5.1.1")
            self.assertEqual(out, ["8800 = live8800 (= master); board says master abc1234, live v0.5.1.1"])
            out = []
            handoff.section_builds(board, "live8800", out, live_ver=None)
            self.assertEqual(out, ["8800 = live8800 (= master); board says master abc1234"])
            out = []
            handoff.section_builds({"builds": {"live": "v0.4.7.4"}}, "abc1234", out, live_ver="v0.5.1.1")
            self.assertEqual(out, ["8800: no build recorded on the board; live v0.5.1.1"])
            out = []
            handoff.section_builds({"builds": {"live": "v0.4.7.4"}}, "abc1234", out, live_ver=None)
            self.assertEqual(out, ["8800: no build recorded on the board"])

    def test_track_view_excludes_done_tasks_from_layout(self):
        (self.root / "ARCHIVE.md").write_text(
            "# Archive\n\n"
            "- T-9 [P1] {L:track-rework} Done task (2026-12-09): landed.\n"
            "- T-8 [P2] {L:track-simplify} Closed task (2026-12-08): closed without code.\n",
            encoding="utf-8",
        )
        task_out = {
            "T-10": {"line": "track-rework", "pri": "P1", "after": ["T-9"]},
            "T-11": {"line": "track-rework", "pri": "P1", "after": ["T-10", "T-9"]},
            "T-12": {"line": "other", "pri": "P2", "after": []},
        }
        tr = build.track_view(task_out, self.root)
        self.assertEqual(set(tr["layout"]), {"T-10", "T-11"})
        self.assertEqual(tr["layout"]["T-10"]["row"], 0)
        self.assertEqual(tr["layout"]["T-10"]["after"], [])
        self.assertEqual(tr["layout"]["T-11"]["after"], ["T-10"])
        self.assertGreater(tr["layout"]["T-11"]["row"], tr["layout"]["T-10"]["row"])
        self.assertEqual([d["id"] for d in tr["done"]], ["T-8", "T-9"])
        self.assertFalse((self.root / "track-layout.json").exists())

    def test_refresh_board_skips_non_main_root(self):
        with mock.patch.object(tasks.subprocess, "Popen") as popen:
            self.assertFalse(tasks.refresh_board(str(self.root)))
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
