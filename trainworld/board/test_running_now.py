"""Unit tests for T-6008: twboard 'running now' 8 stages and display-only guarantee.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/board/test_running_now.py
"""
import io
import json
import os
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

BOARD = Path(__file__).resolve().parent
TOOLS = BOARD.parent / "tools"
CHECKS = BOARD.parent / "checks"
for p in (str(BOARD), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build  # noqa: E402
import helpers as board_helpers  # noqa: E402
import tasks  # noqa: E402
import testroot  # noqa: E402
import watch  # noqa: E402

LOCAL = "%Y-%m-%d %H:%M:%S"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OVERLAP = CHECKS / "overlap.mjs"


class RunningNowTests(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-101 [P2] {L:x} Building task. (taking, 2026-12-09, agent t101)\n"
            "- T-102 [P2] {L:x} Between runs task. (taking, 2026-12-09, agent t102)\n"
            "- T-103 [P2] {L:x} Under review task. (taking, 2026-12-09, agent t103)\n"
            "- T-104 [P2] {L:x} Diagnosis task.\n"
            "- T-105 [P2] {L:x} Landing task. (taking, 2026-12-09, agent t105)\n"
            "- T-106 [P2] {L:x} Measuring task. (taking, 2026-12-09, agent t106)\n"
            "- T-107 [P2] {L:x} Planning task.\n"
            "- T-108 [P2] {L:x} {waits:anita} Waiting on Anita task.\n"
            "- T-109 [P2] {L:x} {after:T-101} Waiting on task.\n"
            "- T-110 [P2] {L:x} Released task with open tree.\n",
            encoding="utf-8",
        )
        (self.root / "LINES.md").write_text("## Ops {area:ops}\n- x | X | about\n", encoding="utf-8")
        self.tasks_by_id = {t["id"]: t for t in build.parse_tasks((self.root / "TASKS.md").read_text(encoding="utf-8"))}

    def _write_state(self, kind, name, tree, task, status="done", pid=99999999, offset_s=-600, ended_offset_s=-120):
        d = self.maps / "artifacts" / "trainworld" / kind / "agents" / f"{name}-{time.time_ns()}"
        d.mkdir(parents=True)
        t0 = time.time() + offset_s
        st = {"name": name, "tree": tree, "task": task, "status": status,
              "started": time.strftime(LOCAL, time.localtime(t0)), "pid": pid}
        if status != "running" and ended_offset_s is not None:
            st["ended"] = time.strftime(LOCAL, time.localtime(time.time() + ended_offset_s))
        (d / "state.json").write_text(json.dumps(st), encoding="utf-8")
        return d

    def test_all_eight_stages_precedence_and_exclusions(self):
        alive_pid = os.getpid()
        dead_pid = 99999999

        # Stage 1: live worker on T-101
        self._write_state("gemini", "t101", "t101", "T-101", status="running", pid=alive_pid)
        # Stage 2: dropped board-live.json row on T-102 (reported, not released)
        self._write_state("gemini", "t102", "t102", "T-102", status="done", pid=dead_pid, offset_s=-900, ended_offset_s=-180)
        # Stage 3: process-list review on T-103 (close_check + child gemini_audit collapse to one item, beat between)
        self._write_state("gemini", "t103", "t103", "T-103", status="done", pid=dead_pid)
        # Stage 4: diagnosis helper on T-104
        board_helpers.add(self.root, "diag-104", "diagnosis", task="T-104", doing="checking trace")
        # Stage 5: landing.lock (plain {pid, since}) + agent-tree.mjs finish t105 in procs
        self._write_state("gemini", "t105", "t105", "T-105", status="done", pid=dead_pid)
        lock = self.root / "data" / "work" / "landing.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"pid": alive_pid, "since": "2026-12-09T16:00:00Z"}), encoding="utf-8")
        # Stage 6: measuring via cores claim on t106
        self._write_state("gemini", "t106", "t106", "T-106", status="done", pid=dead_pid)
        cores_data = {
            "claims": [
                {"name": "benchhold", "cores": 4, "pid": alive_pid, "age": "2m",
                 "note": "bench hold: node trainworld/tools/perf_bench.mjs run dist --label t106"},
                {"name": "rust-t101", "cores": 3, "pid": alive_pid, "age": "1m", "note": "Rust build"},
            ],
        }
        # Stage 7: planning helper on T-107 (no tree)
        board_helpers.add(self.root, "plan-107", "planning", task="T-107", doing="writing T-107-plan.md")
        # Stage 8: helper not tied to a task
        board_helpers.add(self.root, "helper-zone", "helper", topic="why zone opening is slower")

        # Released task T-110 has open worktree + done state.json, but NO board-live.json row -> must NOT show
        self._write_state("gemini", "t110", "t110", "T-110", status="done", pid=dead_pid)
        # Dropped board rows on waiting/closed tasks -> must NOT show
        self._write_state("gemini", "t108", "t108", "T-108", status="done", pid=dead_pid)
        self._write_state("gemini", "t109", "t109", "T-109", status="done", pid=dead_pid)
        self._write_state("gemini", "t999", "t999", "T-999", status="done", pid=dead_pid)

        raw_agents = [
            {"name": "t101", "task": "T-101", "tree": "t101", "started": "2026-12-09T15:50:00Z"},
            {"name": "t102", "task": "T-102", "tree": "t102", "started": "2026-12-09T15:40:00Z"},
            {"name": "t103", "task": "T-103", "tree": "t103", "started": "2026-12-09T15:30:00Z"},
            {"name": "t105", "task": "T-105", "tree": "t105", "started": "2026-12-09T15:20:00Z"},
            {"name": "t106", "task": "T-106", "tree": "t106", "started": "2026-12-09T15:10:00Z"},
            {"name": "t108", "task": "T-108", "tree": "t108", "started": "2026-12-09T15:00:00Z"},
            {"name": "t109", "task": "T-109", "tree": "t109", "started": "2026-12-09T15:00:00Z"},
            {"name": "t999", "task": "T-999", "tree": "t999", "started": "2026-12-09T15:00:00Z"},
        ]
        live_agents = build.filter_live_agents(raw_agents, root=self.root, alive_fn=lambda p: p == alive_pid)
        wt = [{"name": "maps", "main": True}] + [{"name": n, "main": False} for n in ("t101", "t102", "t103", "t105", "t106", "t110")]
        procs = [
            f"{alive_pid} node trainworld/checks/agent-tree.mjs finish t105 --task t-105",
            "4101 python trainworld/tools/close_check.py t-103 --tree c:/maps/.tw-trees/t103",
            "4102 python trainworld/tools/gemini_audit.py --brief artifacts/trainworld/gemini/close-t103-t-103-brief.md",
        ]

        running = build.build_running(
            live_agents, raw_agents, self.tasks_by_id, wt, cores_data,
            root=self.root, procs=procs,
        )
        by_task = {r["task"]: r for r in running if r.get("task")}
        helpers_only = [r for r in running if not r.get("task")]

        # Single collapsed review item for T-103 (close_check + child gemini_audit)
        self.assertEqual(sum(1 for r in running if r.get("task") == "T-103"), 1)

        self.assertEqual(by_task["T-101"]["stage"], "building")
        self.assertEqual(by_task["T-102"]["stage"], "held")
        self.assertTrue(by_task["T-102"].get("reported"))
        self.assertEqual(by_task["T-103"]["stage"], "review")
        self.assertEqual(by_task["T-103"]["doing"], "close check")
        review = build._review_items(["4101 python trainworld/tools/close_check.py t-103 --review"], raw_agents, self.tasks_by_id)
        self.assertEqual(review[0]["doing"], "code review")
        self.assertEqual(by_task["T-104"]["stage"], "diagnosis")
        self.assertEqual(by_task["T-105"]["stage"], "landing")
        self.assertEqual(by_task["T-106"]["stage"], "measuring")
        self.assertEqual(by_task["T-107"]["stage"], "planning")

        self.assertEqual(len(helpers_only), 1)
        self.assertEqual(helpers_only[0]["stage"], "helper")
        self.assertEqual(helpers_only[0]["topic"], "why zone opening is slower")

        for excluded in ("T-108", "T-109", "T-110", "T-999"):
            self.assertNotIn(excluded, by_task)

    def _row_after(self, handback=None, resumed=False, quiet_min=0):
        """The Running now row of a builder on T-101: its guard.log, and the report it handed back if any."""
        t0 = time.time() - 3600
        run = self.maps / "artifacts" / "trainworld" / "claude" / "builders" / "t101-1"
        run.mkdir(parents=True, exist_ok=True)
        (run / "state.json").write_text(json.dumps({"name": "t101", "kind": "builder", "tree": "t101", "task": "T-101",
                                                    "started": time.strftime(LOCAL, time.localtime(t0))}), encoding="utf-8")
        stamp = lambda s: time.strftime(LOCAL, time.localtime(s))
        lines = [f"{stamp(time.time() - quiet_min * 60)} Bash allow x"]
        if handback:
            lines = [f"{stamp(t0 + 60)} SubagentHandback allow "]
            folder = self.root / "notes" / "agent-reports"
            folder.mkdir(parents=True, exist_ok=True)
            at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0 + 60))
            (folder / "r-1.json").write_text(json.dumps({
                "name": "t101", "task": "T-101", "kind": "handback", "agent_type": "tw-builder",
                "at": at, "text": handback,
            }), encoding="utf-8")
            with open(self.root / "notes" / "launches.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                                    "name": "t101", "tasks": ["T-101"], "tree": "t101"}) + "\n")
        if resumed:
            lines.append(f"{stamp(time.time())} Bash allow x")
        (run / "guard.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        row = {"name": "t101", "task": "T-101", "tree": "t101",
               "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))}
        live = build.filter_live_agents([row], root=self.root)
        wt = [{"name": "maps", "main": True}, {"name": "t101", "main": False}]
        rows = build.build_running(live, [row], self.tasks_by_id, wt, None, root=self.root, procs=[])
        return rows[0]["stage_label"]

    def test_handed_back_unfinished_says_held(self):
        self.assertEqual(self._row_after("Paused: half done.\nFate: left: the rest\nEND OF REPORT"), "Held")

    def test_handed_back_finished_says_written(self):
        self.assertEqual(self._row_after("Done.\nFate: done\nEND OF REPORT"), "Written")

    def test_a_helper_runs_one_task_of_a_stopped_row(self):
        board_helpers.add(self.root, "rows", "helper", task="T-102", topic="the checks")
        row = {"name": "t101", "task": "T-101, T-102", "tree": "t101"}
        rows = build.build_running([], [row], self.tasks_by_id, [], None, root=self.root, procs=[])
        self.assertEqual([(r["stage"], r["task"]) for r in rows], [("helper", "T-102"), ("held", "T-101")])
        busy = build._names_by_task([r for r in rows if r["stage"] not in ("waiting", "held")])
        self.assertEqual([build.task_status(self.tasks_by_id[i], busy) for i in ("T-101", "T-102")],
                         ["waiting", "progress"])

    def test_running_but_quiet_says_building(self):
        self.assertEqual(self._row_after(quiet_min=8), "Building")

    def test_resumed_after_a_handback_says_building(self):
        self.assertEqual(self._row_after("Paused.\nFate: left: x", resumed=True), "Building")

    def test_rows_are_short(self):
        coded = "eyJh" * 100
        self.assertEqual(build.short(f"open C:\\maps\\trainworld\\tools\\perf_bench.mjs {coded} C:/maps/o.json"),
                         "open perf_bench.mjs o.json")
        self.assertEqual(build.short("Running now on the board stays short, whatever the riders/day or the text of a claim says"),
                         "Running now on the board stays short, whatever the…")

        claim = {"name": "benchhold", "pid": 7, "note": f"bench hold: node trainworld/tools/perf_bench.mjs open {coded} o"}
        rows = build.build_running([], [], self.tasks_by_id, [], {"claims": [claim]}, root=self.root, procs=[])
        self.assertEqual((rows[0]["doing"], rows[0]["full"]), ("speed test: perf_bench open", claim["note"]))

    def test_figures_from_process_list_is_measuring(self):
        procs = ["5001 python trainworld/tools/agent_cargo.py --tree t106 figures --zones nyc"]
        running = build.build_running([], [], self.tasks_by_id, [{"name": "t106", "main": False}], None,
                                      root=self.root, procs=procs)
        self.assertEqual([(r["task"], r["stage"]) for r in running], [("T-106", "measuring")])

    def test_landing_lock_without_identifiable_tree_emits_nothing(self):
        lock = self.root / "data" / "work" / "landing.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"pid": os.getpid(), "since": "2026-12-09T16:00:00Z"}), encoding="utf-8")
        running = build.build_running([], [], self.tasks_by_id, [], None,
                                      root=self.root, procs=[])
        self.assertEqual(running, [])

    def test_helpers_cli_add_list_end(self):
        with redirect_stdout(io.StringIO()):
            rc = board_helpers.main(["add", "p1", "--stage", "planning", "--task", "T-107", "--root", str(self.root)])
        self.assertEqual(rc, 0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            board_helpers.main(["list", "--json", "--root", str(self.root)])
        rows = json.loads(buf.getvalue())
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["name"], rows[0]["stage"], rows[0]["task"]), ("p1", "planning", "T-107"))
        with redirect_stdout(io.StringIO()):
            rc = board_helpers.main(["end", "p1", "--root", str(self.root)])
        self.assertEqual(rc, 0)
        self.assertEqual(board_helpers.load(self.root), [])

    def test_display_only_watch_count_and_overlap_unchanged(self):
        """Her condition: watch's agent count (idle_line), start_candidates, and overlap.mjs give identical answers."""
        def git(*args):
            subprocess.run(["git", "-C", str(self.maps), *args] if args[0] != "-C" else ["git", *args],
                           check=True, capture_output=True, creationflags=NO_WINDOW)

        git("init", "-q", "-b", "master")
        git("config", "user.email", "t@example.com")
        git("config", "user.name", "t")
        (self.root / "tools").mkdir(parents=True, exist_ok=True)
        (self.root / "tools" / "a.py").write_text("one\n", encoding="utf-8")
        (self.root / "tools" / "b.py").write_text("one\n", encoding="utf-8")
        git("add", "-A")
        git("commit", "-q", "-m", "base")
        t101 = self.maps / ".tw-trees" / "t101"
        git("worktree", "add", "-q", "-b", "tw/t101", str(t101), "master")
        (self.maps / ".git" / "worktrees" / "t101" / "tw-copied-game-json.json").write_text("{}", encoding="utf-8")
        (t101 / "trainworld" / "tools" / "a.py").write_text("edited\n", encoding="utf-8")

        r = tasks.Root(str(self.root))
        r.save_board({"agents": [{"name": "t101", "tree": "t101", "task": "T-101"}], "upnext": ["T-102"]})

        def snapshot():
            with mock.patch.object(watch, "tw", return_value=self.root), \
                    mock.patch.object(watch.twpaths, "maps", return_value=self.maps):
                agents, upnext, others, _ = tasks.start_candidates(r)
                idle = watch.idle_line()
            ov_clash = subprocess.run(
                ["node", str(OVERLAP), "--json", "--maps", str(self.maps)],
                capture_output=True, text=True, creationflags=NO_WINDOW,
            )
            ov_launch_ok = subprocess.run(
                ["node", str(OVERLAP), "launch", "t102", "--files", "tools/b.py", "--maps", str(self.maps)],
                capture_output=True, text=True, creationflags=NO_WINDOW,
            )
            ov_launch_hit = subprocess.run(
                ["node", str(OVERLAP), "launch", "t102", "--files", "tools/a.py", "--maps", str(self.maps)],
                capture_output=True, text=True, creationflags=NO_WINDOW,
            )
            return (
                len(agents), upnext, others, idle,
                (ov_clash.returncode, ov_clash.stdout),
                (ov_launch_ok.returncode, ov_launch_ok.stdout),
                (ov_launch_hit.returncode, ov_launch_hit.stdout),
            )

        before = snapshot()

        # Add display-only helper rows + landing.lock + finished runner state
        board_helpers.add(self.root, "diag-1", "diagnosis", task="T-104")
        board_helpers.add(self.root, "plan-1", "planning", task="T-107")
        board_helpers.add(self.root, "help-1", "helper", topic="why zone opening is slower")
        lock = self.root / "data" / "work" / "landing.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"pid": os.getpid(), "since": "2026-12-09T16:00:00Z"}), encoding="utf-8")
        self._write_state("gemini", "t102", "t102", "T-102", status="done", pid=99999999)

        after = snapshot()
        self.assertEqual(before, after)
        self.assertEqual(before[0], 1)
        self.assertIn(f"idle: 1 of {tasks.TARGET_AGENTS} working.", before[3])
        self.assertEqual(before[5][0], 0)
        self.assertEqual(before[6][0], 1)

    def test_board_row_uses_task_title_never_launch_notes(self):
        """T-6057: board rows show the task's own title from TASKS.md (or --no-task for untasked launches), never --what."""
        r = tasks.Root(str(self.root))
        r.save_board({"agents": [], "upnext": []})

        # --what is removed from both launch and start
        for argv in (
            ["tasks.py", "--root", str(self.root), "launch", "t101", "--task", "T-101", "--what", "plan predates"],
            ["tasks.py", "--root", str(self.root), "start", "T-101", "--agent", "t101", "--what", "runs alone"],
        ):
            with mock.patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    tasks.main()
                self.assertNotEqual(cm.exception.code, 0)

        # Tasked launch writes no 'what' and board row reads the title from TASKS.md
        with redirect_stdout(io.StringIO()):
            code = tasks.cmd_launch(r, SimpleNamespace(
                names=["t104"], task="T-104", tree=None, model=None, diagnosis=None))
        self.assertEqual(code, 0)
        row = r.board()["agents"][0]
        self.assertNotIn("what", row)
        self.assertNotIn("no_task", row)

        # Even if a legacy board-live.json row carries 'what' or 'doing', build_running ignores it for both building and between
        alive_pid = os.getpid()
        dead_pid = 99999999
        self._write_state("gemini", "t101", "t101", "T-101", status="running", pid=alive_pid)
        self._write_state("gemini", "t102", "t102", "T-102", status="done", pid=dead_pid)
        raw_agents = [
            {"name": "t101", "task": "T-101", "tree": "t101", "what": "plan predates everything",
             "doing": "stale note", "started": "2026-12-09T15:50:00Z"},
            {"name": "t102", "task": "T-102", "tree": "t102", "what": "runs alone in sim/track",
             "started": "2026-12-09T15:40:00Z"},
            row,
        ]
        live_agents = build.filter_live_agents(raw_agents, root=self.root, alive_fn=lambda p: p == alive_pid)
        running = build.build_running(
            live_agents, raw_agents, self.tasks_by_id, [], None,
            root=self.root, procs=[],
        )
        by_name = {it["name"]: it for it in running}
        self.assertEqual(by_name["t101"]["doing"], "Building task.")
        self.assertEqual(by_name["t102"]["doing"], "Between runs task.")
        self.assertEqual(by_name["t104"]["doing"], "Diagnosis task.")

        # No-task launch keeps its --no-task reason on the board row, and a later start switches to the task's title
        with redirect_stdout(io.StringIO()):
            code = tasks.cmd_launch(r, SimpleNamespace(
                names=["maint"], task=None, no_task="bookkeeping sweep", tree=None, model=None, diagnosis=None))
        self.assertEqual(code, 0)
        maint = next(a for a in r.board()["agents"] if a["name"] == "maint")
        self.assertEqual(maint.get("no_task"), "bookkeeping sweep")
        self.assertNotIn("what", maint)
        running2 = build.build_running([maint], [maint], self.tasks_by_id, [], None, root=self.root, procs=[])
        self.assertEqual(running2[0]["doing"], "bookkeeping sweep")

        with redirect_stdout(io.StringIO()):
            code = tasks.cmd_start(r, SimpleNamespace(ids=["T-107"], agent="maint", model=None, tree=None))
        self.assertEqual(code, 0)
        maint = next(a for a in r.board()["agents"] if a["name"] == "maint")
        self.assertNotIn("no_task", maint)
        running3 = build.build_running([maint], [maint], self.tasks_by_id, [], None, root=self.root, procs=[])
        self.assertEqual(running3[0]["doing"], "Planning task.")

    def _add_report(self, name, task, text, at, kind="gemini", agent_type=None):
        folder = self.root / "notes" / "agent-reports"
        folder.mkdir(parents=True, exist_ok=True)
        rec = {"id": f"r-{time.time_ns()}", "name": name, "task": task, "at": at, "kind": kind, "text": text}
        if agent_type:
            rec["agent_type"] = agent_type
        (folder / f"{rec['id']}.json").write_text(json.dumps(rec), encoding="utf-8")

    def _iso(self, offset_s):
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + offset_s))

    def _add_launch(self, name, task, tree, offset_s=-600, readonly=None):
        row = {"t": self._iso(offset_s), "name": name, "tasks": [task], "tree": tree}
        if readonly:
            row["readonly"] = readonly
        p = self.root / tasks.run_history.LAUNCHES
        p.parent.mkdir(parents=True, exist_ok=True)
        tasks.run_history.append(str(p), row)

    def _add_landing(self, tree, tasks_list=(), left_list=(), offset_s=-30):
        p = self.root / tasks.run_history.LANDINGS
        p.parent.mkdir(parents=True, exist_ok=True)
        tasks.run_history.append(str(p), {
            "t": self._iso(offset_s), "tree": tree, "task": ",".join(tasks_list),
            "tasks": list(tasks_list), "left": list(left_list), "commit": "abc1234",
        })

    def test_released_built_unlanded_tasks_stand_in_waiting_to_land(self):
        # T-101: Fate: done, open tree, no landing -> Written
        self._add_launch("t101", "T-101", "t101", -900)
        self._add_report("t101", "T-101", "Done.\nFate: done", self._iso(-600))
        # T-102: Code written (even with Fate: left review note), open tree -> Written
        self._add_launch("t102", "T-102", "t102", -900)
        self._add_report("t102", "T-102", "**Code written**\nFate: left: review", self._iso(-600))
        # T-103: Code written then Fate: left -> excluded
        self._add_launch("t103", "T-103", "t103", -900)
        self._add_report("t103", "T-103", "Code written", self._iso(-700))
        self._add_report("t103", "T-103", "Still open.\nFate: left: rebase", self._iso(-500))
        # T-104: Fate: done then landed via --left -> excluded
        self._add_launch("t104", "T-104", "t104", -900)
        self._add_report("t104", "T-104", "Done.\nFate: done", self._iso(-600))
        self._add_landing("t104", left_list=["T-104"], offset_s=-300)
        # T-105: Fate: done but tree removed (not in worktrees_list) -> excluded
        self._add_launch("t105", "T-105", "t105", -900)
        self._add_report("t105", "T-105", "Done.\nFate: done", self._iso(-600))
        # T-106: stopped board-live.json row with Code written -> Written, emitted once
        self._add_launch("t106", "T-106", "t106", -900)
        self._add_report("t106", "T-106", "Code written\ncompiles", self._iso(-600))
        self._write_state("gemini", "t106", "t106", "T-106", status="done", pid=99999999)
        raw_t106 = {"name": "t106", "task": "T-106", "tree": "t106", "started": self._iso(-900)}
        # T-108 waits on Anita -> stays in "you"; T-109 waits on another task -> held apart with its reason
        self._add_launch("t108", "T-108", "t108", -900)
        self._add_report("t108", "T-108", "Done.\nFate: done", self._iso(-600))
        self._add_launch("t109", "T-109", "t109", -900)
        self._add_report("t109", "T-109", "Done.\nFate: done", self._iso(-600))

        wt = [{"name": "maps", "main": True}] + [{"name": n, "main": False} for n in ("t101", "t102", "t103", "t104", "t106", "t108", "t109")]
        rows = build.build_running([], [raw_t106], self.tasks_by_id, wt, None, root=self.root, procs=[])
        by_task = {r["task"]: r for r in rows}
        self.assertEqual(sorted(by_task), ["T-101", "T-102", "T-106", "T-109"])
        self.assertEqual((by_task["T-101"]["stage"], by_task["T-101"]["stage_label"]), ("waiting", "Written"))
        for tid in ("T-102", "T-106"):
            self.assertEqual((by_task[tid]["stage"], by_task[tid]["stage_label"], by_task[tid]["reason"]),
                             ("held", "Held", "awaiting review"))
        self.assertEqual((by_task["T-109"]["stage"], by_task["T-109"]["stage_label"], by_task["T-109"]["reason"]),
                         ("held", "Held", "waits for T-101, still open"))
        self.assertEqual(sum(1 for r in rows if r["task"] == "T-106"), 1)
        self.assertEqual(by_task["T-101"]["doing"], "Building task.")
        waiting_ids = {r["task"] for r in rows if r["stage"] == "waiting"}
        self.assertEqual(waiting_ids, {"T-101"})
        self.assertEqual(build.task_status(self.tasks_by_id["T-109"], {}, None, waiting_ids), "after")
        self.assertEqual(build.task_status(self.tasks_by_id["T-108"], {}, None, {"T-108"}), "you")

    def test_held_built_tasks_stand_apart_with_reason_and_target_stays_normal(self):
        # 12-28 case: 9 built tasks (4 held for world data, 1 waiting on open task, 4 ready) -> Waiting to land has 4, Held has 5, target stays 6.
        lines = ["# Tasks\n\n"]
        for i in range(1, 5):
            lines.append(f"- T-{200 + i} [P2] {{L:x}} {{waits:world data's night run}} World held {i}.\n")
        lines.append("- T-205 [P2] {L:x} {after:T-206} Waits on next part.\n")
        for i in range(6, 10):
            lines.append(f"- T-{200 + i} [P2] {{L:x}} Ready to land {i}.\n")
        text = "".join(lines)
        (self.root / "TASKS.md").write_text(text, encoding="utf-8")
        r = tasks.Root(str(self.root))
        ends = tasks.ends_of(r, [])
        tasks_by_id = {t["id"]: t for t in build.parse_tasks(text, ends)}
        wt = [{"name": "maps", "main": True}]
        for i in range(1, 10):
            tid, tree = f"T-{200 + i}", f"t{200 + i}"
            (self.maps / ".tw-trees" / tree).mkdir(parents=True, exist_ok=True)
            self._add_launch(tree, tid, tree, -900)
            self._add_report(tree, tid, "Done.\nFate: done", self._iso(-600))
            wt.append({"name": tree, "main": False})

        rows = build.build_running([], [], tasks_by_id, wt, None, root=self.root, procs=[], ends=ends)
        waiting = [row for row in rows if row["stage"] == "waiting"]
        held = [row for row in rows if row["stage"] == "held"]
        self.assertEqual(sorted(row["task"] for row in waiting), ["T-206", "T-207", "T-208", "T-209"])
        self.assertTrue(all(row.get("reported") for row in waiting))
        self.assertEqual(sorted(row["task"] for row in held), ["T-201", "T-202", "T-203", "T-204", "T-205"])
        held_by_task = {row["task"]: row for row in held}
        self.assertEqual(held_by_task["T-201"]["reason"], "waits for world data's night run")
        self.assertEqual(held_by_task["T-205"]["reason"], "waits for T-206, still open")
        self.assertEqual(build.startlist.agent_target(r, ends), (tasks.TARGET_AGENTS, 4))

    def test_landing_round_shows_all_trees_before_lock_and_ignores_quoted_and_dry_run(self):
        self._add_launch("t101b", "T-101", "t101b", -900)
        self._add_report("t101b", "T-101", "Done.\nFate: done", self._iso(-600))
        self._add_launch("t102", "T-102", "t102", -900)
        self._add_report("t102", "T-102", "Done.\nFate: done", self._iso(-600))
        wt = [{"name": "maps", "main": True}, {"name": "t101b", "main": False}, {"name": "t102", "main": False}]
        procs = [
            '4101 "c:/program files/nodejs/node.exe" "c:/maps/trainworld/checks/agent-tree.mjs" '
            'finish t101b "fix a --and t103" --task t-101 --outcome ok '
            '--and t102 "second --dry-run" --task t-102 --outcome ok',
            '4102 node trainworld/checks/agent-tree.mjs finish t104 "dry" --dry-run',
            '4103 git grep "node trainworld/checks/agent-tree.mjs finish t105"',
        ]
        rows = build.build_running([], [], self.tasks_by_id, wt, None, root=self.root, procs=procs)
        self.assertEqual([(r["task"], r["stage"], r["stage_label"]) for r in rows], [
            ("T-101", "landing", "Landing"),
            ("T-102", "landing", "Landing"),
        ])
        self.assertEqual(rows[0]["doing"], "Building task.")
        self.assertEqual(rows[1]["doing"], "Between runs task.")

    def test_resumed_claude_builder_off_board_shows_as_building(self):
        now = time.time()
        stamp = lambda s: time.strftime(LOCAL, time.localtime(s))

        def mk(name, task, lines, log_age=30):
            run = self.maps / "artifacts" / "trainworld" / "claude" / "builders" / f"{name}-20261228-100000"
            run.mkdir(parents=True)
            (run / "state.json").write_text(
                json.dumps({"name": name, "kind": "builder", "tree": name, "task": task, "started": stamp(now - 3600)}),
                encoding="utf-8",
            )
            log = run / "guard.log"
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.utime(log, (now - log_age,) * 2)

        # Resumed after handback and released, even with a prior Fate: done report -> Building (not Waiting)
        self._add_launch("t101", "T-101", "t101", -3600)
        self._add_report("t101", "T-101", "Done.\nFate: done", self._iso(-1800), kind="handback", agent_type="tw-builder")
        mk("t101", "T-101", [f"{stamp(now - 1800)} SubagentHandback allow", f"{stamp(now - 30)} Bash allow git status"])
        # Quiet resumed builder -> not shown
        mk("t102", "T-102", [f"{stamp(now - 1800)} SubagentHandback allow", f"{stamp(now - 900)} Bash allow git status"], log_age=900)
        # Closed handback with no activity after -> not shown
        mk("t103", "T-103", [f"{stamp(now - 60)} Bash allow git status", f"{stamp(now - 30)} SubagentHandback allow"])

        wt = [{"name": "maps", "main": True}, {"name": "t101", "main": False}]
        rows = build.build_running([], [], self.tasks_by_id, wt, None, root=self.root, procs=[])
        self.assertEqual([(r["task"], r["stage"], r["stage_label"], r["doing"]) for r in rows], [
            ("T-101", "building", "Building", "Building task."),
        ])


if __name__ == "__main__":
    unittest.main()
