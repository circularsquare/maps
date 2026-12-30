"""watch.py's shared-folder, landing and idle checks.

    python trainworld/board/test_watch.py
"""
import io
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import testroot  # noqa: E402
import watch  # noqa: E402

watch.tasks.TARGET_AGENTS = 7  # the tests' own, so the setting can change


class SharedTest(unittest.TestCase):
    def test_park_reports_removal_even_without_a_target(self):
        with mock.patch.object(watch.subprocess, "run") as run:
            run.return_value.stdout = "keep active: a worker runs in it\nparked 0 trees, 0.0 GB freed"
            self.assertIsNone(watch.park_check({}))
            removed = "removed t1: task closed, nothing unlanded"
            run.return_value.stdout = removed + "\n" + run.return_value.stdout
            message = watch.park_check({})
            self.assertIn(removed, message)
            self.assertNotIn("active", message)

    def test_park_warns_once_after_repeated_failures_and_rearms_on_success(self):
        testroot.make(self)
        keys = ("quiet", "shared", "busy", "disk", "idle", "floor", "upnext", "upnext_poll", "trees", "prune", "standing")
        watch._save_state(watch.state_path(), {"due": dict.fromkeys(keys, 1e9) | {"park": 0}})
        failed = subprocess.CalledProcessError(1, "park", stderr="park: cannot read cores.json\n")
        timeout = subprocess.TimeoutExpired("park", 900)
        ok = subprocess.CompletedProcess("park", 0, stdout="parked 0 trees")
        passes = [timeout, ok, failed, failed, failed, failed, ok, timeout, timeout, timeout]
        with mock.patch.object(watch.subprocess, "run", side_effect=passes), mock.patch.object(watch.inbox, "send") as send:
            for i in range(len(passes)):
                watch.tick(now=i * watch.PARK_EVERY)
                self.assertEqual(send.call_count, int(i >= 4) + int(i >= 9))
            self.assertIn("cannot read cores.json", send.call_args_list[0].args[0])
            self.assertIn("timed out", send.call_args.args[0])
            self.assertEqual(send.call_args.kwargs, {"tw": watch.tw(), "roles": ("main",), "backlog": False})

    def test_a_wipe_is_reported_once_with_its_size_and_on_purpose_deletes_are_not(self):
        root = testroot.make(self)
        work = root / "data" / "work"
        for name, size in (("res9/a.bin", 300), ("res9/b.bin", 200), ("terrain/c.bin", 400), ("rebuildq/state.json", 50),
                           ("pre-T1/packs/p.bin", 900), ("glyphs/g.bin", 10)):
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_bytes(b"x" * size)
        (root / "TASKS.md").write_text("- T-1 [P1] x\n" * 20, encoding="utf-8")
        with mock.patch.object(watch, "SHARED_MIN", 100):
            self.assertEqual(watch.shared_check(), [])            # the first listing has nothing to compare with
            for f in ("res9/a.bin", "res9/b.bin", "terrain/c.bin", "pre-T1/packs/p.bin", "glyphs/g.bin"):
                (work / f).unlink()
            (work / "rebuildq" / "state.json").write_text("{}", encoding="utf-8")   # kept under a tenth: counts as lost
            (root / "TASKS.md").unlink()
            lines = watch.shared_check()
            self.assertEqual(len(lines), 2)
            # biggest first; pre-T1 is rebuildq's to prune
            self.assertRegex(lines[0], r"^missing: data/work lost 0\.0 MB in 4 files since \d\d-\d\d \d\d:\d\d "
                                       r"\(res9 0\.0 MB, terrain 0\.0 MB, rebuildq 0\.0 MB, glyphs 0\.0 MB\); ")
            self.assertRegex(lines[1], r"^missing: TASKS.md lost 0\.0 MB in 1 files since ")
            self.assertEqual(watch.shared_check(), [])            # reported against the listing before, not again


    def test_freeze_rotation_is_not_a_loss_but_other_freeze_deletes_are(self):
        root = testroot.make(self)
        names = [f"20260101-00000{i}" for i in range(watch.freeze.KEEP + 3)]
        dirs = [root / "data" / "frozen" / n for n in names]
        for i, d in enumerate(dirs):
            (d / "game").mkdir(parents=True)
            (d / "game" / "registry.json").write_text('{"cities": []}', encoding="utf-8")
            man = {"missing": [], "dropped": {}, "files": {"packs/market-drives.bin": [1, 1]} if i == 1 else {}}
            (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            (d / "p.bin").write_bytes(b"x" * 1000)
        with mock.patch.object(watch, "SHARED_MIN", 100):
            watch.shared_check()
            shutil.rmtree(dirs[0])
            self.assertEqual(watch.shared_check(), [])
            for i in (1, -2):       # the kept publishable freeze, and one among the newest KEEP
                shutil.rmtree(dirs[i])
                (line,) = watch.shared_check()
                self.assertIn(f"({names[i]} ", line)

    def test_solve_stage_is_skipped_while_other_built_entries_are_watched(self):
        root = testroot.make(self)
        built = root / "data" / "built"
        for rel, size in (("solve/casablanca/tree/p.bin", 900), ("worldplan/plan.bin", 500)):
            (built / rel).parent.mkdir(parents=True, exist_ok=True)
            (built / rel).write_bytes(b"x" * size)
        with mock.patch.object(watch, "SHARED_MIN", 100):
            self.assertEqual(watch.shared_check(), [])
            listing = json.loads((root / "notes" / "watch-shared.json").read_text(encoding="utf-8"))["places"]
            self.assertNotIn("solve", listing["data/built"][2])
            self.assertIn("worldplan", listing["data/built"][2])
            shutil.rmtree(built / "solve")
            self.assertEqual(watch.shared_check(), [])
            shutil.rmtree(built / "worldplan")
            (line,) = watch.shared_check()
            self.assertRegex(line, r"^missing: data/built lost 0\.0 MB in 1 files since \d\d-\d\d \d\d:\d\d \(worldplan 0\.0 MB\); ")
            # An older watch-shared.json that still listed data/built/solve does not alarm on the first check after upgrade.
            stale = {"data/built": [900, 1, {"solve": [900, 1]}]}
            self.assertEqual(watch.shared_lines(stale, {"data/built": [0, 0, {}]}, "12-10 12:00"), [])


class LandTest(unittest.TestCase):
    def test_finished_unread_trees_are_offered_once_per_report_sim_free_first(self):
        root = testroot.make(self)
        box = watch.reports.Box(str(root))
        heads = [f"- T-{i} [P2] {{L:x}} Open task." for i in range(1, 9)]
        heads[6] += " {after:a-2026-12-15-3}"
        (root / "TASKS.md").write_text("\n".join(heads), encoding="utf-8")
        (root / "notes" / "asks.json").write_text('[{"id":"a-2026-12-15-3","title":"Which route?"}]', encoding="utf-8")

        def run(tree, text, status="done", changed=(), hour=10, reviewed=False):
            (root.parent / ".tw-trees" / tree).mkdir(parents=True, exist_ok=True)
            d = root.parent / "artifacts" / "trainworld" / "claude" / "agents" / f"{tree}-{hour}"
            d.mkdir(parents=True)
            launched = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 600))
            with open(root / "notes" / "launches.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": launched, "name": tree, "tasks": [f"T-{tree}"], "tree": tree}) + "\n")
            report = box.add(tree, text, task=f"T-{tree}", kind="claude")
            state = {"tree": tree, "task": f"T-{tree}", "status": status, "report": report["id"],
                     "changed": list(changed), "started": f"2026-01-01 {hour}:00:00"}
            (d / "state.json").write_text(json.dumps(state), encoding="utf-8")
            if reviewed:
                rdir = root.parent / "artifacts" / "trainworld" / "review"
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / f"{tree}-T-{tree}-final-20260101-1.md").write_text("VERDICT: PASS\n", encoding="utf-8")

        told = set()
        run("1", "done a\nFate: done", changed=["trainworld/sim/src/x.rs"], reviewed=True)
        run("2", "**Code written**: b")
        run("3", "Timed out", status="timeout")
        self.assertEqual(watch.land_lines(told), [])
        run("4", "done d\nFate: done")
        lock = root / "data" / "work" / "landing.lock"
        lock.parent.mkdir(parents=True)
        lock.write_text("{}", encoding="utf-8")
        self.assertEqual(watch.land_lines(told), [])
        lock.unlink()
        run("5", "done e\nFate: done")
        run("6", "Fate: left: x")
        run("7", "done but waiting for her answer\nFate: done")
        # Box.add normally files questions on arrival; this report still needs filing.
        with mock.patch.object(watch.reports, "file_asks"):
            run("8", "Ask Anita: Which station?\nFate: done")
        with mock.patch.object(watch, "overlap", return_value=None):
            self.assertEqual(watch.land_lines(told), [])
            self.assertEqual(told, set())
        with mock.patch.object(watch, "with_work", lambda trees: set(trees) - {"5"}):
            ((line, tids),) = watch.land_lines(told)
            self.assertRegex(line, r'finish 4 "<sentence>" --task T-4 .* --and 1 "<sentence>" --task T-1 ')
            self.assertEqual(tids, ["T-4", "T-1"])
            self.assertEqual(watch.land_lines(told), [])
            builder = root.parent / "artifacts" / "trainworld" / "claude" / "builders" / "bench"
            builder.mkdir(parents=True)
            state = dict(name="bench", kind="builder", tree="4", task="T-4", started=time.strftime("%Y-%m-%d %H:%M:%S"))
            (builder / "state.json").write_text(json.dumps(state), encoding="utf-8")
            self.assertEqual(watch.land_lines(set()), [])
            self.assertEqual(watch.land_lines(told), [])
            (builder / "state.json").unlink()
            self.assertEqual(watch.land_lines(told), [])
            run("4", "working", status="running", hour=11)
            self.assertEqual(watch.land_lines(set()), [])
            run("4", "revised report\nFate: done", hour=12)
            ((_, tids),) = watch.land_lines(told)
            self.assertEqual(tids, ["T-4", "T-1"])
            self.assertEqual(watch.land_lines(told), [])


def write_plan(root, tid, path):
    text = f"## Production files\n- {path}\n\nVERDICT: simplest\n"
    (root / "notes" / f"{tid}-plan.md").write_text(text, encoding="utf-8")


class IdleTest(unittest.TestCase):
    def setUp(self):
        self.busy = set()   # trees another owner's files hold back

        def answers(r, items):
            return [{"files": [], "refused": [], "blocks": [{"line": "busy"}] if i["tree"] in self.busy else [], "meets": []}
                    for i in items]

        overlap = mock.patch.object(watch.tasks, "overlap_answers", answers)
        overlap.start()
        self.addCleanup(overlap.stop)

    def test_only_up_next_is_offered_to_start(self):
        root = testroot.make(self)
        (root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-5486 [P2] {L:x} Queued head. Open.\n"
            "- T-5487 [P2] {L:x} {after:T-5486} Waits on queued. Open.\n"
            "- T-5875 [P2] {L:x} Bigger chain outside Up next. Open.\n"
            "- T-5876 [P2] {L:x} {after:T-5875} Chain 1. Open.\n"
            "- T-5877 [P2] {L:x} {after:T-5876} Chain 2. Open.\n"
            "- T-5878 [P2] {L:x} {after:T-5877} Chain 3. Open.\n"
            "- T-5900 [P2] {L:x} Second planned add. Open.\n",
            encoding="utf-8",
        )
        for tid, path in (("T-5486", "trainworld/tools/tasks.py"), ("T-5875", "trainworld/board/watch.py"),
                          ("T-5900", "trainworld/board/build.py")):
            write_plan(root, tid, path)
        (root / "notes" / "board-live.json").write_text(
            json.dumps({"agents": [{"name": "a", "task": ""}], "upnext": ["T-5486"]}), encoding="utf-8")

        # A planned task outside Up next is the upnext line's to add, not a start.
        self.assertEqual(watch.idle_line(), "idle: 1 of 7 working. Start: brief.py T-5486")
        self.busy = {"t5486"}
        self.assertIsNone(watch.idle_line())

    def test_reported_or_landing_task_stays_out_of_start_candidates_and_idle_line(self):
        root = testroot.make(self)
        (root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-5861 [P1] {L:x} Mid-landing task (taking, 2026-12-10, agent t5861)\n"
            "- T-5877 [P1] {L:x} Reported waiting for review (taking, 2026-12-10, agent t5877)\n"
            "- T-6101 [P2] {L:x} Ready task. Open.\n",
            encoding="utf-8",
        )
        write_plan(root, "T-6101", "trainworld/board/watch.py")
        (root / "notes" / "board-live.json").write_text(json.dumps({
            "agents": [
                {"name": "t5861", "tree": "t5861", "task": "T-5861"},
                {"name": "t5877", "tree": "t5877", "task": "T-5877"},
            ],
            "upnext": ["T-5861", "T-5877", "T-6101"],
        }), encoding="utf-8")
        _, upnext, others, _ = watch.tasks.start_candidates(watch.tasks.Root(str(root)))
        self.assertEqual(upnext, ["T-6101"])
        self.assertEqual(others, [])
        line = watch.idle_line()
        self.assertEqual(line, "idle: 2 of 7 working. Start: brief.py T-6101")
        with mock.patch.object(watch.tasks, "plan_entries", side_effect=watch.tasks.PlanError("cannot resolve path")):
            self.assertIsNone(watch.idle_line())
        self.assertIsNone(watch.upnext_line())
        dirty = "plan is not committed at HEAD: commit trainworld/notes/T-6101-plan.md first"
        with mock.patch.object(watch.tasks, "uncommitted_plans", return_value={"T-6101": dirty}):
            self.assertIn("Start: commit trainworld/notes/T-6101-plan.md, then: brief.py T-6101", watch.idle_line())
            self.busy = {"t6101"}
            self.assertIsNone(watch.idle_line())

    @mock.patch.object(watch.tasks, "UPNEXT_MIN", 2)
    def test_upnext_line_alerts_below_min_at_any_agent_count(self):
        root = testroot.make(self)
        (root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-1 [P2] {L:x} First. Open.\n"
            "- T-2 [P2] {L:x} Second. Open.\n"
            "- T-3 [P2] {L:x} Third. Open.\n",
            encoding="utf-8",
        )
        write_plan(root, "T-1", "trainworld/board/watch.py")
        write_plan(root, "T-2", "trainworld/tools/tasks.py")
        busy_agents = [{"name": f"a{i}", "task": ""} for i in range(watch.tasks.TARGET_AGENTS)]
        (root / "notes" / "board-live.json").write_text(json.dumps({"agents": busy_agents, "upnext": ["T-1"]}), encoding="utf-8")

        self.assertEqual(watch.tasks.UPNEXT_MIN, 2)
        self.assertIsNone(watch.idle_line())
        line = watch.upnext_line()
        self.assertEqual(line, "Up next has 1 startable (keep 2); add T-2 (tasks.py upnext add); plan needed: T-3")

        (root / "notes" / "board-live.json").write_text(json.dumps({"agents": busy_agents, "upnext": ["T-1", "T-2"]}), encoding="utf-8")
        self.assertIsNone(watch.upnext_line())


class StartNowTest(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.meets = {}   # tree -> the earlier trees whose files it meets

        def answers(r, items):
            return [{"files": [], "refused": [], "blocks": [], "meets": self.meets.get(i["tree"], [])} for i in items]

        overlap = mock.patch.object(watch.tasks, "overlap_answers", answers)
        overlap.start()
        self.addCleanup(overlap.stop)
        ids = range(1, 5)
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n" + "".join(f"- T-{i} [P2] {{L:x}} A task. Open.\n" for i in ids), encoding="utf-8")
        for i in ids:
            write_plan(self.root, f"T-{i}", "trainworld/board/watch.py")
        self.board([])

    def board(self, agents):
        (self.root / "notes" / "board-live.json").write_text(
            json.dumps({"agents": agents, "upnext": ["T-1", "T-2", "T-3", "T-4"]}), encoding="utf-8")

    def line(self):
        return watch.idle_line()

    def test_every_startable_task_and_no_cores(self):
        self.board([{"name": "a", "task": ""}, {"name": "b", "task": ""}])
        self.assertEqual(self.line(), "idle: 2 of 7 working. Start: brief.py T-1 | brief.py T-2 | brief.py T-3 | brief.py T-4")

    def test_of_two_on_the_same_files_the_first(self):
        self.meets = {"t2": ["t1"], "t3": ["t2"]}   # T-2 is left out, so it holds nothing against T-3
        self.assertEqual(self.line(), "idle: 0 of 7 working. Start: brief.py T-1 | brief.py T-3 | brief.py T-4")

    def test_a_reported_row_takes_no_slot_until_it_logs_again(self):
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
        self.board([{"name": "a", "tree": "a", "task": "", "started": started}])
        watch.reports.Box(str(self.root)).add("a", "Code written: x", kind="claude")
        self.assertTrue(self.line().startswith("idle: 0 of 7 working."))
        run = self.root.parent / "artifacts" / "trainworld" / "claude" / "builders" / "a-20260101-000000"
        run.mkdir(parents=True)
        (run / "guard.log").write_text("x\n", encoding="utf-8")
        os.utime(run / "guard.log", (time.time() + 600,) * 2)
        self.assertTrue(self.line().startswith("idle: 1 of 7 working."))

    def test_a_resumed_claude_worker_takes_its_slot_again(self):
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
        self.board([{"name": "a", "tree": "a", "task": "", "started": started}])
        watch.reports.Box(str(self.root)).add("a", "Code written: x", kind="claude")
        run = self.root.parent / "artifacts" / "trainworld" / "claude" / "agents" / "a-20260101-000000"
        run.mkdir(parents=True)
        (run / "state.json").write_text(json.dumps({"name": "a", "tree": "a", "status": "running", "pid": os.getpid(),
                                                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
        (run / "runner.txt").write_text("resumed\n", encoding="utf-8")
        os.utime(run / "runner.txt", (time.time() + 600,) * 2)
        with mock.patch.object(watch.run_history, "same_process", return_value=True):
            self.assertTrue(self.line().startswith("idle: 1 of 7 working."))

    def test_past_the_retry_limit_is_not_offered_even_with_a_plan_to_commit(self):
        for i in range(watch.tasks.RETRY_RUNS):
            watch.run_history.record_launch(str(self.root), f"run{i}", ["T-1"], "t1")
        dirty = {"T-1": "Not launched: T-1: plan is not committed at HEAD: commit x.md first"}
        failed = {"T-2": "Not launched: T-2: could not check git status of plan files: no"}
        self.meets = {"t3": ["t2"]}   # T-2 can't start, so it holds nothing against T-3
        with mock.patch.object(watch.tasks, "uncommitted_plans", return_value={**dirty, **failed}):
            self.assertEqual(self.line(), "idle: 0 of 7 working. Start: brief.py T-3 | brief.py T-4")

    @mock.patch.object(watch.tasks, "MAX_AGENTS", 9)
    def test_resumed_builders_off_board_count_once_while_active(self):
        now = time.time()

        def stamp(epoch):
            return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(epoch))

        def builder(tree, stamp_tag, started, log_age, lines):
            run = self.root.parent / "artifacts" / "trainworld" / "claude" / "builders" / f"{tree}-{stamp_tag}"
            run.mkdir(parents=True)
            (run / "state.json").write_text(
                json.dumps({"name": tree, "kind": "builder", "tree": tree, "started": stamp(started)}),
                encoding="utf-8",
            )
            log = run / "guard.log"
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.utime(log, (now - log_age,) * 2)

        # Resumed after handback and active: counts (even though initial start was hours ago).
        builder("resumed", "20261227-100000", now - 5 * 3600, 60,
                [f"{stamp(now - 3600)} SubagentHandback allow", f"{stamp(now - 60)} Bash allow git status"])
        # Quiet for over 10 minutes: doesn't count.
        builder("quiet", "20261227-100000", now - 5 * 3600, watch.startlist.RESUMED_WINDOW + 10,
                [f"{stamp(now - 3600)} SubagentHandback allow", f"{stamp(now - 700)} Bash allow git status"])
        # Handed back recently with no line after: doesn't count.
        builder("closed", "20261227-100000", now - 3600, 60,
                [f"{stamp(now - 120)} Bash allow git status", f"{stamp(now - 60)} SubagentHandback allow"])
        # Already on the board: not counted twice.
        builder("onboard", "20261227-100000", now - 3600, 60, [f"{stamp(now - 60)} Bash allow git status"])
        # Two folders for the same tree, both active: counted once.
        builder("dup", "20261227-100000", now - 7200, 60, [f"{stamp(now - 60)} Bash allow git status"])
        builder("dup", "20261227-120000", now - 3600, 60, [f"{stamp(now - 60)} Bash allow git diff"])
        # Older folder touched recently, newer folder quiet: newest wins, so not counted.
        builder("stale-new", "20261227-100000", now - 7200, 60, [f"{stamp(now - 60)} Bash allow git status"])
        builder("stale-new", "20261227-120000", now - 3600, watch.startlist.RESUMED_WINDOW + 10,
                [f"{stamp(now - 700)} Bash allow git status"])

        self.board([{"name": "onboard", "tree": "onboard", "task": ""}])
        # onboard (1) + resumed (1) + dup (1) = 3 working.
        self.assertTrue(self.line().startswith("idle: 3 of 7 working."))

        # Also counts against MAX_AGENTS (8 board rows + 2 off-board resumed = 10 > 9).
        rows = [{"name": "onboard", "tree": "onboard", "task": ""}] + [
            {"name": f"f{i}", "tree": f"f{i}", "task": ""} for i in range(watch.tasks.MAX_AGENTS - 2)]
        self.board(rows)
        with mock.patch.object(watch.startlist, "working_agents", return_value=rows[:1]):
            self.assertEqual(self.line(), "idle: 3 of 7 working. 10 on the board (max 9): release finished agents")

    def _finish_task(self, tid, text="Done.\nFate: done", offset_s=-600, tree=None):
        tree = tree or f"t{tid[2:]}"
        (self.root.parent / ".tw-trees" / tree).mkdir(parents=True, exist_ok=True)
        launched = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + offset_s - 300))
        reported = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + offset_s))
        with open(self.root / "notes" / "launches.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": launched, "name": tree, "tasks": [tid], "tree": tree}) + "\n")
        box = watch.reports.Box(str(self.root))
        rec = box.add(tree, text, task=tid, kind="gemini")
        p = Path(box.dir) / f"{rec['id']}.json"
        rec["at"] = reported
        p.write_text(json.dumps(rec), encoding="utf-8")

    def test_target_drops_on_landing_backlog_and_recovers(self):
        import handoff
        extra = "".join(f"- T-{i} [P2] {{L:x}} Built task {i}. Open.\n" for i in range(10, 16))
        unplanned = "- T-20 [P2] {L:x} Unplanned task. Open.\n- T-21 [P2] {L:x} Second unplanned. Open.\n"
        (self.root / "TASKS.md").write_text(
            (self.root / "TASKS.md").read_text(encoding="utf-8") + extra + unplanned, encoding="utf-8")
        for i in range(10, 16):
            self._finish_task(f"T-{i}")
        self.board([{"name": "a", "task": ""}, {"name": "b", "task": ""}])
        r = watch.tasks.Root(str(self.root))
        self.assertEqual(watch.startlist.agent_target(r), (watch.tasks.BACKLOG_TARGET, 6))
        self.assertEqual(
            self.line(),
            "idle: 2 of 4 working (6 wait to land; plans and reading only). "
            "Land: T-10, T-11, T-12, T-13, T-14, T-15. Plan: T-20, T-21",
        )
        # Even with nothing to plan, Land: alone is enough to send the lowered idle line.
        write_plan(self.root, "T-20", "trainworld/board/watch.py")
        write_plan(self.root, "T-21", "trainworld/board/watch.py")
        self.assertEqual(
            self.line(),
            "idle: 2 of 4 working (6 wait to land; plans and reading only). "
            "Land: T-10, T-11, T-12, T-13, T-14, T-15",
        )
        self.assertIn("(target 4, 6 wait to land)", handoff.board_line(r.board(), target=4, waiting=6))
        # At 4 working, idle line goes quiet.
        self.board([{"name": f"a{i}", "task": ""} for i in range(4)])
        self.assertIsNone(self.line())
        # Land one task while its tree still stands -> 5 waiting (<= BACKLOG_AT) -> target returns to normal.
        with open(self.root / "notes" / "landings.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60)),
                                "tree": "t10", "tasks": ["T-10"], "commit": "abc1234"}) + "\n")
        self.assertTrue((self.root.parent / ".tw-trees" / "t10").is_dir())
        self.assertEqual(watch.startlist.agent_target(r), (watch.tasks.TARGET_AGENTS, 5))
        self.assertEqual(self.line(), "idle: 4 of 7 working. Start: brief.py T-1 | brief.py T-2 | brief.py T-3")

    def test_resumed_builder_fix_verdict_unreviewed_and_landed_tree_do_not_count(self):
        # T-401: resumed Claude builder (open guard.log) after earlier Fate: done -> excluded
        # T-402: sim/ change with VERDICT: FIX 1 newer than Fate: done -> excluded
        # T-403: sim/ change with no review -> excluded
        # T-404: sim/ change with VERDICT: PASS -> counts
        # T-405: tools/ change (outside sim/app/pipeline), no review -> counts
        # T-406: landed in landings.jsonl while tree still stands -> excluded
        # T-407: sim/ change with VERDICT: FIX 1 followed by newer Fate: done -> counts (no second review due)
        # T-408: sim/ change with PLAN CHANGE: followed by newer Fate: done -> stays excluded until new review
        rows = "".join(f"- T-{i} [P2] {{L:x}} Task {i}. Open.\n" for i in range(401, 409))
        (self.root / "TASKS.md").write_text(
            (self.root / "TASKS.md").read_text(encoding="utf-8") + rows, encoding="utf-8")
        for i in range(401, 407):
            self._finish_task(f"T-{i}", offset_s=-600)
        for i in (407, 408):
            self._finish_task(f"T-{i}", offset_s=-100)
        # T-401: resumed builder session still open
        now = time.time()
        stamp = lambda s: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s))
        bdir = self.root.parent / "artifacts" / "trainworld" / "claude" / "builders" / "t401-20261228-100000"
        bdir.mkdir(parents=True)
        (bdir / "state.json").write_text(json.dumps({"name": "t401", "kind": "builder", "tree": "t401",
                                                     "task": "T-401", "started": stamp(now - 3600)}), encoding="utf-8")
        (bdir / "guard.log").write_text(f"{stamp(now - 600)} SubagentHandback allow\n"
                                        f"{stamp(now - 30)} Bash allow git status\n", encoding="utf-8")
        # T-402, T-403, T-404, T-407, T-408: runner state records sim/ change
        for tid, tree in (("T-402", "t402"), ("T-403", "t403"), ("T-404", "t404"), ("T-407", "t407"), ("T-408", "t408")):
            adir = self.root.parent / "artifacts" / "trainworld" / "gemini" / "agents" / f"{tree}-1"
            adir.mkdir(parents=True)
            (adir / "state.json").write_text(json.dumps({
                "name": tree, "tree": tree, "task": tid, "status": "done",
                "changed": ["trainworld/sim/src/x.rs"], "started": stamp(now - 900),
            }), encoding="utf-8")
        rdir = self.root.parent / "artifacts" / "trainworld" / "review"
        rdir.mkdir(parents=True, exist_ok=True)
        # T-402: FIX newer than report (-600s) -> blocked
        (rdir / "t402-T-402-final-20261228-1.md").write_text("1. Bug\nVERDICT: FIX 1\n", encoding="utf-8")
        (rdir / "t404-T-404-final-20261228-1.md").write_text("Looks good\nVERDICT: PASS\n", encoding="utf-8")
        # T-407: FIX older (-300s) than newer Fate: done (-100s) -> cleared
        p407 = rdir / "t407-T-407-code-written-20261228-1.md"
        p407.write_text("1. Fix edge case\nVERDICT: FIX 1\n", encoding="utf-8")
        os.utime(p407, (now - 300, now - 300))
        # T-408: PLAN CHANGE older (-300s) than newer Fate: done (-100s) -> stays blocked
        p408 = rdir / "t408-T-408-code-written-20261228-1.md"
        p408.write_text("**1. PLAN CHANGE:** new rule\nVERDICT: FIX 1\n", encoding="utf-8")
        os.utime(p408, (now - 300, now - 300))
        # T-406: landed while tree still stands
        with open(self.root / "notes" / "landings.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 60)),
                                "tree": "t406", "tasks": ["T-406"], "commit": "abc1234"}) + "\n")

        r = watch.tasks.Root(str(self.root))
        self.assertEqual(sorted(watch.startlist.ready_to_land(r)), ["T-404", "T-405", "T-407"])
        self.assertEqual(watch.startlist.agent_target(r), (watch.tasks.TARGET_AGENTS, 3))
        # A new PASS review clears T-408's PLAN CHANGE hold.
        (rdir / "t408-T-408-final-20261228-2.md").write_text("Looks good\nVERDICT: PASS\n", encoding="utf-8")
        self.assertEqual(sorted(watch.startlist.ready_to_land(r)), ["T-404", "T-405", "T-407", "T-408"])

    def test_held_and_unfinished_tasks_never_drop_target(self):
        # 12-28 case: 9 built tasks (4 held for world data, 1 waiting for its next part, 4 ready), plus
        # one whose newest report says Fate: left and one Code written (not yet reviewed) -> target stays normal.
        rows = [
            "- T-301 [P2] {L:x} {waits:world data's night run} World held 1. Open.\n",
            "- T-302 [P2] {L:x} {waits:world data's night run} World held 2. Open.\n",
            "- T-303 [P2] {L:x} {waits:world data's night run} World held 3. Open.\n",
            "- T-304 [P2] {L:x} {waits:world data's night run} World held 4. Open.\n",
            "- T-305 [P2] {L:x} {after:T-306} Waiting for its next part. Open.\n",
            "- T-306 [P2] {L:x} Ready 1. Open.\n",
            "- T-307 [P2] {L:x} Ready 2. Open.\n",
            "- T-308 [P2] {L:x} Ready 3. Open.\n",
            "- T-309 [P2] {L:x} Ready 4. Open.\n",
            "- T-310 [P2] {L:x} Work left after done. Open.\n",
            "- T-311 [P2] {L:x} Awaiting review. Open.\n",
        ]
        (self.root / "TASKS.md").write_text(
            (self.root / "TASKS.md").read_text(encoding="utf-8") + "".join(rows), encoding="utf-8")
        for i in range(301, 310):
            self._finish_task(f"T-{i}")
        # T-310: earlier Fate: done followed by newer Fate: left -> does not count.
        self._finish_task("T-310", text="Done.\nFate: done", offset_s=-500)
        box = watch.reports.Box(str(self.root))
        rec = box.add("t310", "More work.\nFate: left: next part", task="T-310", kind="gemini")
        p = Path(box.dir) / f"{rec['id']}.json"
        rec["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 200))
        p.write_text(json.dumps(rec), encoding="utf-8")
        # T-311: Code written only (not yet reviewed / Fate: done) -> does not count.
        self._finish_task("T-311", text="Code written\ncompiles", offset_s=-400)

        r = watch.tasks.Root(str(self.root))
        self.assertEqual(sorted(watch.startlist.ready_to_land(r)), ["T-306", "T-307", "T-308", "T-309"])
        self.assertEqual(watch.startlist.agent_target(r), (watch.tasks.TARGET_AGENTS, 4))
        self.board([{"name": "a", "task": ""}, {"name": "b", "task": ""}])
        self.assertEqual(self.line(), "idle: 2 of 7 working. Start: brief.py T-1 | brief.py T-2 | brief.py T-3 | brief.py T-4")

    @mock.patch.object(watch.tasks, "MAX_AGENTS", 9)
    def test_finished_rows_still_count_against_the_launch_limit(self):
        rows = [{"name": f"a{i}", "task": ""} for i in range(watch.tasks.MAX_AGENTS)]
        self.board(rows)
        with mock.patch.object(watch.startlist, "working_agents", return_value=rows[:3]):
            self.assertEqual(self.line(), "idle: 3 of 7 working. 9 on the board (max 9): release finished agents")

    def test_built_tree_is_not_offered(self):
        (self.root.parent / ".tw-trees" / "t1").mkdir(parents=True)
        (self.root.parent / ".tw-trees" / "t2").mkdir(parents=True)
        for tid in ("T-1", "T-2"):
            watch.run_history.record_launch(str(self.root), tid.lower().replace("-", ""), [tid], tid.lower().replace("-", ""))
        watch.reports.Box(str(self.root)).add("t1", "Done.\nFate: done", task="T-1", kind="claude")
        watch.reports.Box(str(self.root)).add("t2", "Timed out", task="T-2", kind="claude")
        watch.reports.Box(str(self.root)).add("t2", "Half done.\nFate: left: the rest", task="T-2", kind="claude")
        line = self.line()
        self.assertNotIn("brief.py T-1", line)
        self.assertIn("brief.py T-2", line)
        shutil.rmtree(self.root.parent / ".tw-trees" / "t1")
        self.assertIn("brief.py T-1", self.line())


class StandingTest(unittest.TestCase):
    def test_standing_look_skips_while_app_busy(self):
        testroot.make(self)
        with mock.patch.object(watch.shared_lock, "app_busy", side_effect=["landing", None]), \
                mock.patch.object(watch.subprocess, "run") as run:
            watch.standing_check()
            run.assert_not_called()
            watch.standing_check()
            self.assertEqual(run.call_args.args[0][-1], "due")


class TreesTest(unittest.TestCase):
    def _due_only_trees(self, now):
        keys = ("quiet", "shared", "busy", "disk", "park", "prune", "standing", "idle", "floor", "upnext", "upnext_poll")
        due = dict.fromkeys(keys, now + 1e9)
        due["trees"] = now
        watch._save_state(watch.state_path(), {"due": due})

    def test_names_13h_unowned_skips_11h_owned_kept_and_repeats_after_12h(self):
        root = testroot.make(self)
        now = 1_800_000_000.0
        trees_dir = root.parent / ".tw-trees"
        for name, age_h in (("old-13h", 13), ("fresh-11h", 11), ("owned-13h", 13), ("kept-13h", 13)):
            d = trees_dir / name
            d.mkdir(parents=True)
            ts = now - age_h * 3600
            os.utime(d, (ts, ts))
        (root / "notes" / "board-live.json").write_text(
            json.dumps({"agents": [{"name": "w1", "tree": "owned-13h"}]}), encoding="utf-8")
        (root / "notes" / "handoff.md").write_text(
            "Keep trees: kept-13h (hotfix), other-tree (only 0.4.7.4 build)\n", encoding="utf-8")

        expected = ("[watch, automatic] trees: 1 old work trees nobody works in: old-13h; "
                    "start an agent to sweep them (docs/orchestrator/handover.md, Worker trees are cleaned up)")
        self._due_only_trees(now)
        sent = []

        def fake_send(text, tw=None, roles=(), backlog=True):
            sent.append((text, roles, backlog))
            return roles[0]

        with mock.patch.object(watch.inbox, "send", side_effect=fake_send):
            watch.tick(now=now)
            self.assertEqual(sent, [(expected, ("main",), False)])
            self.assertTrue((trees_dir / "old-13h").is_dir())

            # Second hourly look sends nothing even when the stale set changes.
            new_stale = trees_dir / "new-13h"
            new_stale.mkdir()
            os.utime(new_stale, (now - 12 * 3600, now - 12 * 3600))
            sent.clear()
            watch.tick(now=now + watch.TREES_EVERY)
            self.assertEqual(sent, [])

            # After 12 hours, the next alert names every currently stale tree.
            os.utime(trees_dir / "fresh-11h", (now + watch.TREES_REPEAT, now + watch.TREES_REPEAT))
            expected_both = ("[watch, automatic] trees: 2 old work trees nobody works in: new-13h, old-13h; "
                             "start an agent to sweep them (docs/orchestrator/handover.md, Worker trees are cleaned up)")
            watch.tick(now=now + watch.TREES_REPEAT)
            self.assertEqual(sent, [(expected_both, ("main",), False)])

            # Clearing stale trees sends nothing and does not advance told.
            for name in ("old-13h", "new-13h"):
                os.utime(trees_dir / name, (now + 2 * watch.TREES_REPEAT, now + 2 * watch.TREES_REPEAT))
            sent.clear()
            watch.tick(now=now + 2 * watch.TREES_REPEAT)
            self.assertEqual(sent, [])
            saved = json.loads(watch.state_path().read_text(encoding="utf-8"))
            self.assertEqual(saved["trees"], {"told": now + watch.TREES_REPEAT})

    def test_dropped_trees_send_retries_next_hour(self):
        root = testroot.make(self)
        now = 1_800_000_000.0
        d = root.parent / ".tw-trees" / "old-13h"
        d.mkdir(parents=True)
        os.utime(d, (now - 13 * 3600, now - 13 * 3600))
        self._due_only_trees(now)
        with mock.patch.object(watch.inbox, "send", return_value=None) as send:
            watch.tick(now=now)
            self.assertEqual(send.call_count, 1)
            self.assertEqual(json.loads(watch.state_path().read_text(encoding="utf-8"))["trees"], {})
            send.return_value = "main"
            watch.tick(now=now + watch.TREES_EVERY)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(json.loads(watch.state_path().read_text(encoding="utf-8"))["trees"],
                             {"told": now + watch.TREES_EVERY})


class ClashAndTickTest(unittest.TestCase):
    def setUp(self):
        for name in ("park_check", "prune_check", "standing_check", "trees_check"):
            patch = mock.patch.object(watch, name, return_value=None)
            patch.start()
            self.addCleanup(patch.stop)

    def test_hourly_standing(self):
        testroot.make(self)
        keys = ("quiet", "shared", "busy", "disk", "idle", "floor", "upnext", "upnext_poll")
        watch._save_state(watch.state_path(), {"due": dict.fromkeys(keys, 1e9)})
        self.assertEqual(watch.tick(now=100)["due"]["standing"], 3700)
        watch.tick(now=3699)
        watch.standing_check.assert_not_called()
        watch.tick(now=3700)
        watch.standing_check.assert_called_once_with()

    def test_daily_prune_only_tells_main_without_backlog(self):
        testroot.make(self)
        keys = ("quiet", "shared", "busy", "disk", "idle", "floor", "upnext", "upnext_poll")
        watch._save_state(watch.state_path(), {"due": dict.fromkeys(keys, 1e9)})
        watch.prune_check.return_value = "prune: removed"
        with mock.patch.object(watch.inbox, "send") as send:
            due = watch.tick(now=100)["due"]["prune"]
            self.assertEqual(due, 100 + watch.PRUNE_EVERY)
            watch.tick(now=due - 1)
            watch.prune_check.assert_not_called()
            watch.tick(now=due)
            watch.prune_check.assert_called_once_with()
            send.assert_called_once_with("[watch, automatic] prune: removed", tw=watch.tw(), roles=("main",), backlog=False)
            saved = json.loads(watch.state_path().read_text(encoding="utf-8"))
            self.assertEqual(saved["due"]["prune"], due + watch.PRUNE_EVERY)

    def test_clash_lines_carry_task_ids_from_board_agents(self):
        root = testroot.make(self)
        (root / "notes" / "board-live.json").write_text(json.dumps({
            "agents": [{"name": "a1", "tree": "t1", "task": "T-1"}, {"name": "a2", "tree": "t2", "task": "T-2,T-3"}],
        }), encoding="utf-8")
        found = [
            {"file": "trainworld/tools/x.py", "owners": ["t1", "t2"]},
            {"file": "trainworld/tools/y.py", "owners": ["unknown", "main"]},
            {"file": "trainworld/sim/src/track/wasm/lines.rs", "owners": ["t1", "t2"], "fns": ["order_gap", "order_fault"]},
        ]
        told = set()
        with mock.patch.object(watch, "overlap", return_value=found):
            got = watch.clash_lines(told)
        self.assertEqual(len(got), 3)
        self.assertTrue(any("clash: tools/x.py changed by t1 and t2" in t and tids == ["T-1", "T-2", "T-3"] for t, tids in got))
        self.assertTrue(any("clash: tools/y.py changed by unknown and main" in t and tids == [] for t, tids in got))
        self.assertTrue(any("clash: sim/src/track/wasm/lines.rs (order_gap, order_fault) changed by t1 and t2" in t
                            and tids == ["T-1", "T-2", "T-3"] for t, tids in got))
        with mock.patch.object(watch, "overlap", return_value=found):
            self.assertEqual(watch.clash_lines(told), [])

    def test_tick_routes_by_owner_skips_undue_looks_and_writes_state(self):
        root = testroot.make(self)
        (root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-10 [P2] {L:world-rebuild} World task.\n"
            "- T-20 [P2] {L:checks} Main task.\n",
            encoding="utf-8",
        )
        sent = []

        def fake_send(text, tw=None, roles=(), backlog=True):
            sent.append((text, roles, backlog))
            return roles[0]

        with mock.patch.object(watch.inbox, "send", side_effect=fake_send), \
                mock.patch.object(watch, "quiet_lines", side_effect=lambda t: [
                    ("quiet: w1 (T-10) ...", ["T-10"]),
                    ("quiet: m1 (T-20) ...", ["T-20"]),
                ] if not t and not t.update({"w1", "m1"}) else []) as q_mock, \
                mock.patch.object(watch, "clash_lines", return_value=[]), \
                mock.patch.object(watch, "land_lines", return_value=[]), \
                mock.patch.object(watch, "shared_check", return_value=[]) as sh_mock, \
                mock.patch.object(watch, "disk_check", return_value=None) as dk_mock, \
                mock.patch.object(watch, "busy_line", return_value=None), \
                mock.patch.object(watch, "idle_line", return_value="idle: running 1 agents"), \
                mock.patch.object(watch, "upnext_line", return_value=None):
            watch.tick(now=1000.0)

        self.assertEqual(sent, [
            ("[watch, automatic] quiet: w1 (T-10) ...", ("world", "main"), True),
            ("[watch, automatic] quiet: m1 (T-20) ...", ("main", "world"), True),
            ("[watch, automatic] idle: running 1 agents", ("main",), False),
        ])
        saved = json.loads((root / "notes" / "watch-state.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["at"], 1000.0)
        self.assertEqual(saved["last_idle"], [])

        # Second tick 60 s later: 5-min and 15-min looks are not due and must not be called; nothing new sent.
        sent.clear()
        with mock.patch.object(watch.inbox, "send", side_effect=fake_send), \
                mock.patch.object(watch, "quiet_lines", side_effect=AssertionError("quiet not due")), \
                mock.patch.object(watch, "clash_lines", side_effect=AssertionError("clash not due")), \
                mock.patch.object(watch, "land_lines", side_effect=AssertionError("land not due")), \
                mock.patch.object(watch, "shared_check", side_effect=AssertionError("shared not due")), \
                mock.patch.object(watch, "disk_check", side_effect=AssertionError("disk not due")), \
                mock.patch.object(watch, "busy_line", return_value=None), \
                mock.patch.object(watch, "idle_line", side_effect=AssertionError("idle not due")), \
                mock.patch.object(watch, "upnext_line", side_effect=AssertionError("upnext not due")):
            watch.tick(now=1060.0)
        self.assertEqual(sent, [])
        self.assertEqual(q_mock.call_count, 1)
        self.assertEqual(sh_mock.call_count, 1)
        self.assertEqual(dk_mock.call_count, 1)
        self.assertEqual(json.loads((root / "notes" / "watch-state.json").read_text(encoding="utf-8"))["at"], 1060.0)

    def test_failed_look_preserves_deliveries_and_warns_once_until_recovery(self):
        testroot.make(self)
        watch._save_state(watch.state_path(), {"due": dict.fromkeys(("busy", "disk", "quiet", "shared"), 1e9)})
        error = ValueError("bad task")
        with mock.patch.object(watch.inbox, "send") as send, \
                mock.patch.object(watch, "idle_line", return_value="idle: T-1"), \
                mock.patch.object(watch, "upnext_line", side_effect=[error, error, None, error]), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
            watch.tick(now=100)
            self.assertEqual(watch._load_state(watch.state_path())["last_idle"], ["T-1"])
            watch.tick(now=100 + watch.FLOOR_EVERY)
            failure = "upnext failed: ValueError: bad task"
            self.assertEqual(stderr.getvalue().splitlines(), [failure, failure])
            self.assertEqual([call.args[0] for call in send.call_args_list],
                             ["[watch, automatic] idle: T-1", "[watch, automatic] " + failure])
            watch.tick(now=500)
            watch.tick(now=500 + watch.FLOOR_EVERY)
            self.assertEqual(send.call_count, 3)
            self.assertEqual(send.call_args.args[0], "[watch, automatic] " + failure)

    def test_dropped_idle_send_leaves_last_idle_unset_and_retries_next_tick(self):
        root = testroot.make(self)
        with mock.patch.object(watch.inbox, "send", return_value=None) as send_mock, \
                mock.patch.object(watch, "quiet_lines", return_value=[]), \
                mock.patch.object(watch, "clash_lines", return_value=[]), \
                mock.patch.object(watch, "land_lines", return_value=[]), \
                mock.patch.object(watch, "shared_check", return_value=[]), \
                mock.patch.object(watch, "disk_check", return_value=None), \
                mock.patch.object(watch, "busy_line", return_value=None), \
                mock.patch.object(watch, "idle_line", return_value="idle: need agents"), \
                mock.patch.object(watch, "upnext_line", return_value=None):
            watch.tick(now=2000.0)
            self.assertEqual(send_mock.call_count, 1)
            saved = json.loads((root / "notes" / "watch-state.json").read_text(encoding="utf-8"))
            self.assertIsNone(saved.get("last_idle"))

            # Next tick 60 s later, orchestrator is live: idle line is sent and stored.
            send_mock.return_value = "main"
            watch.tick(now=2060.0)
            self.assertEqual(send_mock.call_count, 2)
            saved = json.loads((root / "notes" / "watch-state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["last_idle"], [])

    def test_idle_repeats_for_changed_work_or_hour_but_not_free_cores(self):
        testroot.make(self)
        watch._save_state(watch.state_path(), {"due": {k: 10000 for k in ("quiet", "shared", "busy", "disk", "park")}})
        with mock.patch.object(watch.inbox, "send", return_value="main") as send, \
                mock.patch.object(watch, "upnext_line", return_value=None), \
                mock.patch.object(watch, "idle_line", return_value="idle: 2 cores free; start T-1") as idle:
            watch.tick(now=1000)
            idle.return_value = "idle: 4 cores free; start T-1"
            watch.tick(now=1000 + watch.FLOOR_EVERY)
            self.assertEqual(send.call_count, 1)
            idle.return_value = "idle: 4 cores free; start T-2"
            watch.tick(now=1000 + 2 * watch.FLOOR_EVERY)
            self.assertEqual(send.call_count, 2)
            watch.tick(now=1000 + watch.IDLE_EVERY)
            self.assertEqual(send.call_count, 3)

    def test_tick_upnext_alert_repeats_hourly_retries_on_drop_and_resets_when_refilled(self):
        root = testroot.make(self)
        sent = []

        def fake_send(text, tw=None, roles=(), backlog=True):
            sent.append((text, roles, backlog))
            return roles[0]

        with mock.patch.object(watch, "quiet_lines", return_value=[]), \
                mock.patch.object(watch, "clash_lines", return_value=[]), \
                mock.patch.object(watch, "land_lines", return_value=[]), \
                mock.patch.object(watch, "shared_check", return_value=[]), \
                mock.patch.object(watch, "disk_check", return_value=None), \
                mock.patch.object(watch, "busy_line", return_value=None), \
                mock.patch.object(watch, "idle_line", return_value=None), \
                mock.patch.object(watch, "upnext_line", return_value="Up next has 1 startable (keep 2)") as up_mock:
            # Dropped send (no live session): retries on next tick.
            with mock.patch.object(watch.inbox, "send", return_value=None):
                watch.tick(now=1000.0)
            self.assertIsNone(json.loads((root / "notes" / "watch-state.json").read_text(encoding="utf-8")).get("last_upnext"))

            # Delivered on next tick.
            with mock.patch.object(watch.inbox, "send", side_effect=fake_send):
                watch.tick(now=1060.0)
                self.assertEqual(sent, [("[watch, automatic] Up next has 1 startable (keep 2)", ("main",), False)])

                # 5 min later, same line: suppressed.
                sent.clear()
                watch.tick(now=1060.0 + watch.FLOOR_EVERY)
                self.assertEqual(sent, [])

                # 1 hour after initial tick: repeats hourly.
                watch.tick(now=1000.0 + watch.UPNEXT_EVERY)
                self.assertEqual(sent, [("[watch, automatic] Up next has 1 startable (keep 2)", ("main",), False)])

                # Recovers to >= UPNEXT_MIN, then drops again 5 min later: alerts immediately.
                sent.clear()
                up_mock.return_value = None
                watch.tick(now=1000.0 + watch.UPNEXT_EVERY + watch.FLOOR_EVERY)
                self.assertEqual(sent, [])
                up_mock.return_value = "Up next has 1 startable (keep 2)"
                watch.tick(now=1000.0 + watch.UPNEXT_EVERY + 2 * watch.FLOOR_EVERY)
                self.assertEqual(sent, [("[watch, automatic] Up next has 1 startable (keep 2)", ("main",), False)])


if __name__ == "__main__":
    unittest.main()
