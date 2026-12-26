"""watch.py's shared-folder, landing and idle checks.

    python trainworld/board/test_watch.py
"""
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

        def run(tree, text, status="done", changed=(), hour=10):
            (root.parent / ".tw-trees" / tree).mkdir(parents=True, exist_ok=True)
            d = root.parent / "artifacts" / "trainworld" / "claude" / "agents" / f"{tree}-{hour}"
            d.mkdir(parents=True)
            report = box.add(tree, text, task=f"T-{tree}", kind="claude")
            state = {"tree": tree, "task": f"T-{tree}", "status": status, "report": report["id"],
                     "changed": list(changed), "started": f"2026-01-01 {hour}:00:00"}
            (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

        told = set()
        run("1", "done a", changed=["trainworld/sim/src/x.rs"])
        run("2", "**Code written**: b")
        run("3", "Timed out", status="timeout")
        self.assertEqual(watch.land_lines(told), [])
        run("4", "done d")
        lock = root / "data" / "work" / "landing.lock"
        lock.parent.mkdir(parents=True)
        lock.write_text("{}", encoding="utf-8")
        self.assertEqual(watch.land_lines(told), [])
        lock.unlink()
        run("5", "done e")
        run("6", "Fate: left: x")
        run("7", "done but waiting for her answer")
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
            run("4", "revised report", hour=12)
            ((_, tids),) = watch.land_lines(told)
            self.assertEqual(tids, ["T-4", "T-1"])
            self.assertEqual(watch.land_lines(told), [])


class IdleTest(unittest.TestCase):
    def setUp(self):
        overlap = mock.patch.object(watch.tasks, "overlap_refusal", return_value="")
        files = mock.patch.object(watch.brief, "production_files", return_value={"files": []})
        self.overlap = overlap.start()
        self.addCleanup(overlap.stop)
        self.files = files.start()
        self.addCleanup(files.stop)

    def test_start_ranks_planned_add_suggestions_by_chain(self):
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
            (root / "notes" / f"{tid}-plan.md").write_text(f"Change {path}.\nVERDICT: simplest\n", encoding="utf-8")
        (root / "notes" / "board-live.json").write_text(
            json.dumps({"agents": [{"name": "a", "task": ""}], "upnext": ["T-5486"]}), encoding="utf-8")

        with mock.patch.object(watch.tasks, "free_cores", return_value=(16, 12)):
            with mock.patch.object(watch.tasks, "UPNEXT_MIN", 3):
                line = watch.idle_line()
                self.assertIn(
                    "start T-5875 (3 wait on it; not in Up next: tasks.py upnext add T-5875 first): "
                    "brief.py T-5875",
                    line,
                )
                self.assertNotIn("--files trainworld/", line)
                self.assertTrue(line.endswith("; add T-5900 (tasks.py upnext add)"), line)
                self.overlap.side_effect = lambda r, tree, files: "busy" if tree == "t5875" else ""
                self.assertIn("start T-5486", watch.idle_line())
                self.overlap.side_effect = None

            # When Up next is already at UPNEXT_MIN and the only add suggestion is picked for start, no bare refill tail shows.
            with mock.patch.object(watch.tasks, "UPNEXT_MIN", 1):
                line = watch.idle_line()
                self.assertIn("start T-5875 (3 wait on it; not in Up next: tasks.py upnext add T-5875 first):", line)
                self.assertNotIn("Up next has", line)

    def test_reported_or_landing_task_stays_out_of_start_candidates_and_idle_line(self):
        root = testroot.make(self)
        (root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-5861 [P1] {L:x} Mid-landing task (taking, 2026-12-10, agent t5861)\n"
            "- T-5877 [P1] {L:x} Reported waiting for review (taking, 2026-12-10, agent t5877)\n"
            "- T-6101 [P2] {L:x} Ready task. Open.\n",
            encoding="utf-8",
        )
        (root / "notes" / "T-6101-plan.md").write_text("Change trainworld/board/watch.py.\nVERDICT: simplest\n", encoding="utf-8")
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
        with mock.patch.object(watch.tasks, "free_cores", return_value=(16, 12)):
            line = watch.idle_line()
            self.assertIn("start T-6101", line)
            self.files.side_effect = watch.tasks.PlanError("cannot resolve path")
            self.assertIsNone(watch.idle_line())
            self.files.side_effect = None
            self.assertNotIn("T-5861", line)
            self.assertNotIn("T-5877", line)
            self.assertIsNone(watch.upnext_line())
            dirty = "plan is not committed at HEAD: commit trainworld/notes/T-6101-plan.md first"
            with mock.patch.object(watch.tasks, "uncommitted_plan_error", return_value=dirty):
                self.assertIn("commit trainworld/notes/T-6101-plan.md, then: brief.py T-6101", watch.idle_line())
                self.overlap.return_value = "busy"
                self.assertIsNone(watch.idle_line())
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
        (root / "notes" / "T-1-plan.md").write_text("Change trainworld/board/watch.py.\nVERDICT: simplest\n", encoding="utf-8")
        (root / "notes" / "T-2-plan.md").write_text("Change trainworld/tools/tasks.py.\nVERDICT: simplest\n", encoding="utf-8")
        busy_agents = [{"name": f"a{i}", "task": ""} for i in range(watch.tasks.TARGET_AGENTS)]
        (root / "notes" / "board-live.json").write_text(json.dumps({"agents": busy_agents, "upnext": ["T-1"]}), encoding="utf-8")

        self.assertEqual(watch.tasks.UPNEXT_MIN, 2)
        self.assertIsNone(watch.idle_line())
        line = watch.upnext_line()
        self.assertEqual(line, "Up next has 1 startable (keep 2); add T-2 (tasks.py upnext add); plan needed: T-3")

        (root / "notes" / "board-live.json").write_text(json.dumps({"agents": busy_agents, "upnext": ["T-1", "T-2"]}), encoding="utf-8")
        self.assertIsNone(watch.upnext_line())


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
