"""watch.py's inbox reporting and the unhandled list handoff.py status prints from the same rule.

    python trainworld/board/test_watch.py
"""
import io
import json
import shutil
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import testroot  # noqa: E402
import agent_cargo  # noqa: E402
import handoff  # noqa: E402
import watch  # noqa: E402


class Done(Exception):
    pass


class Clock:
    """time for watch(): each sleep moves it on; `at` runs a step when it reaches that second."""

    def __init__(self, end, at=None):
        self.start = self.now = time.time()
        self.end, self.at = end, dict(at or {})

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s
        for t in [t for t in self.at if self.now - self.start >= t]:
            self.at.pop(t)()
        if self.now - self.start > self.end:
            raise Done


class Box:
    def current(self):
        return None

    def unread(self):
        return []


def stamp(ago):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - ago))


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        self.inbox = self.root / "notes" / "board-inbox.jsonl"

    def add(self, **row):
        with open(self.inbox, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def run_watch(self, clock):
        """The watch's lines as (seconds since start, line), with a box, so the agent checks run as in a session."""
        out = []

        def spins(told):
            told.add("x")        # makes the watch write its told file
            return []

        with mock.patch.multiple(watch, time=clock, quiet_lines=lambda told: [], spinning_lines=spins,
                                 idle_line=lambda: None, busy_line=lambda *a: None, park_check=lambda: None, clash_lines=lambda told: [],
                                 land_lines=lambda told: [],
                                 shared_check=lambda: []), \
                mock.patch("builtins.print", lambda s, **k: out.append((round(clock.now - clock.start), s))):
            with self.assertRaises(Done):
                watch.watch(self.inbox, 180, 2.0, Box(), "s1")
        return out

    def test_start_prints_all_then_repeats_while_unhandled(self):
        self.add(type="ask-answer", id="a1", at=stamp(3600))
        self.add(type="comment", id="a2", at=stamp(10))        # not idle yet: start reports it anyway
        out = self.run_watch(Clock(1900))
        self.assertEqual([t for t, _ in out], [0, 900, 1800])
        self.assertEqual(out[0][1], "batch ready (watch start): 2 pending: a1, a2")
        self.assertEqual(out[1][1], "batch ready (still unhandled after 15 min): 2 pending: a1, a2")

    def test_handled_actions_are_not_repeated(self):
        self.add(type="comment", id="a1", at=stamp(3600))
        self.add(type="comment", id="a2", at=stamp(3600))
        out = self.run_watch(Clock(2000, {100: lambda: self.add(handled="a1", by="o"),
                                          1000: lambda: self.add(handled="a2", by="o")}))
        self.assertEqual([line.split(": ", 1)[1] for _, line in out], ["2 pending: a1, a2", "1 pending: a2"])

    def test_later_actions_keep_the_batch_rules(self):
        out = self.run_watch(Clock(300, {20: lambda: self.add(type="comment", id="a1", at=stamp(0)),
                                         240: lambda: self.add(type="pad-send", id="a2", at=stamp(0))}))
        self.assertEqual([line for _, line in out], ["batch ready (idle 3 min): 1 pending: a1",
                                                     "batch ready (scratch pad): 2 pending: a1, a2"])

    def test_handoff_lists_unhandled_with_age(self):
        out = []
        handoff.section_actions(str(self.root), out)
        self.assertEqual(out, ["unhandled board actions: none"])
        self.add(type="ask-answer", ask="q-1", text="any\nshore", id="a1", at=stamp(7200))
        self.add(type="send-now", id="a2", at=stamp(7200))
        self.add(type="comment", id="a3", at=stamp(7200))
        self.add(handled="a3", by="o")
        out = []
        with redirect_stdout(io.StringIO()):
            handoff.section_actions(str(self.root), out)
        self.assertEqual(out[1:], ["  a1 ask-answer, 2.0 h old: q-1 any shore"])


class SharedTest(unittest.TestCase):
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


class LandTest(unittest.TestCase):
    def test_finished_unread_trees_are_offered_once_per_set_sim_free_first(self):
        root = testroot.make(self)
        box = watch.reports.Box(str(root))

        def run(tree, text, status="done", changed=(), hour=10):
            (root.parent / ".tw-trees" / tree).mkdir(parents=True, exist_ok=True)
            d = root.parent / "artifacts" / "trainworld" / "claude" / "agents" / f"{tree}-{hour}"
            d.mkdir(parents=True)
            state = {"tree": tree, "task": f"T-{tree}", "status": status, "report": box.add(tree, text, kind="claude")["id"],
                     "changed": list(changed), "started": f"2026-01-01 {hour}:00:00"}
            (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

        told = set()
        run("a", "done a", changed=["trainworld/sim/src/x.rs"])
        run("b", "**Code written**: b")
        run("c", "Timed out", status="timeout")
        self.assertEqual(watch.land_lines(told), [])
        run("d", "done d")
        lock = root / "data" / "work" / "landing.lock"
        lock.parent.mkdir(parents=True)
        lock.write_text("{}", encoding="utf-8")
        self.assertEqual(watch.land_lines(told), [])
        lock.unlink()
        run("e", "done e")                                    # only copies of the main tree's game json: nothing to land
        with mock.patch.object(watch, "with_work", lambda trees: set(trees) - {"e"}):
            (line,) = watch.land_lines(told)
            self.assertRegex(line, r'finish d "<sentence>" --task T-d .* --and a "<sentence>" --task T-a ')
            self.assertNotIn(" e ", line)
            self.assertEqual(watch.land_lines(told), [])          # the same set again
            run("d", "working", status="running", hour=11)
            self.assertEqual((watch.land_lines(told), told), ([], set()))
        with mock.patch.object(watch, "overlap", lambda args, root=None: None):   # the check could not run: keep them all
            self.assertEqual(watch.with_work(["a", "e"]), {"a", "e"})


class SpinningTest(unittest.TestCase):
    def test_only_the_current_run_counts_and_a_pass_resets(self):
        root = testroot.make(self)
        d = root.parent
        row = {"name": "a1", "task": "T-1", "tree": "t1", "started": stamp(60)}
        (root / "notes" / "board-live.json").write_text(json.dumps({"agents": [row]}), encoding="utf-8")
        log = agent_cargo.runs_log(str(Path(d, ".tw-trees", "t1", "trainworld", "sim")))

        def runner(folder, ago, status):
            run = Path(d, "artifacts", "trainworld", "claude", "agents", folder)
            run.mkdir(parents=True)
            started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - ago))
            (run / "state.json").write_text(json.dumps({"name": "a1", "status": status, "started": started}),
                                            encoding="utf-8")

        def tests(folder, times, rc=101):
            with mock.patch.dict("os.environ", {"TW_WORKER_RUN": folder}):
                for _ in range(times):
                    agent_cargo.log_run(log, "foo", rc, 1.0)

        runner("a1-old", 3600, "done")
        tests("a1-old", agent_cargo.RERUN_SOFT)
        runner("a1-new", 30, "running")
        told = set()
        self.assertEqual(watch.spinning_lines(told), [])      # the new run has tested nothing yet
        tests("a1-new", agent_cargo.RERUN_SOFT - 1)
        self.assertEqual(watch.spinning_lines(told), [])
        tests("a1-new", 1)
        (line,) = watch.spinning_lines(told)
        self.assertIn(f"`agent_cargo.py test foo` {agent_cargo.RERUN_SOFT} times", line)
        tests("a1-new", 1, rc=0)
        tests("a1-new", agent_cargo.RERUN_SOFT - 1)
        self.assertEqual(watch.spinning_lines(told), [])


class IdleTest(unittest.TestCase):
    def test_start_ranks_planned_add_suggestions_by_chain_and_skips_overlap(self):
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

        with mock.patch.object(watch.tasks, "free_cores", return_value=(16, 12)), \
                mock.patch.object(watch.tasks, "overlap_refusal", return_value="") as overlap:
            line = watch.idle_line()
            self.assertIn(
                "start T-5875 (3 wait on it; not in Up next: tasks.py upnext add T-5875 first): "
                "tasks.py launch t5875 --task T-5875 --tree t5875 --files trainworld/board/watch.py",
                line,
            )
            self.assertTrue(line.endswith("; add T-5900 (tasks.py upnext add)"), line)

            # When T-5875's planned file is held by another owner, start falls back to Up next's T-5486 and keeps T-5875 in add.
            overlap.side_effect = lambda r, tree, files: "clash" if tree == "t5875" else ""
            line = watch.idle_line()
            self.assertIn(
                "start T-5486 (1 wait on it): tasks.py launch t5486 --task T-5486 --tree t5486 "
                "--files trainworld/tools/tasks.py",
                line,
            )
            self.assertNotIn("not in Up next", line)
            self.assertIn("; add T-5875, T-5900 (tasks.py upnext add)", line)

            # When Up next is already at UPNEXT_MIN and the only add suggestion is picked for start, no bare refill tail shows.
            overlap.side_effect = None
            overlap.return_value = ""
            with mock.patch.object(watch.tasks, "UPNEXT_MIN", 1):
                line = watch.idle_line()
                self.assertIn("start T-5875 (3 wait on it; not in Up next: tasks.py upnext add T-5875 first):", line)
                self.assertNotIn("Up next has", line)


if __name__ == "__main__":
    unittest.main()
