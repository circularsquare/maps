"""A joint solve in its stage (T-5933): the live tree changes only by the swap after a passed re-gate, a swap cut short is
finished, a live file changed by another writer stops the swap whole, and a solve a fault left is re-gated, not solved
again.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_solve_stage.py
"""
import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import built_dirs  # noqa: E402
import solve_stage  # noqa: E402
import testroot  # noqa: E402
import world_run  # noqa: E402
from gate_record import pack_sha  # noqa: E402

U = {"name": "u1", "members": ["b", "a"], "fixed": ["c"]}


def replace(p, text):
    """As every pipeline writer: a new file renamed over the old one."""
    part = Path(str(p) + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, p)


class Tree:
    def setUp(self):
        self.root = testroot.make(self)
        for d in ("pipeline", "app/src/game", "data/packs", built_dirs.RES9, built_dirs.PAIRS):
            (self.root / d).mkdir(parents=True)
        for i in "abc":
            self.put(i, "live")
        (self.root / "pipeline/borders.json").write_text("{}", encoding="utf-8")
        (self.root / "app/src/game/registry.json").write_text(json.dumps({"cities": [{"id": i} for i in "abc"]}), encoding="utf-8")
        (self.root / built_dirs.PAIRS / "old.joint_commutes.json").write_text("old", encoding="utf-8")
        (self.root / built_dirs.RES9 / "a.merged.json").write_text("stamp", encoding="utf-8")

    def put(self, i, text, top=None):
        packs = Path(top or self.root) / "data/packs"
        replace(packs / f"{i}.json", "{}")
        replace(packs / f"{i}.bin", text)

    def solve_in(self, t):
        """What a solve writes: members' packs, a merge stamp, a new joint file, an old one gone."""
        self.put("a", "solved", t)
        self.put("b", "solved", t)
        replace(t / built_dirs.RES9 / "a.merged.json", "new stamp")
        (t / built_dirs.PAIRS / "u1.joint_commutes.json").write_text("new", encoding="utf-8")
        (t / built_dirs.PAIRS / "old.joint_commutes.json").unlink()

    def live(self, rel):
        p = self.root / rel
        return p.read_text(encoding="utf-8") if p.exists() else None


class Stage(Tree, unittest.TestCase):
    def test_live_changes_only_at_the_swap(self):
        t = solve_stage.make(self.root, U)
        self.solve_in(t)
        self.assertEqual((self.live("data/packs/a.bin"), self.live(f"{built_dirs.RES9}/a.merged.json"),
                          self.live(f"{built_dirs.PAIRS}/old.joint_commutes.json"), self.live(f"{built_dirs.PAIRS}/u1.joint_commutes.json")),
                         ("live", "stamp", "old", None))
        c_id = os.stat(self.root / "data/packs/c.bin").st_ino
        self.assertEqual(solve_stage.swap(self.root, U), 7)  # a and b's .json and .bin, the stamp, the new joint file and the old one
        self.assertEqual((self.live("data/packs/a.bin"), self.live("data/packs/b.bin"), self.live(f"{built_dirs.RES9}/a.merged.json"),
                          self.live(f"{built_dirs.PAIRS}/old.joint_commutes.json"), self.live(f"{built_dirs.PAIRS}/u1.joint_commutes.json")),
                         ("solved", "solved", "new stamp", None, "new"))
        self.assertEqual(os.stat(self.root / "data/packs/c.bin").st_ino, c_id)  # a file the solve left is not touched
        self.assertFalse(t.exists())
        self.assertTrue(solve_stage.done(self.root, U))
        self.put("c", "moved")  # a fixed pack the solve read
        self.assertFalse(solve_stage.done(self.root, U))

    def test_conflict_changes_nothing(self):
        t = solve_stage.make(self.root, U)
        self.solve_in(t)
        self.put("b", "another writer")
        with self.assertRaises(solve_stage.Conflict):
            solve_stage.swap(self.root, U)
        self.assertEqual((self.live("data/packs/a.bin"), self.live(f"{built_dirs.PAIRS}/u1.joint_commutes.json")), ("live", None))

    def test_a_swap_cut_short_is_finished(self):
        t = solve_stage.make(self.root, U)
        self.solve_in(t)
        todo = solve_stage.changes(self.root, "u1")
        rel = next(r for r, b in todo if b is not None and (self.root / r).exists())
        os.replace(self.root / rel, self.root / (rel + ".x"))
        os.link(t / rel, self.root / rel)  # the first file swapped, then the kill
        solve_stage.mark(self.root, "u1", "passed")
        self.assertEqual(solve_stage.kept(self.root, U), "passed")
        self.assertEqual(solve_stage.swap(self.root, U), len(todo) - 1)
        self.assertEqual(self.live("data/packs/b.bin"), "solved")

    def test_a_solved_stage_is_kept_while_its_inputs_hold(self):
        t = solve_stage.make(self.root, U)
        self.solve_in(t)
        self.assertIsNone(solve_stage.kept(self.root, U))  # staged, not solved
        solve_stage.mark(self.root, "u1", "solved")
        solve_stage.snapshot(self.root, "u1").write_text("{}", encoding="utf-8")
        self.assertEqual(solve_stage.kept(self.root, U), "solved")
        self.assertIsNone(solve_stage.kept(self.root, {**U, "fixed": []}))
        self.put("c", "moved")
        self.assertIsNone(solve_stage.kept(self.root, U))

    def test_changed_net_commuting_invalidates_a_solved_stage(self):
        net = self.root / "pipeline/net_commuting.json"
        net.write_text('{"rows":[]}', encoding="utf-8")
        self.solve_in(solve_stage.make(self.root, U))
        solve_stage.mark(self.root, "u1", "solved")
        solve_stage.snapshot(self.root, "u1").write_text("{}", encoding="utf-8")
        self.assertEqual(solve_stage.kept(self.root, U), "solved")
        net.write_text('{"rows":[{"workers":120000}]}', encoding="utf-8")
        self.assertIsNone(solve_stage.kept(self.root, U))

    def test_swapped_stage_requires_the_same_borders(self):
        self.solve_in(solve_stage.make(self.root, U))
        solve_stage.swap(self.root, U)
        borders = self.root / "pipeline/borders.json"
        borders.write_text('{"commute_reach_default_km":12}', encoding="utf-8")
        self.assertFalse(solve_stage.done(self.root, U))
        borders.write_text("{}", encoding="utf-8")
        self.assertTrue(solve_stage.done(self.root, U))

    def test_a_passed_stage_is_kept_while_its_fixed_packs_hold(self):
        t = solve_stage.make(self.root, U)
        self.solve_in(t)
        solve_stage.snapshot(self.root, "u1").write_text("{}", encoding="utf-8")
        solve_stage.mark(self.root, "u1", "passed")
        self.put("a", "half swapped")  # a member may have gone live already
        self.assertEqual(solve_stage.kept(self.root, U), "passed")
        self.put("c", "a neighbour solved since")
        self.assertIsNone(solve_stage.kept(self.root, U))

    def test_drop_by_member(self):
        solve_stage.make(self.root, U)
        u2 = {"name": "u2", "members": ["c"], "fixed": ["a"]}
        solve_stage.make(self.root, u2)
        solve_stage.drop(self.root, ["a"])  # a fixed pack of u2 only: u2 stays
        self.assertFalse(solve_stage.path(self.root, "u1").exists())
        self.assertTrue(solve_stage.path(self.root, "u2").exists())


class StagedSolve(Tree, unittest.TestCase):
    """world_run's solve over the stage: a re-gate crash keeps the solve, and the rerun only re-gates."""

    def setUp(self):
        super().setUp()
        (self.root / built_dirs.RES9 / "a.json").write_text("{}", encoding="utf-8")
        plan = [{"id": i, "status": "gated", "units": {"u": [1]}, "run": {"gate_sha": pack_sha(self.root / "data/packs", i)}} for i in "ab"]
        (self.root / "pipeline/world_plan.json").write_text(json.dumps({"metros": plan}), encoding="utf-8")
        self.r = world_run.Run(dict(kind="solve", task="T-5933", names="a", jobs=1, root=self.root))
        self.r.places = {"a": plan[0]}
        self.r.job = "test-solve"
        self.ran = []
        self.off = []  # members the share check finds off their country's work-from-home share

    def step(self, crash):
        def fake(name, args, log, env=None, **kw):
            if args[:1] == ["--differs"]:  # the share check: no step of its own, the answer is self.off
                return True, 0, [i for i in args[1:] if i in self.off]
            self.ran.append("--joint" if "--joint" in args else args[0] if name == "pack_gate" else name)
            t = Path(env["TW_RUN_ROOT"])
            if name == "pack_gate" and args[0] == "snapshot":
                Path(args[1]).write_text("{}", encoding="utf-8")
            if name == "intercity":
                self.assertEqual(args[args.index("--solve") + 1].split(","), U["members"])
                self.solve_in(t)
            if name == "pack_gate" and "--joint" in args and not crash:
                gd = Path(args[args.index("--out") + 1])
                gd.mkdir(parents=True, exist_ok=True)
                for i in U["members"]:
                    (gd / f"{i}.json").write_text(json.dumps({"verdict": "ship", "checks": []}), encoding="utf-8")
            return True, 0, "ok"
        return fake

    def test_regate_crash_keeps_the_solve(self):
        with mock.patch.object(self.r, "step", side_effect=self.step(crash=True)), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault):
                self.r.solve(U, ["a"], self.root / "L")
        self.assertEqual(self.live("data/packs/a.bin"), "live")
        self.assertEqual(self.ran, ["snapshot", "merge_cells", "intercity", "merge_cells", "--joint"])
        self.ran.clear()
        with mock.patch.object(self.r, "step", side_effect=self.step(crash=False)), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.r.solve(U, ["a"], self.root / "L"))
        self.assertEqual(self.ran, ["--joint"])  # the re-gate only
        self.assertEqual(self.live("data/packs/a.bin"), "solved")
        row = next(r for r in json.loads(self.live("pipeline/world_plan.json"))["metros"] if r["id"] == "a")
        self.assertEqual(row["run"]["gate_sha"], pack_sha(self.root / "data/packs", "a"))
        self.assertTrue(solve_stage.done(self.root, dict(U, job=self.r.job)))
        self.assertFalse(solve_stage.done(self.root, dict(U, job="other-solve")))

    def test_a_kept_stage_meeting_a_live_change_is_solved_again(self):
        with mock.patch.object(self.r, "step", side_effect=self.step(crash=True)), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(world_run.RunFault):
                self.r.solve(U, ["a"], self.root / "L")
        # the stage's inputs hold, but a file the solve changed is replaced live (a res-9 stamp rewritten)
        replace(self.root / built_dirs.RES9 / "a.merged.json", "another writer")
        self.ran.clear()
        with mock.patch.object(self.r, "step", side_effect=self.step(crash=False)), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.r.solve(U, ["a"], self.root / "L"))
        self.assertEqual(self.ran, ["--joint", "snapshot", "merge_cells", "intercity", "merge_cells", "--joint"])
        self.assertEqual(self.live("data/packs/a.bin"), "solved")

    def test_only_members_with_a_res9_copy_are_undone_and_merged_again(self):
        merges = []
        fake = self.step(crash=False)
        with mock.patch.object(self.r, "step", side_effect=lambda n, a, *x, **k: (merges.append(a) if n == "merge_cells" else None) or fake(n, a, *x, **k)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.r.solve_staged(U, ["a"], self.root / "L", {"TW_RUN_ROOT": str(solve_stage.tree(self.root, "u1"))})
            self.assertEqual(merges, [["a", "--undo"], ["a"]])
            (self.root / built_dirs.RES9 / "a.json").unlink()
            merges.clear()
            self.ran.clear()
            self.r.solve_staged(U, ["a"], self.root / "L", {"TW_RUN_ROOT": str(solve_stage.tree(self.root, "u1"))})
        self.assertEqual(merges, [])
        self.assertEqual(self.ran, ["snapshot", "intercity"])

    def test_density_follows_rates_and_precedes_snapshot(self):
        for i in "ac":
            replace(self.root / f"data/packs/{i}.json", json.dumps({"sources": [{"what": "jobs", "name": "tier 0 proxy"}]}))
        self.r.everyday = "rates"
        env = {"TW_RUN_ROOT": str(solve_stage.tree(self.root, "u1"))}
        with mock.patch.object(self.r, "step", side_effect=self.step(crash=False)) as step:
            self.r.solve_staged(U, ["a"], self.root / "L", env)
        self.assertEqual(self.ran, ["rates", "merge_cells", "tier0", "merge_cells", "snapshot",
                                    "merge_cells", "intercity", "merge_cells"])
        self.assertEqual([c.args[1] for c in step.call_args_list[2:5]],
                         [["a", "--undo"], ["a", "--jobs"], ["a", "--unsolved"]])

    def test_members_off_their_share_are_put_there_first(self):
        """T-6307: a res-9 member goes through merge_cells, one with no res-9 copy is scaled where it is, both before the
        snapshot; a member at its share has no step."""
        self.off = ["a", "b"]
        env = {"TW_RUN_ROOT": str(solve_stage.tree(self.root, "u1"))}
        with mock.patch.object(self.r, "step", side_effect=self.step(crash=False)) as step:
            self.r.solve_staged(U, ["a"], self.root / "L", env)
            self.assertEqual([(c.args[0], c.args[1], c.kwargs["share_packs"]) for c in step.call_args_list[:4]], [
                ("work_from_home", ["--differs", "b", "a"], 2),
                ("merge_cells", ["a", "--undo"], 1),
                ("work_from_home", ["b", "a"], 2),
                ("merge_cells", ["a"], 1),
            ])
            self.assertEqual(self.ran[3], "snapshot")
            self.ran.clear()
            self.off = []
            self.r.solve_staged(U, ["a"], self.root / "L", env)
            self.assertEqual(self.ran[0], "snapshot")

    def test_share_step_adds_thirty_seconds_per_pack_to_thirty_minutes(self):
        child = mock.Mock()
        with mock.patch.object(world_run.subprocess, "Popen", return_value=child), \
                mock.patch.object(world_run, "time") as clock, mock.patch.object(self.r, "kill") as kill:
            clock.time.return_value = 0
            elapsed = iter([1859, 1860])

            def wait(timeout):
                clock.time.return_value = next(elapsed)
                raise world_run.subprocess.TimeoutExpired("work_from_home", timeout)

            child.wait.side_effect = wait
            ok, seconds, tail = self.r.step("work_from_home", ["a", "b"], self.root / "L.log", share_packs=2, quiet=True)
        self.assertFalse(ok)
        self.assertEqual(seconds, 1860)
        self.assertIn("stopped after 31 minutes", tail)
        kill.assert_called_once_with(child)

    def test_share_timeout_survives_a_long_log_tail(self):
        timeout = "stopped after 30 minutes (STEP_LIMIT_S); last lines: " + "x" * 400
        with mock.patch.object(self.r, "step", return_value=(False, 1800, timeout)):
            with self.assertRaisesRegex(world_run.RunFault, "work_from_home stopped after 30 minutes"):
                self.r.solve_staged(U, ["a"], self.root / "L", {"TW_RUN_ROOT": str(solve_stage.tree(self.root, "u1"))})


if __name__ == "__main__":
    unittest.main()
