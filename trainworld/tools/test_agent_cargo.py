"""Unit tests for agent_cargo.py changed-file detection and demand/WASM build trimming (T-5180).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_agent_cargo.py
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agent_cargo  # noqa: E402


class DemandTouchedTests(unittest.TestCase):
    def test_fail_safe_on_none(self):
        self.assertTrue(agent_cargo.demand_files_touched(None))

    def test_empty_and_track_only(self):
        self.assertFalse(agent_cargo.demand_files_touched([]))
        self.assertFalse(
            agent_cargo.demand_files_touched([
                "trainworld/sim/src/track/net/conns.rs",
                "trainworld/sim/src/diagram.rs",
                "trainworld/sim/src/demand_helper.rs",
            ])
        )

    def test_demand_dir_and_cargo_toml(self):
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/src/demand/api.rs"]))
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/src/demand/sub/new.rs"]))
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/Cargo.toml"]))
        self.assertTrue(agent_cargo.demand_files_touched([r"trainworld\sim\src\demand\api.rs"]))


class TestPlanTests(unittest.TestCase):
    def test_parse_test_args(self):
        self.assertFalse(agent_cargo.parse_test_args([]))
        self.assertTrue(agent_cargo.parse_test_args(["--demand"]))
        self.assertTrue(agent_cargo.parse_test_args(["--all-features"]))
        self.assertEqual(agent_cargo.parse_test_opts([]), (False, False))
        self.assertEqual(agent_cargo.parse_test_opts(["-q"]), (False, False))
        self.assertEqual(agent_cargo.parse_test_opts(["--quiet"]), (False, False))
        self.assertEqual(agent_cargo.parse_test_opts(["--verbose"]), (False, True))
        self.assertEqual(agent_cargo.parse_test_opts(["-v", "--demand"]), (True, True))
        with self.assertRaises(ValueError):
            agent_cargo.parse_test_args(["--lib"])

    def test_summarize_test_output_pass(self):
        raw = "\n".join([
            "   Compiling sim v0.1.0",
            "warning: unused variable: `x`",
            "  --> src/lib.rs:10:9",
            "warning: `sim` (lib) generated 1 warning",
            "test a::one ... ok",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s",
        ])
        got = agent_cargo.summarize_test_output(raw, 0)
        self.assertEqual(
            got,
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s\n"
            "compiler warnings: 1",
        )

    def test_summarize_test_output_fail_and_compile_err(self):
        fail_raw = "\n".join([
            "test a::ok ... ok",
            "test a::bad ... FAILED",
            "",
            "failures:",
            "",
            "---- a::bad stdout ----",
            "thread 'a::bad' panicked at src/lib.rs:5:9:",
            "assertion failed: false",
            "",
            "failures:",
            "    a::bad",
            "",
            "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
        ])
        got_fail = agent_cargo.summarize_test_output(fail_raw, 101)
        self.assertIn("---- a::bad stdout ----", got_fail)
        self.assertIn("assertion failed: false", got_fail)
        self.assertIn("    a::bad", got_fail)
        self.assertIn("test result: FAILED.", got_fail)
        self.assertNotIn("test a::ok ... ok", got_fail)

        compile_raw = "error[E0425]: cannot find value `nope` in this scope\n"
        self.assertEqual(agent_cargo.summarize_test_output(compile_raw, 101), compile_raw.rstrip())

    def test_test_suites_skips_demand_for_track_only(self):
        suites, note = agent_cargo.test_suites(False, ["trainworld/sim/src/track/edit.rs"])
        self.assertEqual(suites, ([],))
        self.assertIsNotNone(note)
        self.assertIn("use --demand to run demand tests", note)

    def test_test_suites_runs_both_when_needed_or_forced(self):
        both = ([], ["--features", "demand", "--lib"])
        self.assertEqual(agent_cargo.test_suites(True, ["trainworld/sim/src/track/edit.rs"]), (both, None))
        self.assertEqual(agent_cargo.test_suites(False, ["trainworld/sim/src/demand/api.rs"]), (both, None))
        self.assertEqual(agent_cargo.test_suites(False, ["trainworld/sim/Cargo.toml"]), (both, None))
        self.assertEqual(agent_cargo.test_suites(False, None), (both, None))


class WasmPlanTests(unittest.TestCase):
    def test_parse_wasm_args(self):
        self.assertFalse(agent_cargo.parse_wasm_args([]))
        self.assertTrue(agent_cargo.parse_wasm_args(["--demand"]))
        self.assertTrue(agent_cargo.parse_wasm_args(["--all"]))
        self.assertTrue(agent_cargo.parse_wasm_args(["--all-features"]))
        with self.assertRaises(ValueError):
            agent_cargo.parse_wasm_args(["--bogus"])

    def test_wasm_script_selection(self):
        script, note = agent_cargo.wasm_script(False, ["trainworld/sim/src/track/edit.rs"], True)
        self.assertEqual(script, "wasm:agent:track")
        self.assertIsNotNone(note)
        self.assertIn("use --demand to build both", note)

        self.assertEqual(agent_cargo.wasm_script(False, ["trainworld/sim/src/track/edit.rs"], False), ("wasm:agent", None))
        self.assertEqual(agent_cargo.wasm_script(False, ["trainworld/sim/src/demand/api.rs"], True), ("wasm:agent", None))
        self.assertEqual(agent_cargo.wasm_script(True, ["trainworld/sim/src/track/edit.rs"], True), ("wasm:agent", None))
        self.assertEqual(agent_cargo.wasm_script(False, None, True), ("wasm:agent", None))


class GitHelperTests(unittest.TestCase):
    def test_sim_changed_files_combines_diff_and_untracked(self):
        outputs = [
            mock.Mock(stdout="abc123\n"),
            mock.Mock(stdout="trainworld/sim/src/track/a.rs\n"),
            mock.Mock(stdout="trainworld/sim/src/demand/new.rs\ntrainworld/sim/src/track/a.rs\n"),
        ]
        with mock.patch.object(agent_cargo.subprocess, "run", side_effect=outputs):
            got = agent_cargo.sim_changed_files(tree="C:/fake")
        self.assertEqual(got, ["trainworld/sim/src/demand/new.rs", "trainworld/sim/src/track/a.rs"])

    def test_sim_changed_files_returns_none_on_git_error(self):
        err = subprocess.CalledProcessError(128, ["git"])
        with mock.patch.object(agent_cargo.subprocess, "run", side_effect=err):
            self.assertIsNone(agent_cargo.sim_changed_files(tree="C:/fake"))

    def test_demand_wasm_fresh_checks_files_and_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "app"
            demand_dir = app_dir / "src" / "wasm" / "demand"
            demand_dir.mkdir(parents=True)
            self.assertFalse(agent_cargo.demand_wasm_fresh(tree=tmp, app_dir=str(app_dir)))

            wasm_bin = demand_dir / "sim_bg.wasm"
            wasm_dts = demand_dir / "sim.d.ts"
            wasm_bin.write_bytes(b"\0asm")
            wasm_dts.write_text("export {};\n", encoding="utf-8")
            os.utime(wasm_bin, (1000, 1000))

            with mock.patch.object(
                agent_cargo.subprocess,
                "run",
                side_effect=[mock.Mock(stdout="abc123\n"), mock.Mock(stdout="900\n")],
            ):
                self.assertTrue(agent_cargo.demand_wasm_fresh(tree=tmp, app_dir=str(app_dir)))

            with mock.patch.object(
                agent_cargo.subprocess,
                "run",
                side_effect=[mock.Mock(stdout="abc123\n"), mock.Mock(stdout="1200\n")],
            ):
                self.assertFalse(agent_cargo.demand_wasm_fresh(tree=tmp, app_dir=str(app_dir)))


class TreeFlagTests(unittest.TestCase):
    def test_parse_global_args(self):
        self.assertEqual(agent_cargo.parse_global_args(["test"]), (None, ["test"]))
        self.assertEqual(agent_cargo.parse_global_args(["--tree", "my-tree", "test", "--demand"]), ("my-tree", ["test", "--demand"]))
        self.assertEqual(agent_cargo.parse_global_args(["--tree=my-tree", "check"]), ("my-tree", ["check"]))
        for bad in (["--tree"], ["--tree", "--demand"], ["--tree="], ["--tree=-x"]):
            with self.assertRaises(ValueError):
                agent_cargo.parse_global_args(bad)

    def test_resolve_tree_dir_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / ".tw-trees" / "demo-1"
            tree.mkdir(parents=True)
            (tree / ".git").write_text("gitdir: ../../.git/worktrees/demo-1\n", encoding="utf-8")
            self.assertEqual(agent_cargo.resolve_tree_dir("demo-1", maps=tmp), str(tree))

            # Missing .git or missing folder
            no_git = Path(tmp) / ".tw-trees" / "no-git"
            no_git.mkdir(parents=True)
            with self.assertRaises(ValueError):
                agent_cargo.resolve_tree_dir("no-git", maps=tmp)
            with self.assertRaises(ValueError):
                agent_cargo.resolve_tree_dir("missing", maps=tmp)

            # Invalid names / traversal / _seed
            for bad in ("", ".", "..", "_seed", "../x", "a/b", "a\\b", "bad name"):
                with self.assertRaises(ValueError):
                    agent_cargo.resolve_tree_dir(bad, maps=tmp)

    def test_set_tree_updates_module_paths_and_main_uses_it(self):
        orig = (agent_cargo.TREE, agent_cargo.MAPS_CORES, agent_cargo.SIM, agent_cargo.APP)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                main_cores = Path(tmp) / "cores.py"
                main_cores.write_text("# cores\n", encoding="utf-8")
                tree = Path(tmp) / ".tw-trees" / "demo-2"
                tree.mkdir(parents=True)
                (tree / ".git").write_text("gitdir: ../../.git/worktrees/demo-2\n", encoding="utf-8")

                with mock.patch.object(agent_cargo, "maps_root", return_value=tmp), \
                     mock.patch.object(agent_cargo.win_pin, "pin_self"), \
                     mock.patch.object(agent_cargo, "tested", return_value=0) as m_tested:
                    with self.assertRaises(SystemExit) as cm:
                        agent_cargo.main(["--tree", "demo-2", "tested"])
                    self.assertEqual(cm.exception.code, 0)
                    m_tested.assert_called_once()
                    self.assertEqual(agent_cargo.TREE, os.path.abspath(str(tree)))
                    self.assertEqual(agent_cargo.SIM, os.path.join(os.path.abspath(str(tree)), "trainworld", "sim"))
                    self.assertEqual(agent_cargo.APP, os.path.join(os.path.abspath(str(tree)), "trainworld", "app"))
                    self.assertEqual(agent_cargo.MAPS_CORES, str(main_cores))
        finally:
            agent_cargo.TREE, agent_cargo.MAPS_CORES, agent_cargo.SIM, agent_cargo.APP = orig


if __name__ == "__main__":
    unittest.main()
