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
        self.assertEqual(agent_cargo.parse_test_opts([]), (False, False, [], []))
        self.assertEqual(agent_cargo.parse_test_opts(["-q"]), (False, False, [], []))
        self.assertEqual(agent_cargo.parse_test_opts(["--quiet"]), (False, False, [], []))
        self.assertEqual(agent_cargo.parse_test_opts(["--verbose"]), (False, True, [], []))
        self.assertEqual(agent_cargo.parse_test_opts(["-v", "--demand"]), (True, True, [], []))

    def test_parse_test_filters(self):
        p = agent_cargo.parse_test_opts
        self.assertEqual(p(["t5418_"]), (False, False, [], ["t5418_"]))
        self.assertEqual(p(["--lib", "stubturn"]), (False, False, ["--lib"], ["stubturn"]))
        self.assertEqual(p(["cycle", "--", "--nocapture"]), (False, False, [], ["cycle", "--nocapture"]))
        self.assertEqual(p(["--filter", "track::edit"]), (False, False, [], ["track::edit"]))
        self.assertEqual(p(["--filter=a", "--skip", "slow", "--", "--exact", "b"]),
                         (False, False, [], ["a", "--skip", "slow", "--exact", "b"]))
        self.assertEqual(p(["--demand", "-v", "x"]), (True, True, [], ["x"]))

    def test_parse_test_rejects_unsafe(self):
        for bad in (
            ["x&calc"], ["x|y"], ["x;y"], ["a b"], ["%PATH%"], ['"x"'], ["x>out"], ["^x"],
            ["--manifest-path", "C:/evil/Cargo.toml"], ["--manifest-path=C:/evil/Cargo.toml"],
            ["--target-dir", "C:/x"], ["--config", "build.rustc='evil'"], ["-Zunstable-options"],
            ["--features", "demand"], ["--release"], ["--bin", "x"], ["--test", "x"], ["--profile", "dev"],
            ["--", "--logfile", "out.txt"], ["--", "--test-threads=64"], ["--", "x&calc"], ["--", "--", "x"],
            ["--filter"], ["--filter", "--nocapture"], ["--skip=a&b"], ["--filter="],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                agent_cargo.parse_test_opts(bad)

    def test_test_cmd_appends_filters(self):
        self.assertEqual(agent_cargo._test_cmd([], 3), ["cargo", "test", "--profile", "agent", "--lib", "--", "--test-threads=3"])
        self.assertEqual(
            agent_cargo._test_cmd(["--features", "demand", "--lib"], 2, ["--lib"], ["cyc", "--nocapture"]),
            ["cargo", "test", "--profile", "agent", "--features", "demand", "--lib", "--", "--test-threads=2", "cyc", "--nocapture"],
        )
        self.assertEqual(agent_cargo._test_cmd([], 2, ["--lib"]), ["cargo", "test", "--profile", "agent", "--lib", "--", "--test-threads=2"])

    def test_test_cmd_always_lib_once(self):
        for extra, cargo_args in (([], []), ([], ["--lib"]), (["--features", "demand", "--lib"], []),
                                  (["--features", "demand", "--lib"], ["--lib"])):
            with self.subTest(extra=extra, cargo_args=cargo_args):
                self.assertEqual(agent_cargo._test_cmd(extra, 1, cargo_args).count("--lib"), 1)

    def test_check_still_compiles_all_targets(self):
        self.assertIn(["--all-targets"], agent_cargo.CHECKS)
        self.assertIn(["--all-targets", "--features", "demand"], agent_cargo.CHECKS)

    def _run_main(self, argv):
        orig_sim = agent_cargo.SIM
        with tempfile.TemporaryDirectory() as tmp:
            agent_cargo.SIM = tmp
            done = subprocess.CompletedProcess([], 0, stdout="test result: ok. 1 passed\n")
            try:
                with mock.patch.object(agent_cargo, "claim", return_value=2), \
                     mock.patch.object(agent_cargo, "seed_target"), \
                     mock.patch.object(agent_cargo.win_pin, "pin_self"), \
                     mock.patch.object(agent_cargo.win_pin, "pin_claimed"), \
                     mock.patch.object(agent_cargo.win_pin, "release_claimed"), \
                     mock.patch.object(agent_cargo, "sim_tree", return_value="abc123"), \
                     mock.patch.object(agent_cargo, "sim_changed_files", return_value=[]), \
                     mock.patch.object(agent_cargo, "write_tested") as m_write, \
                     mock.patch.object(agent_cargo.subprocess, "run", return_value=done) as m_run, \
                     mock.patch("builtins.print"), \
                     self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(argv)
            finally:
                agent_cargo.SIM = orig_sim
        self.assertEqual(ex.exception.code, 0)
        return m_write, [c.args[0] for c in m_run.call_args_list if c.args and c.args[0][:2] == ["cargo", "test"]]

    def test_main_full_run_stamps_tested(self):
        m_write, cmds = self._run_main(["test"])
        m_write.assert_called_once_with("abc123")
        self.assertEqual(cmds, [["cargo", "test", "--profile", "agent", "--lib", "--", "--test-threads=2"]])

    def test_main_filtered_run_never_stamps_tested(self):
        base = ["cargo", "test", "--profile", "agent", "--lib"]
        for argv, want in (
            (["test", "t5418_"], base + ["--", "--test-threads=2", "t5418_"]),
            (["test", "--lib"], base + ["--", "--test-threads=2"]),
            (["test", "--", "--nocapture"], base + ["--", "--test-threads=2", "--nocapture"]),
        ):
            with self.subTest(argv=argv):
                m_write, cmds = self._run_main(argv)
                m_write.assert_not_called()
                self.assertEqual(cmds, [want])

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


class Lnk1120RetryTests(unittest.TestCase):
    def _run(self, outputs, make_incremental=True):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            rc, out = outputs[min(len(calls), len(outputs)) - 1]
            return subprocess.CompletedProcess(cmd, rc, stdout=out)

        with tempfile.TemporaryDirectory() as d:
            inc = Path(d, "target", "agent", "incremental")
            if make_incremental:
                inc.mkdir(parents=True)
            with mock.patch.object(agent_cargo, "SIM", d), mock.patch.object(agent_cargo.subprocess, "run", fake_run):
                proc = agent_cargo.run_cargo_captured(["cargo", "test"], {}, False)
            return proc, calls, inc.exists()

    def test_retries_once_and_clears_incremental(self):
        proc, calls, inc_exists = self._run([(1, "fatal error LNK1120: 3 unresolved externals"), (0, "ok")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(proc.returncode, 0)
        self.assertFalse(inc_exists)

    def test_never_retries_twice(self):
        proc, calls, _ = self._run([(1, "LNK1120"), (1, "LNK1120")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(proc.returncode, 1)

    def test_no_retry_without_incremental_dir_or_other_failure(self):
        self.assertEqual(len(self._run([(1, "LNK1120")], make_incremental=False)[1]), 1)
        self.assertEqual(len(self._run([(101, "test failed")])[1]), 1)

    def test_lld_undefined_symbol_retries_once(self):
        for msg in ("lld-link: error: undefined symbol: foo", "rust-lld: error: undefined symbol: foo"):
            proc, calls, inc_exists = self._run([(1, msg), (1, msg)])
            self.assertEqual(len(calls), 2)
            self.assertEqual(proc.returncode, 1)
            self.assertFalse(inc_exists)


LINKER_VAR = "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"


class LldLinkTests(unittest.TestCase):
    def test_finds_rustup_lld_preferring_stable(self):
        with tempfile.TemporaryDirectory() as d:
            tail = Path("lib", "rustlib", "x86_64-pc-windows-msvc", "bin", "rust-lld.exe")
            for tc in ("nightly-x86_64-pc-windows-msvc", "stable-x86_64-pc-windows-msvc"):
                p = Path(d, "toolchains", tc, tail)
                p.parent.mkdir(parents=True)
                p.write_bytes(b"")
            with mock.patch.object(agent_cargo.os, "name", "nt"), mock.patch.dict(os.environ, {"RUSTUP_HOME": d}):
                found = agent_cargo._find_lld_link()
            self.assertEqual(Path(found), Path(d, "toolchains", "stable-x86_64-pc-windows-msvc", tail))

    def test_none_without_toolchains(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(agent_cargo.os, "name", "nt"), \
                mock.patch.dict(os.environ, {"RUSTUP_HOME": d}):
            self.assertIsNone(agent_cargo._find_lld_link())

    def _env(self, environ):
        with mock.patch.object(agent_cargo, "_find_lld_link", return_value="C:/lld-link.exe"), \
                mock.patch.dict(os.environ, environ):
            for k in ("TW_NO_LLD", LINKER_VAR):
                if k not in environ:
                    os.environ.pop(k, None)
            return agent_cargo._cargo_env(2)

    def test_cargo_env_sets_linker(self):
        env = self._env({})
        self.assertEqual(env[LINKER_VAR], "C:/lld-link.exe")

    def test_cargo_env_respects_opt_out_and_preset(self):
        self.assertNotIn(LINKER_VAR, self._env({"TW_NO_LLD": "1"}))
        self.assertEqual(self._env({LINKER_VAR: "link.exe"})[LINKER_VAR], "link.exe")


if __name__ == "__main__":
    unittest.main()
