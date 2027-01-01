"""Unit tests for agent_cargo.py changed-file detection and demand/WASM build trimming (T-5180).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_agent_cargo.py
"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agent_cargo  # noqa: E402
import testroot  # noqa: E402


def own_target():
    """build_folder in the tree's own sim/target, whatever tree these tests run in."""
    real = agent_cargo.build_folder
    return mock.patch.object(agent_cargo, "build_folder", lambda shared=True, **kwargs: real(shared=False, **kwargs))


class FigureClaimTests(unittest.TestCase):
    def run_fake(self, args=("--rounds", "3"), *, build_error=False, expected_json="master-json", expect_master=True):
        events = []
        out = io.StringIO()
        name = "rust-" + os.path.basename(agent_cargo.TREE)

        def fake_run(cmd, **kwargs):
            if cmd[0] == "cargo":
                events.append("build")
                self.assertEqual(cmd[1:8], ["build", "--profile", "agent", "--features", "demand", "--bin", "demand_mem"])
                self.assertEqual(kwargs["env"]["CARGO_BUILD_JOBS"], "3")
                self.assertEqual(out.getvalue(), f"game rows: {expected_json}\n")
                if build_error:
                    raise subprocess.CalledProcessError(101, cmd)
                return subprocess.CompletedProcess(cmd, 0, b'{"executable":"built.exe"}')
            self.assertEqual(cmd[1], agent_cargo.MAPS_CORES)
            if cmd[2] == "release":
                self.assertEqual(cmd[3], name)
                events.append("release")
                return
            self.assertEqual(cmd[4:7], [name, "--pid", str(os.getpid())])
            events.append(cmd[2:4])
            return subprocess.CompletedProcess(cmd, 0, cmd[3])

        def fake_call(cmd, **kwargs):
            events.append(cmd)
            self.assertEqual(kwargs["env"]["RAYON_NUM_THREADS"], "1")
            self.assertEqual(kwargs["env"]["TW_GAME_JSON"], expected_json)
            self.assertEqual(out.getvalue(), f"game rows: {expected_json}\n")
            return 7

        with own_target(), \
                mock.patch.object(agent_cargo, "master_game_json", return_value="master-json") as master_json, \
                mock.patch.object(agent_cargo, "cargo_exe", return_value="cargo"), \
                mock.patch.object(agent_cargo, "_find_lld_link", return_value=None), \
                mock.patch.object(agent_cargo.win_pin, "tie", lambda: events.append("tie")), \
                mock.patch.object(agent_cargo.win_pin, "untie", lambda: events.append("untie")), \
                mock.patch.object(subprocess, "run", fake_run), mock.patch.object(subprocess, "call", fake_call), \
                mock.patch("sys.stdout", out), \
                self.assertRaises(SystemExit) as exit_code:
            agent_cargo._run("figures", list(args))
        self.assertEqual(exit_code.exception.code, 101 if build_error else 7)
        self.assertEqual(master_json.call_count, 1 if expect_master else 0)
        return events

    def test_the_builds_claim_covers_the_run(self):
        self.assertEqual(self.run_fake(), ["tie", ["claim", "3"], "build", ["built.exe", "--rounds", "3"], "release", "untie"])

    def test_build_failure_releases_without_running(self):
        self.assertEqual(self.run_fake(build_error=True), ["tie", ["claim", "3"], "build", "release", "untie"])

    def test_own_rows_uses_tree_game_json_and_strips_flag(self):
        own_json = os.path.abspath(os.path.join(agent_cargo.APP, "src", "game"))
        events = self.run_fake(
            ["--own-rows", "--rounds", "3", "--own-rows"],
            expected_json=own_json,
            expect_master=False,
        )
        self.assertEqual(events, ["tie", ["claim", "3"], "build", ["built.exe", "--rounds", "3"], "release", "untie"])
        with mock.patch.object(agent_cargo.twpaths, "worker_tree", return_value=agent_cargo.FILE_TREE), \
                mock.patch.object(agent_cargo.twpaths, "worker_diagnosis", return_value=False):
            self.assertIsNone(agent_cargo.worker_main_refusal("figures", ["--own-rows"], agent_cargo.FILE_TREE))
            self.assertIn("own tree", agent_cargo.worker_main_refusal("figures", ["--own-rows"], os.path.dirname(agent_cargo.FILE_TREE)))
        with mock.patch.object(agent_cargo.twpaths, "worker_diagnosis", return_value=True):
            self.assertIn("diagnosis", agent_cargo.worker_main_refusal("figures", ["--own-rows"], agent_cargo.FILE_TREE))
        with mock.patch.object(agent_cargo, "master_game_json") as master_json, \
                mock.patch.object(agent_cargo, "_build_binary") as build, \
                self.assertRaises(SystemExit):
            agent_cargo.run_figures({}, agent_cargo.SIM, ["--own-rows", "--lines", "C:/tw-not-temp/x.tsv"])
        master_json.assert_not_called()
        build.assert_not_called()

    def test_player_packs_the_save_with_the_trees_own_script(self):
        testroot.make(self)
        script = os.path.join(agent_cargo.TREE, "trainworld", "checks", "figure-net.mjs")
        for save, name, given in (("typical", "typical", "typical"), ("a/mine.save", "mine", os.path.abspath("a/mine.save"))):
            net = os.path.join(agent_cargo.SIM, "target", f"figures-{name}.json")
            with mock.patch.object(agent_cargo, "wasm_current", return_value=True), \
                    mock.patch.object(os, "makedirs"), mock.patch.object(subprocess, "run") as run:
                self.assertEqual(agent_cargo.figure_args(["--player", save, "--rounds", "3"]), ["--network", net, "--rounds", "3"])
            self.assertEqual(run.call_args.args[0], ["node", script, given, net])
        with mock.patch.object(agent_cargo, "wasm_current", return_value=True), \
                mock.patch.object(os, "makedirs"), mock.patch.object(subprocess, "run") as run:
            agent_cargo.figure_args(["--zones", "tyo,nyc", "--player", "typical"])
        self.assertEqual(run.call_args.args[0][-1], "tyo,nyc")

    def test_player_stops_on_wasm_of_another_sim(self):
        with mock.patch.object(agent_cargo, "wasm_current", return_value=False), \
                mock.patch.object(subprocess, "run") as run, self.assertRaises(SystemExit) as stop:
            agent_cargo.figure_args(["--player", "typical"])
        self.assertIn("agent_cargo.py wasm", str(stop.exception))
        run.assert_not_called()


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
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/src/shared/mod.rs"]))
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/src/shared/frame.rs"]))
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/fixtures/market/world.json"]))
        self.assertTrue(agent_cargo.demand_files_touched(["trainworld/sim/Cargo.toml"]))
        self.assertTrue(agent_cargo.demand_files_touched([r"trainworld\sim\src\demand\api.rs"]))
        self.assertTrue(agent_cargo.demand_files_touched([r"trainworld\sim\src\shared\mod.rs"]))
        self.assertEqual(agent_cargo.wasm_script(False, ["trainworld/sim/src/shared/mod.rs"], True), ("wasm:agent", None))


class TestPlanTests(unittest.TestCase):
    def test_parse_test_args(self):
        self.assertFalse(agent_cargo.parse_test_args([]))
        self.assertTrue(agent_cargo.parse_test_args(["--demand"]))
        self.assertTrue(agent_cargo.parse_test_args(["--all-features"]))
        self.assertEqual(agent_cargo.parse_test_opts([]), (False, False, [], [], {}))
        self.assertEqual(agent_cargo.parse_test_opts(["-q"]), (False, False, [], [], {}))
        self.assertEqual(agent_cargo.parse_test_opts(["--quiet"]), (False, False, [], [], {}))
        self.assertEqual(agent_cargo.parse_test_opts(["--verbose"]), (False, True, [], [], {}))
        self.assertEqual(agent_cargo.parse_test_opts(["-v", "--demand"]), (True, True, [], [], {}))

    def test_parse_test_filters(self):
        p = agent_cargo.parse_test_opts
        self.assertEqual(p(["t5418_"]), (False, False, [], ["t5418_"], {}))
        self.assertEqual(p(["--lib", "stubturn"]), (False, False, ["--lib"], ["stubturn"], {}))
        self.assertEqual(p(["cycle", "--", "--nocapture"]), (False, False, [], ["cycle", "--nocapture"], {}))
        self.assertEqual(p(["--filter", "track::edit"]), (False, False, [], ["track::edit"], {}))
        self.assertEqual(p(["--filter=a", "--skip", "slow", "--", "--exact", "b"]),
                         (False, False, [], ["a", "--skip", "slow", "--exact", "b"], {}))
        self.assertEqual(p(["--demand", "-v", "x"]), (True, True, [], ["x"], {}))

    def test_load_timeout(self):
        parse = agent_cargo.parse_test_opts
        self.assertEqual(parse(["--secs", "1800"])[-1], {"T6179_SECS": "1800"})
        for args in ([], ["0"], ["x"], ["-1"], [str(2**64)]):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "--secs"):
                parse(["--secs", *args])

    def test_sandbox_refusal_precedes_build_folder_and_compile(self):
        with mock.patch.dict(os.environ, {agent_cargo.twpaths.SANDBOXED_RUN: "1"}), \
             mock.patch.object(agent_cargo._cores(), "Locked", side_effect=SystemExit("ledger denied")), \
             mock.patch.object(agent_cargo, "build_folder") as folder, \
             mock.patch.object(agent_cargo, "compile_check") as compile_check:
            with self.assertRaisesRegex(SystemExit, "ledger denied"):
                agent_cargo.main(["test", "t620", "--", "--ignored"])
            folder.assert_not_called()
            compile_check.assert_not_called()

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
        self.assertIn(["--lib", "--bins", "--no-default-features", "--features", "demand"], agent_cargo.CHECKS)

    def _run_main(self, argv, changed=(), stamped=False, checks=0, worker="", passed=False, check_rc=0, after="abc123", code=None,
                  claim=lambda *_, **__: 2, github=False, entry=None, count=10):
        testroot.make(self)   # the run record goes under the maps root's artifacts/ when git is mocked
        results = {"abc123": [] if passed else entry or {}}

        def fetch(sim):
            if github:
                results[sim]["elsewhere"] = []
            return github

        orig_sim = agent_cargo.SIM
        with tempfile.TemporaryDirectory() as tmp:
            agent_cargo.SIM = tmp
            done = subprocess.CompletedProcess([], 0, stdout=f"test result: ok. {count} passed\n")
            try:
                with mock.patch.object(agent_cargo, "claim", claim), \
                     own_target(), \
                     mock.patch.multiple(agent_cargo.win_pin, pin_self=mock.DEFAULT, tie=mock.DEFAULT, untie=mock.DEFAULT), \
                     mock.patch.object(agent_cargo, "sim_tree", side_effect=lambda: after if m_run.called or m_check.called and check_rc else "abc123"), \
                     mock.patch.object(agent_cargo, "sim_changed_files", return_value=list(changed)), \
                     mock.patch.object(agent_cargo, "stamp_matches", return_value=stamped), \
                     mock.patch.object(agent_cargo.twpaths, "worker_run", return_value=worker), \
                     mock.patch.object(agent_cargo.master_tests, "_results", return_value=results), \
                     mock.patch.object(agent_cargo.master_tests, "from_github", side_effect=fetch) as self.m_github, \
                     mock.patch.object(agent_cargo, "cargo_exe", return_value="cargo"), \
                     mock.patch.object(agent_cargo.subprocess, "call", return_value=check_rc) as m_check, \
                     mock.patch.object(agent_cargo, "write_stamp") as m_write, \
                     mock.patch.object(agent_cargo.master_tests, "record") as self.m_record, \
                     mock.patch.object(agent_cargo.subprocess, "run", return_value=done), \
                     mock.patch.object(agent_cargo.progress, "run_child", return_value=done) as m_run, \
                     mock.patch("builtins.print"), \
                     self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(argv)
            finally:
                agent_cargo.SIM = orig_sim
        self.assertEqual(ex.exception.code, check_rc if code is None else code)
        self.assertEqual([c.args[0][4:] for c in m_check.call_args_list], list(agent_cargo.CHECKS[:checks]))
        self.test_env = m_run.call_args.kwargs.get("env") if m_run.called else None
        return m_write, [c.args[0] for c in m_run.call_args_list if c.args and c.args[0][:2] == ["cargo", "test"]]

    def test_save_only_reaches_cargo_from_tree_own_scratch_or_shared_fetched(self):
        tree = testroot.make(self)
        scratch = agent_cargo.twpaths.scratch(tree)
        other = scratch.parent / "other"
        name = "t6179_day324_loads_in_time"
        with mock.patch.object(agent_cargo, "TREE", str(tree)), \
             mock.patch.object(agent_cargo.twpaths, "scratch", return_value=scratch), \
             mock.patch.dict(os.environ, T6179_SAVE="original"), \
             mock.patch.object(agent_cargo, "run_cargo_captured") as run:
            run.return_value = subprocess.CompletedProcess([], 0, stdout="test result: ok. 1 passed\n")
            for save in (tree / "day.save", scratch / "day.save", other / "fetched" / "day 324.save"):
                self._run_main(["test", name, "--save", str(save), "--ignored", "--nocapture", "--secs", "900"])
                cmd, env, _ = run.call_args.args
                self.assertEqual(cmd[-3:], [name, "--ignored", "--nocapture"])
                self.assertEqual(env["T6179_SECS"], "900")
                self.assertEqual(env["T6179_SAVE"], str(save.resolve()))
                self.assertEqual(os.environ["T6179_SAVE"], "original")
            for folder in (other, other / "fetched" / "..", other / "private" / "fetched", tree.parent / "other" / "fetched"):
                with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "tree.*scratch.*fetched"):
                    agent_cargo.parse_test_opts(["--save", str(folder / "day.save")])
            with self.assertRaisesRegex(ValueError, "--save"):
                agent_cargo.parse_test_opts(["--save"])

    def test_only_explicit_full_suite_with_sim_changes_waits_for_review(self):
        changed = ["trainworld/sim/src/lib.rs"]
        with mock.patch.dict(os.environ, {agent_cargo.twpaths.WORKER_REVIEW: "1"}):
            with mock.patch.object(agent_cargo, "sim_changed_files", return_value=changed), \
                    mock.patch("builtins.print") as printed, self.assertRaises(SystemExit) as stopped:
                agent_cargo._run("test", ["--full"])
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("Code written", str(printed.call_args))
            self._run_main(["test", "my_case"], changed)
            self._run_main(["test", "--full"], (), checks=3)

    def test_failed_local_full_run_retries_here_without_github(self):
        for entry in (["track::a"], {"full": ["track::a"], "elsewhere": []}):
            with self.subTest(entry=entry):
                _, cmds = self._run_main(["test", "--full", "--force"], entry=entry, checks=3)
                self.m_github.assert_not_called()
                self.assertEqual(len(cmds), 1)
                self.assertIn("demand", cmds[0])
                self.assertNotIn("kept_save", cmds[0])
                self.m_record.assert_called_once_with("abc123", [])

    def test_force_completes_a_remote_run_with_only_the_save_tests(self):
        for remote in ({"github": True}, {"entry": {"elsewhere": []}}):
            with self.subTest(remote=remote):
                stamps, cmds = self._run_main(["test", "--full", "--force"], **remote)
                self.assertEqual(self.m_github.called, "github" in remote)
                self.assertEqual(len(cmds), 1)
                self.assertIn("demand", cmds[0])
                self.assertEqual(cmds[0][-1], "kept_save")
                self.assertEqual(self.test_env["TW_NEED_SAVES"], "1")
                stamps.assert_not_called()
                self.m_record.assert_called_once_with("abc123", [], part="saves")

    def test_save_run_requires_enough_tests_and_unchanged_sim(self):
        remote = {"elsewhere": []}
        self._run_main(["test", "--full"], entry=remote, count=9, code=1)
        self.assertIn("at least 10", self.m_record.call_args.args[1][0])
        self.assertEqual(self.m_record.call_args.kwargs["part"], "saves")
        self._run_main(["test", "--full"], entry=remote, after="newer")
        self.m_record.assert_not_called()

    def test_here_requires_a_full_run_even_after_remote_and_saves(self):
        combined = {"elsewhere": [], "saves": []}
        self.assertEqual(self._run_main(["test", "--full", "--force"], entry=combined)[1], [])
        _, cmds = self._run_main(["test", "--full", "--here"], entry=combined, checks=3)
        self.m_github.assert_not_called()
        self.assertEqual(len(cmds), 1)
        self.assertNotIn("kept_save", cmds[0])
        self.assertIn("demand", cmds[0])
        self.assertEqual(self.test_env["TW_NEED_SAVES"], "1")
        self.m_record.assert_called_once_with("abc123", [])
        self.assertEqual(self._run_main(["test", "--full", "--here"], passed=True)[1], [])

    def test_main_full_run_stamps_tested(self):
        full = [["cargo", "test", "--profile", "agent", "--features", "demand", "--lib", "--", "--test-threads=2"]]
        plain = [["cargo", "test", "--profile", "agent", "--lib", "--", "--test-threads=2"]]
        for argv, changed in ((["test", "--full"], ()), (["test"], ["trainworld/sim/src/lib.rs"]),
                              (["test"], ["trainworld/sim/build.rs"])):
            with self.subTest(argv=argv, changed=changed):
                m_write, cmds = self._run_main(argv, changed, checks=3)
                self.assertEqual(m_write.call_args_list, [mock.call(agent_cargo.CHECKED, "abc123"),
                                                          mock.call(agent_cargo.TESTED, "abc123")])
                self.assertEqual(cmds, full)
                self.assertEqual(self.m_record.call_args_list, [mock.call("abc123", [])])
        self._run_main(["test", "--full", "--ignored"], checks=3)[0].assert_called_once_with(agent_cargo.CHECKED, "abc123")
        self.m_record.assert_not_called()
        # A worker's run leaves out the demand build when it changed nothing there, so its stamp doesn't stand in for a recorded run.
        self.assertEqual(self._run_main(["test", "--full"], checks=3, worker="run-a")[1], plain)
        self.assertEqual(self._run_main(["test", "--full"], stamped=True, checks=0)[1], full)
        # T-5781: --full on a sim/ the full suite already passed on runs nothing, the check included
        for done in ({"passed": True}, {"github": True, "entry": {"saves": []}}, {"stamped": True, "worker": "run-a"}):
            m_write, cmds = self._run_main(["test", "--full"], checks=0, **done)
            m_write.assert_not_called()
            self.assertEqual(cmds, [])
            self.assertEqual(self.m_github.called, "github" in done)
        self._run_main(["test", "--full"], checks=1, check_rc=101)
        self.m_record.assert_called_once_with("abc123", ["it does not compile"])

    def test_a_run_during_which_sim_changed_counts_for_neither_version(self):
        self._run_main(["test", "--full"], checks=3, after="newer")[0].assert_called_once_with(agent_cargo.CHECKED, "abc123")
        self.m_record.assert_not_called()
        self._run_main(["test", "--full"], checks=1, check_rc=101, after="newer")
        self.m_record.assert_not_called()

    def test_main_runs_the_changed_modules_tests(self):
        """T-5781: no test names -> the changed modules' tests, never stamped; no sim/src change -> nothing runs."""
        base = ["cargo", "test", "--profile", "agent", "--lib", "--", "--test-threads=2"]
        mods = {"track/wasm/across.rs": "track::wasm::across", "track/wasm/across_tests.rs": "track::wasm::tests::across_tests"}
        with mock.patch.object(agent_cargo, "sim_modules", return_value=(mods, set(mods.values()))):
            m_write, cmds = self._run_main(["test", "--", "--nocapture"], ["trainworld/sim/src/track/wasm/across.rs"])
        m_write.assert_not_called()
        self.assertEqual(cmds, [base + ["--nocapture", "track::wasm::across::", "track::wasm::tests::across_tests::"]])
        m_write, cmds = self._run_main(["test"], ["trainworld/sim/src/bin/demand_mem.rs"])
        self.assertEqual(cmds, [])

    def test_changed_test_filters(self):
        """T-5781: files map to the modules rustc gives them (#[path] from the declaring file's folder), plus the
        module of each <name>_tests.rs wherever it is declared."""
        files = {
            "lib.rs": "pub mod shared;\npub mod track;\n",
            "shared/mod.rs": "pub mod frame;\n",
            "shared/frame.rs": "",
            "track/mod.rs": "#[cfg(test)]\nmod frame_tests;\npub mod wasm;\n#[path = \"derived_tests.rs\"] mod tests;\n",
            "track/frame_tests.rs": "",
            "track/derived_tests.rs": "#[path = \"derived_route_tests.rs\"]\nmod route;\n",
            "track/derived_route_tests.rs": "#[test] fn route() {}",
            "track/wasm.rs": "pub(crate) mod across;\n#[cfg(test)]\nmod tests;\n",
            "track/wasm/across.rs": "",
            "track/wasm/tests.rs": "#[path = \"across_tests.rs\"]\nmod across_tests;\n",
            "track/wasm/across_tests.rs": "#[test] fn across() {}",
        }
        with tempfile.TemporaryDirectory() as src:
            for rel, text in files.items():
                Path(src, rel).parent.mkdir(parents=True, exist_ok=True)
                Path(src, rel).write_text(text, encoding="utf-8")
            mods, tested = agent_cargo.sim_modules(src)
        self.assertEqual(mods["track/derived_route_tests.rs"], "track::tests::route")
        self.assertEqual(mods["track/wasm/across_tests.rs"], "track::wasm::tests::across_tests")
        f = lambda paths: agent_cargo.changed_test_filters(paths, (mods, tested))   # noqa: E731
        self.assertEqual(f(["trainworld/sim/src/track/wasm/across.rs", "trainworld/sim/src/track/derived_route_tests.rs",
                            "trainworld/app/src/main.ts"]),
                         ["track::tests::route::", "track::wasm::across::", "track::wasm::tests::across_tests::"])
        self.assertEqual(f(["trainworld/sim/src/bin/demand_mem.rs"]), [])
        for whole in (None, ["trainworld/sim/src/lib.rs"], ["trainworld/sim/build.rs"],
                      ["trainworld/sim/src/shared/mod.rs"], ["trainworld/sim/src/shared/frame.rs"],
                      ["trainworld/sim/src/track/fixture.json"], ["trainworld/sim/src/track/gone.rs"]):
            with self.subTest(whole=whole):
                self.assertIsNone(f(whole))

        mods["track/wasm/edit_table_tests.rs"] = "track::wasm::tests::edit_table_tests"
        self.assertEqual(f(["trainworld/sim/src/track/derived_route_tests.rs"]),
                         ["track::tests::route::", "track::wasm::tests::edit_table_tests::"])

    def test_folder_test_filters(self):
        modules = agent_cargo.sim_modules()
        table = "track::wasm::tests::edit_table_tests::"
        cases = [
            ("demand/intercity/pass.rs", ["demand::intercity::"]),
            ("demand/intercity/drives.rs", ["demand::intercity::drives::"]),
            ("demand/kernel/assign.rs", ["demand::kernel::"]),
            ("demand/everyday/selection.rs", ["demand::everyday::"]),
            ("demand/api/pass.rs", ["demand::api::"]),
            ("track/save/blocks/early.rs", ["track::save::", table]),
            ("track/net/stations/shift.rs", ["track::net::stations::", table]),
            ("track/net/spread/lanes.rs", ["track::net::spread::", table, "track::wasm::tests::lanes_tests::"]),
            ("track/places/near.rs", ["track::places::", table]),
            ("track/wasm/across.rs", ["track::wasm::across::", "track::wasm::tests::across_tests::", table]),
            ("track/wasm/crossovers.rs", ["track::wasm::crossovers::", table]),
            ("track/wasm/flip.rs", ["track::wasm::flip::", table, "track::wasm::tests::flip_tests::"]),
            ("track/wasm/route.rs", ["track::wasm::route::", table, "track::wasm::tests::route_tests::"]),
            ("track/gap_pass/auto.rs", ["track::gap_pass::", table]),
        ]
        for path, expected in cases:
            with self.subTest(path=path):
                self.assertEqual(agent_cargo.changed_test_filters(["trainworld/sim/src/" + path], modules), expected)

    def test_check_first_and_unclaimed(self):
        """T-5753/T-5755: a compile error ends a full `test` before any claim or test build; `check` never claims, and stamps
        tw-sim-checked (with the hash from before it ran) only when all of CHECKS passed with no extra arguments."""
        testroot.make(self)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agent_cargo, "SIM", tmp), \
                mock.patch.object(agent_cargo.twpaths, "worker_run", return_value=""), \
                mock.patch.object(agent_cargo.master_tests, "record"), \
                mock.patch.object(agent_cargo.master_tests, "from_github", return_value=False), \
                mock.patch.object(agent_cargo, "claim") as claim, own_target(), \
                mock.patch.object(agent_cargo.win_pin, "pin_self"), mock.patch.object(agent_cargo, "cargo_exe", return_value="cargo"), \
                mock.patch.object(agent_cargo, "sim_tree", return_value="abc123"), \
                mock.patch.object(agent_cargo, "git_dir", return_value=None), \
                mock.patch.object(agent_cargo, "sim_changed_files", return_value=["trainworld/sim/src/lib.rs"]), \
                mock.patch("sys.stderr", new_callable=io.StringIO), mock.patch("builtins.print"):
            for argv, rcs, want_rc, stamped in ((["test"], [101], 101, False), (["check"], [0, 101], 101, False),
                                                (["check", "--lib"], [0, 0, 0], 0, False), (["check"], [0, 0, 0], 0, True)):
                stamp = Path(tmp, "target", agent_cargo.CHECKED)
                stamp.unlink(missing_ok=True)
                with self.subTest(argv=argv), mock.patch.object(agent_cargo.subprocess, "call", side_effect=rcs) as call, \
                        mock.patch.object(agent_cargo.subprocess, "run") as run, self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(argv)
                self.assertEqual(ex.exception.code, want_rc)
                self.assertEqual(call.call_count, len(rcs))
                self.assertEqual(call.call_args.kwargs["env"]["CARGO_BUILD_JOBS"], str(agent_cargo.CHECK_JOBS))
                run.assert_not_called()
                self.assertEqual(stamp.exists(), stamped, argv)
            claim.assert_not_called()
            self.assertTrue(agent_cargo.stamp_matches(agent_cargo.CHECKED, "abc123"))
            with mock.patch.object(agent_cargo.subprocess, "call") as call:
                self.assertEqual(agent_cargo.compile_check(), 0)
                call.assert_not_called()
            for changed, want in (([], 0), (["trainworld/sim/src/lib.rs"], 0)):
                with mock.patch.object(agent_cargo, "sim_changed_files", return_value=changed):
                    self.assertEqual(agent_cargo.checked(), want)
            with mock.patch.object(agent_cargo, "sim_changed_files", return_value=["trainworld/sim/src/lib.rs"]), \
                    mock.patch.object(agent_cargo, "sim_tree", return_value="edited"):
                self.assertEqual(agent_cargo.checked(), 1)

    def test_bin_tests_refused(self):
        """T-5802: compile_check refuses #[test] or #[cfg(test)] anywhere under src/bin/ before any cargo call."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agent_cargo, "SIM", tmp), own_target(), \
                mock.patch.object(agent_cargo, "git_dir", return_value=None), \
                mock.patch.object(agent_cargo, "sim_tree", return_value="abc123"), \
                mock.patch.object(agent_cargo, "stamp_matches", return_value=True), \
                mock.patch.object(agent_cargo, "cargo_exe", return_value="cargo"), \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            # no src/bin/ at all -> proceeds to cargo (stamp shortcut returns 0)
            self.assertEqual(agent_cargo.bin_tests(tmp), [])
            self.assertEqual(agent_cargo.compile_check(), 0)

            # clean bin file -> proceeds to cargo
            bin_dir = Path(tmp, "src", "bin")
            bin_dir.mkdir(parents=True)
            (bin_dir / "clean.rs").write_text("fn main() {}\n", encoding="utf-8")
            self.assertEqual(agent_cargo.bin_tests(tmp), [])
            with mock.patch.object(agent_cargo, "stamp_matches", return_value=False), \
                    mock.patch.object(agent_cargo.subprocess, "call", return_value=0) as call:
                self.assertEqual(agent_cargo.compile_check(), 0)
                self.assertEqual(call.call_count, len(agent_cargo.CHECKS))

            # top-level and nested bin files with #[test] / #[cfg(test)] -> refused before stamp or cargo
            for rel, body in (("src/bin/x.rs", "#[test]\nfn t() {}\n"), ("src/bin/x/y.rs", "#[cfg(test)]\nmod t {}\n")):
                with self.subTest(rel=rel):
                    p = Path(tmp, rel)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(body, encoding="utf-8")
                    err = io.StringIO()
                    try:
                        with mock.patch.object(agent_cargo.subprocess, "call") as call, mock.patch("sys.stderr", err):
                            rc = agent_cargo.compile_check()
                    finally:
                        p.unlink()
                    self.assertEqual(rc, 2)
                    call.assert_not_called()
                    self.assertIn(Path(rel).name, err.getvalue())
                    self.assertIn("lib", err.getvalue())

    def test_main_filtered_run_never_stamps_tested(self):
        base = ["cargo", "test", "--profile", "agent", "--lib"]
        for argv, want in (
            (["test", "t5418_"], base + ["--", "--test-threads=2", "t5418_"]),
            (["test", "--lib"], base + ["--", "--test-threads=2"]),
        ):
            with self.subTest(argv=argv):
                m_write, cmds = self._run_main(argv)
                m_write.assert_not_called()
                self.assertEqual(cmds, [want])

    def test_filtered_run_with_compile_errors_is_not_logged_as_a_test_run(self):
        for out, logged in (("error[E0425]: cannot find value `nope`\n", 0), ("running 1 test\ntest a ... FAILED\n", 1)):
            failed = subprocess.CompletedProcess([], 101, stdout=out)
            with self.subTest(out=out), mock.patch.object(agent_cargo, "run_cargo_captured", return_value=failed), \
                    mock.patch.object(agent_cargo, "log_run") as log:
                self._run_main(["test", "t5418_"], code=101)
            self.assertEqual(log.call_count, logged)

    def test_a_run_logs_its_wait_for_cores_and_where_its_tree_left_master(self):
        clock = [100.0]

        def claim(*_, **__):
            clock[0] += 90.0
            return 2

        for base, want in (("0123456789abcdef", "0123456789"), (None, None)):
            tree = testroot.make(self)
            log = str(tree / "runs.jsonl")
            with self.subTest(base=base), mock.patch.object(agent_cargo, "runs_log", return_value=log), \
                    mock.patch.object(agent_cargo, "master_base", return_value=base), \
                    mock.patch.object(agent_cargo.time, "monotonic", side_effect=lambda: clock[0]):
                self._run_main(["test", "t5418_"], claim=claim)
                with mock.patch.object(agent_cargo, "rerun_gate", return_value=(6, "no more")):
                    self._run_main(["test", "t5418_"], code=3)
                ran, refused = agent_cargo.read_runs(log)
                self.assertEqual((ran["wait_s"], ran.get("base"), "base" in ran), (90.0, want, bool(base)))
                self.assertEqual((refused["wait_s"], refused["refused"]), (0.0, True))

    def test_filtered_demand_run_never_stamps(self):
        write, cmds = self._run_main(["test", "--demand", "t5418_"])
        write.assert_not_called()
        self.assertEqual(cmds, [["cargo", "test", "--profile", "agent", "--features", "demand", "--lib", "--",
                                 "--test-threads=2", "t5418_"]])

    def test_suite_times_split_at_first_running_per_suite(self):
        timing = agent_cargo.TestTiming()
        with mock.patch.object(agent_cargo.time, "monotonic", side_effect=[0, 10, 12, 13, 20, 23, 25, 30]):
            for _ in range(2):
                timing.start()
                parse = agent_cargo.cargo_progress(timing)
                parse("     Running unittests src/lib.rs")
                parse("Running another binary")
                timing.finish()
            timing.start()
            timing.finish()  # compile failure
        self.assertEqual((timing.compile_s, timing.run_s), (22, 5))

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

    def test_test_suite_is_plain_for_track_only(self):
        features, note = agent_cargo.test_suite(False, ["trainworld/sim/src/track/edit.rs"])
        self.assertEqual(features, [])
        self.assertIsNotNone(note)
        self.assertIn("use --demand to run demand tests", note)

    def test_test_suite_is_demand_when_needed_or_forced(self):
        demand = (["--features", "demand"], None)
        self.assertEqual(agent_cargo.test_suite(True, ["trainworld/sim/src/track/edit.rs"]), demand)
        self.assertEqual(agent_cargo.test_suite(False, ["trainworld/sim/src/demand/api.rs"]), demand)
        self.assertEqual(agent_cargo.test_suite(False, ["trainworld/sim/Cargo.toml"]), demand)
        self.assertEqual(agent_cargo.test_suite(False, None), demand)

    def test_only_wasm_code_is_left_out_of_the_demand_build(self):
        # one native suite per run holds only while this does (heap.rs is compiled for WASM alone, by lib.rs)
        src = TOOLS.parent / "sim" / "src"
        absent = re.compile(r'not\(\s*(?:(?:any|all)\(\s*)?(?:[^()]*?)feature\s*=\s*"demand"')
        found = [f"{p.relative_to(src).as_posix()}: {line.strip()}"
                 for p in src.rglob("*.rs") if p != src / "heap.rs"
                 for line in p.read_text(encoding="utf-8").splitlines()
                 if absent.search(line) and 'all(target_arch = "wasm32",' not in line]
        self.assertEqual(found, [])


class WasmPlanTests(unittest.TestCase):
    def test_wasm_is_current_until_sim_an_input_or_a_module_changes(self):
        root = Path(testroot.make(self))
        tree = root.parent
        wasm = root / "app" / "src" / "wasm"
        inputs = ["app/src/game/maxVehicles.json", "app/src/game/countryIncome.json", "pipeline/longhaul.json"]

        def git(*args, when=None):
            env = dict(os.environ, **({"GIT_COMMITTER_DATE": f"{when} +0000"} if when else {}))
            subprocess.run(["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                           check=True, capture_output=True, env=env, creationflags=agent_cargo.CREATE_NO_WINDOW)

        def write(path, text, at):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            os.utime(path, (at, at))

        now = int(time.time())
        for rel in inputs:
            write(root / rel, "1", now)   # checked out after the modules below were built
        write(root / "sim/src/lib.rs", "".join(f'include_str!("../../{rel}");\n' for rel in inputs), now - 500)
        git("init", "-q")
        git("add", "-A")
        git("commit", "-qm", "inputs", when=now - 500)
        for module in ("track", "demand"):
            write(wasm / module / "sim_bg.wasm", "w", now - 100)
        write(wasm / ".sim-tree", "abc123\n", now + 10)

        def current(sim="abc123"):
            with mock.patch.object(agent_cargo, "TREE", str(tree)), \
                    mock.patch.object(agent_cargo, "APP", str(root / "app")), \
                    mock.patch.object(agent_cargo, "sim_tree", return_value=sim):
                return agent_cargo.wasm_current()

        self.assertTrue(current())
        self.assertFalse(current("edited"))
        income = root / inputs[1]
        write(income, "2", now - 200)   # uncommitted, from before the build
        self.assertTrue(current())
        write(income, "2", now - 50)    # uncommitted, since the build
        self.assertFalse(current())
        changed = agent_cargo.sim_changed_files(tree=tree, base_ref="HEAD", paths=agent_cargo.DEMAND_PATHS)
        self.assertEqual(changed, [income.relative_to(tree).as_posix()])
        self.assertEqual(agent_cargo.wasm_script(False, changed, True), ("wasm:agent", None))
        git("commit", "-qam", "later", when=now - 20)
        os.utime(income, (now, now))
        self.assertFalse(current())
        for module in ("track", "demand"):
            os.utime(wasm / module / "sim_bg.wasm", (now, now))
        self.assertTrue(current())
        os.utime(income, (now + 20, now + 20))   # written since the stamp
        self.assertFalse(current())
        os.utime(income, (now, now))
        (wasm / "demand" / "sim_bg.wasm").unlink()
        self.assertFalse(current())

    def test_landing_is_tied_through_compile_even_without_a_grant(self):
        testroot.make(self)
        for modules, script, grant, rc in [
            (["track", "demand"], "wasm:agent", 2, 1),
            (["demand"], "wasm:agent:demand", 0, 0),
            (["track"], "wasm:agent:track", 1, 0),
        ]:
            events = []

            def ledger(cmd, **kwargs):
                events.append(cmd[2])
                if cmd[2] == "claim":
                    self.assertEqual(cmd[cmd.index("--min") + 1], "1")
                    self.assertLessEqual(int(cmd[cmd.index("--timeout") + 1]), 10)
                    return subprocess.CompletedProcess(cmd, 0 if grant else 2, stdout=str(grant))

            def compile_wasm(cmd, env, *args, **kwargs):
                events.append(cmd[2])
                for key in ("CARGO_BUILD_JOBS", "BINARYEN_CORES", "RAYON_NUM_THREADS"):
                    self.assertEqual(env[key], str(grant or 1))
                return subprocess.CompletedProcess(cmd, rc, stdout="")

            with self.subTest(modules=modules), mock.patch.object(agent_cargo.subprocess, "run", ledger), \
                    mock.patch.object(agent_cargo, "_find_lld_link", return_value=None), \
                    mock.patch.object(agent_cargo, "run_cargo_captured", compile_wasm), \
                    mock.patch.object(agent_cargo.win_pin, "tie", lambda: events.append("tie")), \
                    mock.patch.object(agent_cargo.win_pin, "untie", lambda: events.append("untie")), \
                    self.assertRaises(SystemExit) as ex:
                agent_cargo._run("landing-wasm", modules)
            self.assertEqual(ex.exception.code, rc)
            self.assertEqual(events, ["tie", "claim", script] + (["release"] if grant else []) + ["untie"])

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
            ) as run_mock:
                self.assertTrue(agent_cargo.demand_wasm_fresh(tree=tmp, app_dir=str(app_dir)))
                log_cmd = run_mock.call_args_list[1][0][0]
                self.assertIn("trainworld/sim/src/shared", log_cmd)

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

            # Invalid names / traversal / the build folders
            for bad in ("", ".", "..", "_build", "../x", "a/b", "a\\b", "bad name"):
                with self.assertRaises(ValueError):
                    agent_cargo.resolve_tree_dir(bad, maps=tmp)

    def test_set_tree_updates_module_paths_and_main_uses_it(self):
        orig = (agent_cargo.TREE, agent_cargo.MAPS_CORES, agent_cargo.SIM, agent_cargo.APP)
        try:
            maps = testroot.make(self).parent
            main_cores = maps / "cores.py"
            main_cores.write_text("# cores\n", encoding="utf-8")
            tree = maps / ".tw-trees" / "demo-2"
            tree.mkdir(parents=True)
            (tree / ".git").write_text("gitdir: ../../.git/worktrees/demo-2\n", encoding="utf-8")

            with mock.patch.object(agent_cargo.win_pin, "pin_self"), \
                 mock.patch.object(agent_cargo.twpaths, "worker_run", return_value=""), \
                 mock.patch.object(agent_cargo, "checked", return_value=0) as m_checked:
                with self.assertRaises(SystemExit) as cm:
                    agent_cargo.main(["--tree", "demo-2", "checked"])
                self.assertEqual(cm.exception.code, 0)
                m_checked.assert_called_once()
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
            with mock.patch.object(agent_cargo, "SIM", d), mock.patch.object(agent_cargo.progress, "run_child", fake_run):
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

    def test_wasm_rust_lld_recovers_and_clears_only_wasm_incremental(self):
        err_msgs = (
            "error: linking with `rust-lld` failed: exit code: 1\n"
            "  = note: rust-lld: error: C:\\sim\\target\\wasm32-unknown-unknown\\agent\\incremental\\sim-1\\s-2\\a.rcgu.o: "
            "undefined symbol: llvm.expect.i1\n",
            "error: linking with `rust-lld` failed: exit code: 1\n"
            "  = note: rust-lld: error: not a valid wasm file: a.rcgu.o\n",
        )
        for msg in err_msgs:
            with self.subTest(msg=msg), tempfile.TemporaryDirectory() as d:
                wasm_inc = Path(d, "target", "wasm32-unknown-unknown", "agent", "incremental")
                wasm_deps = Path(d, "target", "wasm32-unknown-unknown", "agent", "deps")
                native_inc = Path(d, "target", "agent", "incremental")
                for p in (wasm_inc, wasm_deps, native_inc):
                    p.mkdir(parents=True)
                calls = []

                def fake_run(cmd, **kw):
                    calls.append((cmd, kw.get("cwd")))
                    if len(calls) == 1:
                        return subprocess.CompletedProcess(cmd, 1, stdout=msg)
                    return subprocess.CompletedProcess(cmd, 0, stdout="[INFO]: Done\n")

                with mock.patch.object(agent_cargo, "SIM", d), \
                     mock.patch.object(agent_cargo.progress, "run_child", fake_run), \
                     mock.patch("builtins.print") as m_print:
                    proc = agent_cargo.run_cargo_captured(
                        ["npm", "run", "wasm:agent"], {}, False, target="wasm32-unknown-unknown",
                    )

                self.assertEqual(len(calls), 2)
                self.assertEqual(proc.returncode, 0)
                self.assertFalse(wasm_inc.exists())
                self.assertTrue(wasm_deps.exists())
                self.assertTrue(native_inc.exists())
                printed = " ".join(str(a) for c in m_print.call_args_list for a in c.args)
                self.assertIn("target/wasm32-unknown-unknown/agent/incremental", printed)
                self.assertIn("retrying once", printed)

    def test_wasm_non_incremental_error_does_not_retry(self):
        for msg in ("error[E0425]: cannot find value `x`", "rust-lld: error: cannot open output file"):
            with self.subTest(msg=msg), tempfile.TemporaryDirectory() as d:
                wasm_inc = Path(d, "target", "wasm32-unknown-unknown", "agent", "incremental")
                wasm_inc.mkdir(parents=True)
                calls = []

                def fake_run(cmd, **kw):
                    calls.append(cmd)
                    return subprocess.CompletedProcess(cmd, 1, stdout=msg)

                with mock.patch.object(agent_cargo, "SIM", d), \
                     mock.patch.object(agent_cargo.progress, "run_child", fake_run):
                    proc = agent_cargo.run_cargo_captured(
                        ["npm", "run", "wasm:agent"], {}, False, target="wasm32-unknown-unknown",
                    )

                self.assertEqual(len(calls), 1)
                self.assertEqual(proc.returncode, 1)
                self.assertTrue(wasm_inc.exists())

    def test_incremental_dir_respects_target_profile_and_env(self):
        with mock.patch.object(agent_cargo, "SIM", "/fake/sim"):
            self.assertEqual(
                Path(agent_cargo.incremental_dir()),
                Path("/fake/sim/target/agent/incremental"),
            )
            self.assertEqual(
                Path(agent_cargo.incremental_dir(target="wasm32-unknown-unknown", profile="wasm")),
                Path("/fake/sim/target/wasm32-unknown-unknown/wasm/incremental"),
            )
            self.assertEqual(
                Path(agent_cargo.incremental_dir(target="wasm32-unknown-unknown", env={"CARGO_TARGET_DIR": "/custom"})),
                Path("/custom/wasm32-unknown-unknown/agent/incremental"),
            )

    def test_wasm_main_retries_on_rust_lld_and_stamps_sim_tree(self):
        testroot.make(self)
        err = (
            "error: linking with `rust-lld` failed: exit code: 1\n"
            "  = note: rust-lld: error: undefined symbol: llvm.expect.i1\n"
        )
        for argv, expected_script in ((["wasm"], "wasm:agent:track"), (["wasm", "--demand"], "wasm:agent")):
            with self.subTest(argv=argv), tempfile.TemporaryDirectory() as tmp:
                sim_dir = Path(tmp, "sim")
                app_dir = Path(tmp, "app")
                wasm_inc = sim_dir / "target" / "wasm32-unknown-unknown" / "agent" / "incremental"
                wasm_inc.mkdir(parents=True)
                (app_dir / "src" / "wasm").mkdir(parents=True)
                npm_calls = []

                def fake_run(cmd, **kw):
                    if cmd and cmd[0] == "npm":
                        npm_calls.append(cmd)
                        if len(npm_calls) == 1:
                            return subprocess.CompletedProcess(cmd, 1, stdout=err)
                        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")
                    return subprocess.CompletedProcess(cmd, 0, stdout="")

                with mock.patch.object(agent_cargo, "TREE", tmp), \
                     mock.patch.object(agent_cargo, "SIM", str(sim_dir)), \
                     mock.patch.object(agent_cargo, "APP", str(app_dir)), \
                     mock.patch.object(agent_cargo, "claim", return_value=2), \
                     own_target(), \
                     mock.patch.object(agent_cargo.win_pin, "pin_self"), \
                     mock.patch.object(agent_cargo.win_pin, "tie"), \
                     mock.patch.object(agent_cargo.win_pin, "untie"), \
                     mock.patch.object(agent_cargo, "sim_tree", return_value="abc123"), \
                     mock.patch.object(agent_cargo, "sim_changed_files", return_value=[]), \
                     mock.patch.object(agent_cargo, "demand_wasm_fresh", return_value=True), \
                     mock.patch.object(agent_cargo.subprocess, "run", fake_run), \
                     mock.patch.object(agent_cargo.progress, "run_child", fake_run), \
                     mock.patch("sys.stdout", new_callable=io.StringIO), \
                     self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(argv)

                self.assertEqual(ex.exception.code, 0)
                self.assertEqual(
                    npm_calls,
                    [["npm", "run", expected_script, "--prefix", str(app_dir)]] * 2,
                )
                self.assertFalse(wasm_inc.exists())
                self.assertEqual((app_dir / "src" / "wasm" / ".sim-tree").read_text(encoding="utf-8"), "abc123\n")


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

    def test_cargo_env_deduplicates_path(self):
        sep = os.pathsep
        cargo_bin = os.path.join("C:\\Users\\test", ".cargo", "bin")
        raw = sep.join([
            "C:\\Tools\\Bin",
            cargo_bin.upper() + "\\",
            "",
            "c:\\tools\\bin\\",
            "C:/Tools/Bin/",
            "C:\\Windows\\System32",
            "c:\\windows\\system32",
        ])
        env = self._env({"USERPROFILE": "C:\\Users\\test", "PATH": raw})
        self.assertEqual(env["PATH"].split(sep), [cargo_bin, "C:\\Tools\\Bin", "C:\\Windows\\System32"])


class BuildFolders(unittest.TestCase):
    """Trees a and b in a folder of their own, with `count` build folders."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trees = Path(temp.name).resolve() / ".tw-trees"
        self.build = self.trees / "_build"
        for name in "ab":
            self.open_tree(name)
        (self.trees.parent / "artifacts").mkdir()
        self.disk = mock.Mock(return_value=mock.Mock(free=1e12))   # whatever this computer has free
        for patch in (mock.patch.object(agent_cargo.win_pin, "tie"), mock.patch.object(agent_cargo.win_pin, "untie"),
                      mock.patch.object(agent_cargo, "BUILD_FOLDERS", 1), mock.patch.object(agent_cargo.shutil, "disk_usage", self.disk)):
            patch.start()
            self.addCleanup(patch.stop)

    def open_tree(self, name):
        (self.trees / name / "trainworld" / "sim").mkdir(parents=True, exist_ok=True)
        (self.trees / name / ".git").write_text("")

    def take(self, name):
        return agent_cargo._take_folder(str(self.build), str(self.trees / name))

    def built_in(self, name):
        """The number of the folder a build of tree `name` runs in."""
        with self.folder(name) as place:
            return int(Path(place.target).parent.name)

    @contextlib.contextmanager
    def folder(self, name, command=""):
        tree = self.trees / name
        with mock.patch.object(agent_cargo, "TREE", str(tree)), \
                mock.patch.object(agent_cargo, "SIM", str(tree / "trainworld" / "sim")), \
                agent_cargo.build_folder(command=command) as place:
            yield place


@unittest.skipUnless(os.name == "nt", "the build folders are Windows junctions")
class BuildFolderTests(BuildFolders):
    def test_two_trees_never_share_a_folder(self):
        with mock.patch.object(agent_cargo, "BUILD_FOLDERS", 2):
            with self.folder("a") as a, self.folder("b") as b:
                self.assertNotEqual(a.target, b.target)
                for place, name in ((a, "a"), (b, "b")):
                    self.assertTrue(os.path.samefile(place.tree, self.trees / name))
                self.assertIsNone(self.take("c"))
            with mock.patch.object(agent_cargo, "_switch") as switch:   # each finds its own again, unswitched
                with self.folder("b") as again, self.folder("a") as other:
                    self.assertEqual((again, other), (b, a))
                switch.assert_not_called()

    def test_a_tree_gets_its_own_folder_back_and_waits_for_it(self):
        self.open_tree("c")
        with mock.patch.object(agent_cargo, "BUILD_FOLDERS", 3):
            own = self.built_in("a")
            self.assertEqual(len({own, self.built_in("b"), self.built_in("c")}), 3)
            self.assertEqual(self.built_in("a"), own)
            with self.folder("a"):
                self.assertIsNone(self.take("a"))   # a second command of the tree, with other folders free

    def test_a_closed_trees_folder_is_reused_before_a_new_one_is_made(self):
        with mock.patch.object(agent_cargo, "BUILD_FOLDERS", 3):
            closed, kept = self.built_in("a"), self.built_in("b")
            (self.trees / "a" / ".git").unlink()
            self.open_tree("c")
            self.assertEqual(self.built_in("c"), closed)
            self.assertEqual(self.built_in("b"), kept)
            self.assertFalse((self.build / "3").exists())

    def test_with_no_room_for_another_the_longest_unused_folder_is_taken(self):
        names = [f"t{n}" for n in range(11)]
        for name in names:
            self.open_tree(name)
        with mock.patch.object(agent_cargo, "BUILD_FOLDERS", 10):
            folders = [self.built_in(name) for name in names[:10]]
            self.assertEqual(sorted(folders), list(range(1, 11)))
            for age, number in enumerate([folders[3], *folders[:3], *folders[4:]]):
                os.utime(self.build / str(number) / "lock", (1e9 + age, 1e9 + age))
            self.assertEqual(self.built_in(names[10]), folders[3])   # an eleventh living tree
            self.disk.return_value = mock.Mock(free=0)
            shutil.rmtree(self.build / str(folders[5]))
            self.assertEqual(self.built_in(names[3]), folders[0])   # none is made on a full disk

    def test_two_at_once_choose_one_after_the_other(self):
        self.build.mkdir()
        with agent_cargo.lock_build(str(self.build)):
            self.assertIsNone(self.take("a"))
        self.assertEqual(self.built_in("a"), 1)

    def test_the_path_from_sim_to_artifacts_is_a_trees(self):
        (self.trees.parent / "artifacts" / "x.save").write_text("x")
        for name in "ab":
            with self.folder(name) as place:
                self.assertTrue(os.path.exists(place.sim + "/../../../../artifacts/x.save"))

    def test_a_killed_holder_frees_its_folder(self):
        (self.build / "1").mkdir(parents=True)
        code = ("import sys, time; sys.path[:0] = sys.argv[1:3]; import agent_cargo; "
                "lock = agent_cargo.lock_build(sys.argv[3]); print(bool(lock), flush=True); time.sleep(60)")
        with subprocess.Popen([sys.executable, "-c", code, str(TOOLS), str(TOOLS.parents[1]), str(self.build / "1")],
                              stdout=subprocess.PIPE, text=True, creationflags=agent_cargo.CREATE_NO_WINDOW) as holder:
            try:
                self.assertEqual(holder.stdout.readline().strip(), "True")
                self.assertIsNone(self.take("a"))
            finally:
                # the venv's python.exe is a launcher; its child holds the lock and dies with it
                holder.kill()
        with self.folder("a"):
            pass

    def test_a_tree_looking_for_a_folder_never_stops_a_switch(self):
        with self.folder("a"):
            pass
        with open(self.build / "1" / "last"), self.folder("b") as place:
            self.assertTrue(os.path.samefile(place.tree, self.trees / "b"))
        with mock.patch.object(agent_cargo, "open", side_effect=PermissionError, create=True):
            self.assertEqual(agent_cargo._owner(str(self.build / "1")), "")

    def test_an_interrupted_build_keeps_its_folder_and_programs_tied_until_it_ends(self):
        code = ("import subprocess, sys; sys.path[:0] = sys.argv[1:3]; import agent_cargo as ac\n"
                "ac.set_tree(sys.argv[3]); ac.BUILD_FOLDERS = 1; ac.win_pin.untie = lambda: print('untied', flush=True)\n"
                "try:\n"
                "    with ac.build_folder():\n"
                "        child = subprocess.Popen(['ping', '-n', '30', '127.0.0.1'], stdout=subprocess.DEVNULL, creationflags=ac.CREATE_NO_WINDOW)\n"
                "        print(child.pid, flush=True)\n"
                "        raise KeyboardInterrupt\n"
                "except KeyboardInterrupt:\n"
                "    print('interrupted', flush=True)\n"
                "    sys.stdin.read()\n")
        with subprocess.Popen([sys.executable, "-c", code, str(TOOLS), str(TOOLS.parents[1]), str(self.trees / "a")],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              creationflags=agent_cargo.CREATE_NO_WINDOW) as holder:
            pid = int(holder.stdout.readline())
            said = holder.stdout.readline()
            early = agent_cargo.lock_build(str(self.build / "1"))
            if early:
                early.close()
        self.assertEqual((said, early), ("interrupted\n", None))
        until = time.monotonic() + 1   # Windows may end the ping a few ms after its parent
        while (running := agent_cargo.win_pin._process_image_name(pid)) and time.monotonic() < until:
            pass
        self.assertIsNone(running)
        agent_cargo.lock_build(str(self.build / "1")).close()

    def test_a_junction_to_a_removed_tree_is_replaced_and_the_tree_behind_it_left_alone(self):
        kept = self.trees / "b" / "trainworld" / "sim" / "kept"
        kept.write_text("x")
        with self.folder("a"):
            pass
        shutil.rmtree(self.trees / "a")
        for name in "ba":
            self.open_tree(name)
            with self.folder(name) as place:
                self.assertTrue(os.path.samefile(place.tree, self.trees / name))
        self.assertTrue(kept.exists())

    def test_the_compile_check_gives_its_folder_back_before_the_claim(self):
        testroot.make(self)
        seen, events = [], []
        real_folder = agent_cargo.build_folder

        @contextlib.contextmanager
        def track_folder(*args, **kwargs):
            events.append("folder_enter")
            try:
                with real_folder(*args, **kwargs) as place:
                    yield place
            finally:
                events.append("folder_exit")

        def call(cmd, **kwargs):
            seen.append(Path(kwargs["cwd"]))
            self.assertIsNone(agent_cargo.lock_build(str(self.build / "1")))
            return 0

        def claim(*args, **kwargs):
            events.append("claim")
            self.assertIsNone(agent_cargo.lock_build(str(self.build / "1")))
            raise SystemExit("claimed")

        tree = self.trees / "a"
        with mock.patch.object(agent_cargo, "TREE", str(tree)), \
                mock.patch.object(agent_cargo, "SIM", str(tree / "trainworld" / "sim")), \
                mock.patch.object(agent_cargo, "sim_changed_files", return_value=[]), \
                mock.patch.object(agent_cargo, "sim_tree", return_value=None), \
                mock.patch.object(agent_cargo, "git_dir", return_value=None), \
                mock.patch.object(agent_cargo, "cargo_exe", return_value="cargo"), \
                mock.patch.object(agent_cargo, "build_folder", track_folder), \
                mock.patch.object(agent_cargo.subprocess, "call", call), \
                mock.patch.object(agent_cargo, "claim", claim), self.assertRaisesRegex(SystemExit, "claimed"):
            agent_cargo._run("test", ["--full"])
        self.assertEqual(seen, [self.build / "1" / "tree" / "trainworld" / "sim"] * len(agent_cargo.CHECKS))
        self.assertEqual(events, ["folder_enter", "folder_exit", "folder_enter", "claim", "folder_exit"])

    def test_waiting_for_folder_holds_no_cores_and_names_holder(self):
        testroot.make(self)
        tree = self.trees / "a"
        log = str(tree / "runs.jsonl")
        clock = [100.0]
        events = []
        holder_cmd = "figures --next --player big --rounds 3"
        out = io.StringIO()
        done = subprocess.CompletedProcess([], 0, stdout="test result: ok. 1 passed\n")
        stack = contextlib.ExitStack()

        def sleep(secs):
            events.append("wait")
            clock[0] += 10.0
            stack.close()

        def claim(*args, **kwargs):
            events.append("claim")
            self.assertIsNone(agent_cargo.lock_build(str(self.build / "1")))
            clock[0] += 5.0
            return 2

        try:
            with mock.patch.object(agent_cargo, "TREE", str(tree)), \
                    mock.patch.object(agent_cargo, "SIM", str(tree / "trainworld" / "sim")), \
                    mock.patch.object(agent_cargo, "runs_log", return_value=log), \
                    mock.patch.object(agent_cargo, "sim_changed_files", return_value=[]), \
                    mock.patch.object(agent_cargo, "master_base", return_value=None), \
                    mock.patch.object(agent_cargo, "git_dir", return_value=None), \
                    mock.patch.object(agent_cargo, "claim", claim), \
                    mock.patch.object(agent_cargo, "run_cargo_captured", return_value=done), \
                    mock.patch.object(agent_cargo.subprocess, "run", return_value=done), \
                    mock.patch.object(agent_cargo.time, "monotonic", side_effect=lambda: clock[0]), \
                    mock.patch.object(agent_cargo.time, "sleep", sleep), \
                    mock.patch("sys.stdout", out):
                stack.enter_context(agent_cargo.build_folder(command=holder_cmd))
                self.assertEqual(agent_cargo._read_holder(str(self.build / "1")), (os.getpid(), holder_cmd))
                with self.assertRaises(SystemExit) as ex:
                    agent_cargo._run("test", ["t5418_"])
        finally:
            stack.close()

        self.assertEqual(ex.exception.code, 0)
        self.assertEqual(events, ["wait", "claim"])
        self.assertIn(f"another build is in this tree's folder: {holder_cmd} (pid {os.getpid()})", out.getvalue())
        self.assertEqual(agent_cargo.read_runs(log)[0]["wait_s"], 15.0)
        self.assertIsNone(agent_cargo._read_holder(str(self.build / "1")))

    def test_waiting_line_for_every_folder_and_stale_holder(self):
        with self.folder("a", command="test a"):
            waiting = []
            self.assertIsNone(agent_cargo._take_folder(str(self.build), str(self.trees / "b"), waiting=waiting))
            self.assertEqual(agent_cargo._wait_note(waiting), "another build is in every folder")

            holder = self.build / "1" / "holder"
            for payload, age in (
                (json.dumps({"pid": 99999999, "command": "dead"}), None),
                (json.dumps({"pid": os.getpid(), "command": "reused"}), 1000),
                ("{bad json", None),
            ):
                holder.write_text(payload, encoding="utf-8")
                if age is not None:
                    os.utime(holder, (age, age))
                self.assertIsNone(agent_cargo._take_folder(str(self.build), str(self.trees / "a"), waiting=waiting))
                self.assertEqual(agent_cargo._wait_note(waiting), "another build is in this tree's folder")

            with mock.patch.object(agent_cargo, "open", side_effect=PermissionError, create=True):
                self.assertIsNone(agent_cargo._read_holder(str(self.build / "1")))
            self.assertEqual(agent_cargo._wait_note(waiting), "another build is in this tree's folder")
        self.assertEqual(holder.read_text(encoding="utf-8"), "")


@unittest.skipUnless(os.name == "nt" and shutil.which("cargo", path=agent_cargo._cargo_env(1)["PATH"]), "needs cargo on Windows")
class BuildFolderCargoTest(BuildFolders):
    """Real cargo on a small crate: a wrong program would be silent. The second tree's files are older than the first's build."""

    def setUp(self):
        super().setUp()
        self.log = self.trees / "cwd.log"
        self.wrapper = self.trees / "wrapper.cmd"
        self.wrapper.write_text(f'@cd>>"{self.log}"\n@%*\n')
        for name in "ab":
            sim = self.trees / name / "trainworld" / "sim"
            files = {"Cargo.toml": '[package]\nname = "trainworld-sim"\nversion = "0.1.0"\nedition = "2021"\n',
                     "src/main.rs": "mod one;\nmod two;\nmod word;\n"
                                    'fn main() { println!("{} {} {}", one::f(3), two::f(4), word::word()); }\n',
                     "src/one.rs": "#[inline(never)]\npub fn f(n: u32) -> String { format!(\"{n:?}\") }\n",
                     "src/two.rs": "#[inline(never)]\npub fn f(n: u32) -> u32 { (0..n).sum() }\n",
                     "src/word.rs": f'pub fn word() -> &\'static str {{ "tree-{name}" }}\n'}
            for rel, text in files.items():
                path = sim / rel
                path.parent.mkdir(exist_ok=True)
                path.write_text(text)
                if name == "b":
                    os.utime(path, (1e9, 1e9))

    def built(self, name):
        with self.folder(name) as place:
            env = dict(agent_cargo._cargo_env(2, place.target), RUSTC_WRAPPER=str(self.wrapper))
            run = subprocess.run([agent_cargo.cargo_exe(env), "run", "--offline"], cwd=place.sim, env=env, capture_output=True,
                                 text=True, creationflags=agent_cargo.CREATE_NO_WINDOW)
            self.assertEqual(run.returncode, 0, run.stderr)
            return run.stdout.split()[-1]

    def test_the_second_tree_keeps_saved_work_and_runs_its_own_program(self):
        self.assertEqual(self.built("a"), "tree-a")
        first = set(self.build.glob("1/target/debug/incremental/*/s-*"))
        self.assertEqual(self.built("b"), "tree-b")
        sim = self.build / "1" / "tree" / "trainworld" / "sim"
        self.assertEqual({Path(line) for line in self.log.read_text().splitlines()}, {sim})
        objects = [o for s in set(self.build.glob("1/target/debug/incremental/*/s-*")) - first for o in s.glob("*.o")]
        self.assertTrue(any(o.stat().st_nlink > 1 for o in objects), f"no saved work kept of {len(objects)} files")

    def test_a_switch_cut_short_anywhere_is_done_again(self):
        import _winapi

        def after(owner, name):
            real = getattr(owner, name)

            def cut(*args, **kwargs):
                real(*args, **kwargs)
                raise KeyboardInterrupt
            return mock.patch.object(owner, name, cut)

        def write(number):
            """Cuts at the switch's first write of `last` (once emptied) or its second (not yet written)."""
            writes = []

            def cut(path, mode="r", **kwargs):
                if mode == "w":
                    writes.append(path)
                    if len(writes) == number:
                        if number == 1:
                            open(path, mode).close()
                        raise KeyboardInterrupt
                return open(path, mode, **kwargs)
            return mock.patch.object(agent_cargo, "open", cut, create=True)

        cuts = {"last emptied": write(1), "junction removed": after(os, "rmdir"),
                "junction made": after(_winapi, "CreateJunction"),
                "one fingerprint gone": after(shutil, "rmtree"),
                "all but last": write(2)}
        for step, cut in cuts.items():
            with self.subTest(step):
                self.assertEqual(self.built("a"), "tree-a")
                with cut, self.assertRaises(KeyboardInterrupt), self.folder("b"):
                    pass
                self.assertEqual(self.built("b"), "tree-b")


class PassthroughTests(unittest.TestCase):
    def test_passthrough_adds_agent_profile(self):
        f = agent_cargo.cargo_passthrough_args
        self.assertEqual(f(["build", "--lib"]), ["build", "--profile", "agent", "--lib"])
        self.assertEqual(f(["build", "--release"]), ["build", "--release"])
        self.assertEqual(f(["test", "--profile=dev"]), ["test", "--profile=dev"])
        self.assertEqual(f(["fmt"]), ["fmt"])
        self.assertEqual(f([]), [])


class WorkerCargoTests(unittest.TestCase):
    """T-5743: in a worker run the cargo form compiles and inspects only, on the worker's own tree."""

    def test_compile_only_forms_pass(self):
        f = agent_cargo.worker_refusal
        for verb, args in (("build", ["--lib", "--features", "demand"]), ("check", ["--all-targets"]),
                           ("test", ["--lib", "--no-run", "--", "x"]), ("test", ["--no-run", "--profile", "agent"]),
                           ("clippy", ["--", "-D", "warnings", "-Aclippy::x"]), ("tree", ["-p", "trainworld_sim"]),
                           ("metadata", ["--format-version", "1"]), ("build", ["--profile=agent", "-j2", "-q"])):
            self.assertIsNone(f(verb, args), (verb, args))

    def test_running_other_profiles_and_other_folders_are_refused(self):
        f = agent_cargo.worker_refusal
        for verb, args in (("run", []), ("bench", []), ("install", ["x"]), ("clean", []), ("+nightly", ["build"]),
                           ("test", []), ("test", ["--", "--no-run"]), ("build", ["--release"]), ("build", ["-r"]),
                           ("build", ["-vr"]), ("build", ["--profile", "release"]), ("build", ["--profile=dev"]),
                           ("build", ["--profile"]), ("build", ["--target-dir", "x"]), ("build", ["--target-dir=x"]),
                           ("build", ["--out-dir", "x"]), ("build", ["--manifest-path", "../x/Cargo.toml"]),
                           ("build", ["--config", "x"]), ("build", ["-C", "x"]),
                           ("clippy", ["--", "-C", "linker=calc"]), ("clippy", ["--", "-Clinker=calc"]),
                           ("clippy", ["--", "x.rs"])):
            self.assertIsNotNone(f(verb, args), (verb, args))

    def test_main_refuses_before_claiming(self):
        testroot.make(self)
        with mock.patch.object(agent_cargo.twpaths, "worker_run", return_value="run-a"), \
             mock.patch.object(agent_cargo.twpaths, "worker_tree", return_value=agent_cargo.FILE_TREE), \
             mock.patch.object(agent_cargo, "claim") as claim, mock.patch.object(agent_cargo, "build_folder") as folder, \
             mock.patch.object(agent_cargo.win_pin, "pin_self"), mock.patch("sys.stderr", new_callable=io.StringIO):
            for argv in (["cargo", "run"], ["cargo"], ["check", "--target-dir", "x"]):
                with self.assertRaises(SystemExit) as ex:
                    agent_cargo.main(argv)
                self.assertEqual(ex.exception.code, 2, argv)
            claim.assert_not_called()
            folder.assert_not_called()
        self.assertEqual(agent_cargo.worker_main_refusal("test", [], agent_cargo.FILE_TREE), None)
        with mock.patch.object(agent_cargo.twpaths, "worker_tree", return_value=agent_cargo.FILE_TREE):
            self.assertIn("own tree", agent_cargo.worker_main_refusal("test", [], os.path.dirname(agent_cargo.FILE_TREE)))

    def test_cargo_runs_by_its_path_without_a_shell(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d, "cargo.exe" if os.name == "nt" else "cargo")
            exe.write_text("", encoding="utf-8")
            exe.chmod(0o755)
            self.assertEqual(os.path.normcase(agent_cargo.cargo_exe({"PATH": d})), os.path.normcase(str(exe)))
            with self.assertRaises(SystemExit):
                agent_cargo.cargo_exe({"PATH": os.path.join(d, "none")})


class LockOwnerTests(unittest.TestCase):
    def test_a_marker_replaced_by_a_live_owner_while_it_is_read(self):
        """T-7486: the age and the pid come from the one file opened."""
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "1.json"

            def replaced(*args, **kw):
                marker.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
                return open(*args, **kw)

            marker.write_text(json.dumps({"pid": 99999999}), encoding="utf-8")
            os.utime(marker, (1000, 1000))
            with mock.patch.object(agent_cargo, "open", replaced, create=True):
                self.assertTrue(agent_cargo._lock_live(str(marker)))
            self.assertTrue(marker.exists())


if __name__ == "__main__":
    unittest.main()
