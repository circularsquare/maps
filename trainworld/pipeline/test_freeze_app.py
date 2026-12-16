"""The frozen app/ and sim/ copies have every other top-level folder linked beside them, so every ../ path the app
and sim reach lands inside the copy (T-5534, T-5625, T-5711), and a Vite that cannot resolve an import stops the
gate's step.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_freeze_app.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TW = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import simbin  # noqa: E402
import world_run  # noqa: E402

# a string literal starting ../ in app sources; a path in sim's include_str!/include_bytes!
APP_REF = re.compile(r"""["'](\.\./[^"'\s]+)["']""")
SIM_REF = re.compile(r"""include_(?:str|bytes)!\(\s*"([^"]+)"\s*\)""")


def reached(folder, globs, pattern):
    """Each tree-relative path a source under `folder` names outside `folder`, with the file naming it."""
    out = []
    for g in globs:
        for f in (TW / folder).glob(g):
            if "node_modules" in f.parts or "target" in f.parts:
                continue
            for ref in pattern.findall(f.read_text(encoding="utf-8", errors="replace")):
                rel = Path(os.path.normpath(f.parent / ref)).relative_to(TW)
                if rel.parts[0] != folder:
                    out.append((rel, f.relative_to(TW)))
    return out


def make_tree(root):
    (root / "app" / "node_modules").mkdir(parents=True)
    (root / "app" / "node_modules" / "keep.txt").write_text("nm", encoding="utf-8")
    (root / "app" / "dist").mkdir(parents=True)
    (root / "app" / "dist" / "skip.txt").write_text("dist", encoding="utf-8")
    (root / "app" / "vite.config.ts").write_text("// stub\n", encoding="utf-8")
    (root / "data" / "packs").mkdir(parents=True)
    (root / "data" / "packs" / "keep.bin").write_text("pack", encoding="utf-8")
    (root / "pipeline").mkdir()
    (root / "pipeline" / "longhaul.json").write_text("{}", encoding="utf-8")
    (root / "checks").mkdir()
    (root / "checks" / "x.mjs").write_text("//", encoding="utf-8")
    (root / "sim" / "target").mkdir(parents=True)
    (root / "sim" / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
    levels = root / "sim" / "save-levels"
    levels.mkdir(parents=True)
    (levels / "BASE").write_text("40\n", encoding="utf-8")
    return levels


class FreezeAppTests(unittest.TestCase):
    def test_step_reads_frozen_code_and_writes_live_outputs(self):
        from run_commit import OUTPUTS
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "trainworld"
            cache = root.parent / "cache"
            shutil.copytree(HERE, root / "pipeline", ignore=shutil.ignore_patterns("__pycache__"))
            (root / "tools").mkdir()
            shutil.copy2(TW / "tools/twpaths.py", root / "tools/twpaths.py")
            (root / "checks").mkdir()
            probe = root / "checks/probe.py"
            probe.write_text("""
from pathlib import Path
from run_commit import OUTPUTS
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT.parent / 'artifacts'
PLAN = ROOT / 'pipeline/world_plan.json'
PATHS = tuple(ROOT / p for p in OUTPUTS)
if __name__ == '__main__':
    print(ARTIFACTS, PLAN, sep="\\n")
    for p in PATHS:
        print(p)
""", encoding="utf-8")
            try:
                with mock.patch.object(simbin, "_cache_dir", return_value=cache), simbin.frozen_code(root) as code:
                    probe.write_text("raise AssertionError('live check')", encoding="utf-8")
                    self.assertTrue(simbin._key_in_use(cache, code.name))
                    before = root / "before.json"
                    with mock.patch.object(world_run, "CODE", code), mock.patch.dict(os.environ, TW_CODE_DIR=str(code)):
                        run = world_run.Run({"root": str(root)})
                        ok, _, tail = run.step("fit_board", ["stamps", str(before)], root / "fit.log")
                        self.assertTrue(ok, tail)
                        self.assertEqual(before.read_text(encoding="utf-8"), "{}")
                    env = dict(os.environ, TW_CODE_DIR=str(code), TW_RUN_ROOT=str(root))
                    result = subprocess.run([sys.executable, "-I", str(root / "pipeline/world_run.py"), "step", "probe"],
                                            env=env, capture_output=True, text=True, encoding="utf-8",
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    artifacts, *outputs = result.stdout.splitlines()
                    self.assertEqual(artifacts, str(root.parent / "artifacts"))
                    self.assertEqual(outputs, [str(root / p) for p in ("pipeline/world_plan.json", *OUTPUTS)])
                    # T-6683: a step's own child (osm_features' readers) runs the copy without Redirect, and still
                    # finds tools/ and the tree's locks, not the cache the copy sits in
                    child = ("import sys; sys.path.insert(0, sys.argv[1]); import checkout, shared_lock; "
                             "print(checkout.MAPS); print(shared_lock._dir(None))")
                    result = subprocess.run([sys.executable, "-I", "-c", child, str(code / "pipeline")],
                                            env={k: v for k, v in os.environ.items() if k != "TW_TEST_ROOT"},
                                            capture_output=True, text=True, encoding="utf-8",
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines(), [str(root.parent), str(root / "data/work/world_run/locks")])
                self.assertFalse(simbin._key_in_use(cache, code.name))
            finally:
                for entry in cache.glob("*"):
                    if entry.is_dir():
                        simbin.drop_linked(entry)

    def test_hand_step_keeps_its_runner_and_scratch_root(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ):
            os.environ.pop("TW_CODE_DIR", None)
            run = world_run.Run(world_run.parse_kind("build", ["T-1", "a", "--root", tmp]))
            with mock.patch.object(world_run.subprocess, "Popen") as spawn:
                spawn.return_value.wait.return_value = 0
                run.step("@groups", ["a"], run.work / "groups.log", quiet=True)
            self.assertEqual(Path(spawn.call_args.args[0][3]), HERE / "world_run.py")
            self.assertEqual(Path(spawn.call_args.kwargs["env"]["TW_RUN_ROOT"]), run.root)

    def test_every_path_the_app_and_sim_reach_is_in_their_copy(self):
        app = reached("app", ["vite.config.ts", "src/**/*.ts", "src/**/*.tsx"], APP_REF)
        sim = reached("sim", ["src/**/*.rs", "build.rs"], SIM_REF)
        self.assertTrue(any(r.parts[0] == "data" for r, _ in app))  # the scan sees vite.config's ../data
        self.assertTrue(any(r.parts[0] == "app" for r, _ in sim))  # and sim's include_str! of app files
        app_has = set(simbin.beside(TW, "app", "sim"))
        sim_has = set(simbin.beside(TW, "sim"))
        for rel, by in app:
            self.assertTrue(rel.parts[0] in app_has or rel.parts[:2] == ("sim", "save-levels"),
                            f"{by} reaches {rel.as_posix()}, which the gate's app copy lacks")
        for rel, by in sim:
            self.assertIn(rel.parts[0], sim_has, f"{by} reaches {rel.as_posix()}, which the frozen sim copy lacks")

    def test_freeze_app_links_every_folder_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            levels = make_tree(root)
            run = world_run.Run({"jobs": 1, "root": str(root)})
            fake_shared = mock.MagicMock()  # its held() is a context manager
            with mock.patch.object(world_run, "shared", return_value=fake_shared):
                game = root / "app" / "src" / "game"
                game.mkdir(parents=True)
                frozen_app = run.freeze_app()
                (game / "registry.json").write_text('{"cities": ["new"]}', encoding="utf-8")
                (game / "flags.json").write_text("{}", encoding="utf-8")
                # T-5885: each gate's Vite serves the run's one copy, with the registry as the gate left it
                vite = mock.Mock()
                vite.poll.return_value = None
                with mock.patch.object(world_run.subprocess, "Popen", return_value=vite) as popen, \
                        mock.patch("urllib.request.urlopen"), mock.patch.object(world_run.time, "sleep"), \
                        mock.patch.object(run, "check_port", return_value=6360):
                    run.start_vite(root / "region1")
                popen.call_args.kwargs["stdout"].close()
                self.assertEqual(popen.call_args.kwargs["env"]["TW_APP_DIR"], str(frozen_app))
                self.assertEqual(fake_shared.held.call_args.args[0], "registry")  # copied as no register writes it
                self.assertEqual(run.freeze_app(), frozen_app)
            try:
                top = run.frozen
                self.assertEqual(frozen_app, top / "app")
                fake_shared.wait_app.assert_called_once_with(world_run.REAL)
                self.assertEqual((frozen_app / "src" / "game" / "registry.json").read_text(encoding="utf-8"), '{"cities": ["new"]}')
                self.assertFalse((frozen_app / "src" / "game" / "flags.json").exists())  # app code stays as frozen
                self.assertFalse((frozen_app / "dist").exists())
                self.assertEqual((frozen_app / "node_modules" / "keep.txt").read_text(encoding="utf-8"), "nm")
                self.assertEqual((top / "data" / "packs" / "keep.bin").read_text(encoding="utf-8"), "pack")
                self.assertTrue((top / "pipeline" / "longhaul.json").exists())
                self.assertTrue((top / "checks" / "x.mjs").exists())
                self.assertEqual(sorted(p.name for p in (top / "sim").iterdir()), ["save-levels"])
                # the copy keeps the save levels it was made with
                (levels / "T-9999.level").write_text("later\n", encoding="utf-8")
                self.assertFalse((top / "sim" / "save-levels" / "T-9999.level").exists())
            finally:
                run.drop_frozen()
            self.assertIsNone(run.frozen)
            self.assertFalse(top.exists())
            for p in ["app/node_modules/keep.txt", "data/packs/keep.bin", "sim/save-levels/BASE", "pipeline/longhaul.json", "checks/x.mjs"]:
                self.assertTrue((root / p).exists(), p)

    def test_freeze_sim_links_every_other_folder_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tree(root)
            cache = simbin.sim_cache_dir(root)
            top, sim = simbin.freeze_sim(root)
            try:
                self.assertEqual(top.parent, cache)
                self.assertNotIn(root.resolve(), top.resolve().parents)  # outside root and data/ (no junction loop)
                self.assertEqual(sorted(p.name for p in top.iterdir() if not p.name.startswith(".")),
                                 ["app", "checks", "data", "pipeline", "sim"])
                self.assertFalse((sim / "target").exists())
                self.assertEqual([p.name for p in top.iterdir() if simbin._is_link(p)], ["app", "checks", "data", "pipeline"])
                self.assertTrue((top / "app" / "node_modules" / "keep.txt").exists())
                (root / "tools").mkdir()  # a folder added after the freeze is no matter to the drop
            finally:
                simbin.drop_frozen_sim(top)
            try:
                self.assertTrue(top.exists())  # T-6175: cached for reuse after the lease is released
                simbin.drop_linked(top)
                self.assertFalse(top.exists())
                for p in ["app/node_modules/keep.txt", "app/vite.config.ts", "data/packs/keep.bin", "checks/x.mjs", "sim/Cargo.toml"]:
                    self.assertTrue((root / p).exists(), p)
            finally:
                simbin.drop_linked(cache)

    def test_unresolved_import_stops_the_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = world_run.Run({"jobs": 1, "root": tmp})
            log = Path(tmp) / "region1.vite.log"
            log.write_text('Failed to resolve import "old" from "x"\n', encoding="utf-8")
            run.vite_log = (str(log), log.stat().st_size)
            self.assertIsNone(run.vite_error())
            with log.open("a", encoding="utf-8") as f:
                f.write('\x1b[31mPre-transform error: Failed to resolve import "a.json" from "b.ts".\x1b[39m\n')
            step = mock.Mock()
            step.wait.side_effect = subprocess.TimeoutExpired("pack_gate", 2)
            with mock.patch.object(world_run.subprocess, "Popen", return_value=step), mock.patch.object(run, "kill") as kill:
                ok, _, why = run.step("pack_gate", [], Path(tmp) / "gate.log", abort=run.vite_error)
            kill.assert_called_once_with(step)
            self.assertFalse(ok)
            self.assertEqual(why, 'Failed to resolve import "a.json" from "b.ts".')

    def test_step_hour_alarm_sends_once_over_many_polls(self):
        """T-6037: a step whose clock passes STEP_ALARM_S messages once across many wait polls."""
        sys.path.insert(0, str(TW / "tools"))
        import inbox
        import twpaths
        with tempfile.TemporaryDirectory() as tmp:
            run = world_run.Run({"jobs": 1, "root": tmp})
            run.scratch = False
            step = mock.Mock()
            # 5 timeouts then exit 0; clock crosses 3600 s on poll 3 and stays above on polls 4-5
            step.wait.side_effect = [
                subprocess.TimeoutExpired("intercity", 30),
                subprocess.TimeoutExpired("intercity", 30),
                subprocess.TimeoutExpired("intercity", 30),
                subprocess.TimeoutExpired("intercity", 30),
                subprocess.TimeoutExpired("intercity", 30),
                0,
            ]
            # time.time() calls in Run.step: t0, still, 5x now in loop, secs at end
            times = iter([1000.0, 1000.0, 2000.0, 3500.0, 4600.0, 5000.0, 5500.0, 5600.0])
            sent = []
            log = Path(tmp) / "intercity.log"
            with mock.patch.object(twpaths, "is_main", return_value=True), \
                    mock.patch.object(world_run.subprocess, "Popen", return_value=step), \
                    mock.patch.object(world_run.time, "time", side_effect=lambda: next(times)), \
                    mock.patch.object(inbox, "send", side_effect=sent.append):
                ok, _, _ = run.step("intercity", ["--solve", "a,b"], log, quiet=True)
            self.assertTrue(ok)
            self.assertEqual(len(sent), 1)
            self.assertIn("step still running after 60 min: intercity --solve a,b", sent[0])
            self.assertIn(str(log), sent[0])
            self.assertIn("stack dumped into the log at the hour", sent[0])

    def test_step_hour_alarm_tw_fault_s_omits_dump_claim_and_error_leaves_step_alone(self):
        """Review fix 1 + nit: TW_FAULT_S omits the dump claim; a raising inbox/shared never breaks Run.step."""
        import contextlib
        import io
        sys.path.insert(0, str(TW / "tools"))
        import inbox
        import twpaths
        with tempfile.TemporaryDirectory() as tmp:
            run = world_run.Run({"jobs": 1, "root": tmp})
            run.scratch = False
            step = mock.Mock()
            step.wait.side_effect = [subprocess.TimeoutExpired("intercity", 30), 0]
            times = iter([1000.0, 1000.0, 4700.0, 4800.0])
            sent = []
            log = Path(tmp) / "intercity.log"
            with mock.patch.object(twpaths, "is_main", return_value=True), \
                    mock.patch.object(world_run.subprocess, "Popen", return_value=step), \
                    mock.patch.object(world_run.time, "time", side_effect=lambda: next(times)), \
                    mock.patch.object(inbox, "send", side_effect=sent.append):
                ok, _, _ = run.step("intercity", ["--solve", "a"], log, env={"TW_FAULT_S": "60"}, quiet=True)
            self.assertTrue(ok)
            self.assertEqual(len(sent), 1)
            self.assertNotIn("stack dumped into the log at the hour", sent[0])

            # Review fix 1: a raising shared()/inbox import at the hour alarm prints to stderr and leaves the step running
            step2 = mock.Mock()
            step2.wait.side_effect = [subprocess.TimeoutExpired("intercity", 30), 0]
            times2 = iter([1000.0, 1000.0, 4700.0, 4800.0])
            err_io = io.StringIO()
            with mock.patch.object(world_run, "shared", side_effect=ImportError("no inbox")), \
                    mock.patch.object(world_run.subprocess, "Popen", return_value=step2), \
                    mock.patch.object(world_run.time, "time", side_effect=lambda: next(times2)), \
                    contextlib.redirect_stderr(err_io):
                ok2, _, _ = run.step("intercity", ["--solve", "a"], log, quiet=True)
            self.assertTrue(ok2)
            self.assertIn("world_run.tell failed", err_io.getvalue())


if __name__ == "__main__":
    unittest.main()
