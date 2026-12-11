"""T-6175: content-keyed frozen sim/ cache and cached everyday rates test build.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_simbin_cache.py
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import simbin  # noqa: E402
import world_run  # noqa: E402


def make_sim_tree(root):
    (root / "app" / "src" / "game").mkdir(parents=True)
    (root / "app" / "src" / "game" / "countryIncome.json").write_text('{"US": 1}\n', encoding="utf-8")
    (root / "data" / "packs").mkdir(parents=True)
    (root / "data" / "packs" / "keep.bin").write_text("pack", encoding="utf-8")
    (root / "pipeline").mkdir()
    (root / "pipeline" / "longhaul.json").write_text('{"v": 1}\n', encoding="utf-8")
    (root / "sim" / "src").mkdir(parents=True)
    (root / "sim" / "Cargo.toml").write_text('[package]\nname = "sim"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "sim" / "src" / "lib.rs").write_text(
        'const INC: &str = include_str!("../../app/src/game/countryIncome.json");\npub fn x() -> u32 { 1 }\n',
        encoding="utf-8",
    )


REAL_RUN = simbin.subprocess.run


def fake_cargo_runner(builds, suffix=".exe" if os.name == "nt" else ""):
    def _run(cmd, env=None, stdout=None, stderr=None, **kw):
        if cmd[0] != "cargo":
            return REAL_RUN(cmd, env=env, stdout=stdout, stderr=stderr, **kw)
        target = Path(env["CARGO_TARGET_DIR"])
        builds.append((cmd, str(target)))
        out = target / "release" / "deps" / f"sim-test-{len(builds)}{suffix}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"binary-{len(builds)}".encode())
        msg = json.dumps({"reason": "compiler-artifact", "executable": str(out), "profile": {"test": True}})
        res = mock.Mock(returncode=0, stdout=msg + "\n", stderr="")
        return res
    return _run


def _clean_cache(root):
    cache = simbin.sim_cache_dir(root)
    if cache.is_dir():
        for d in list(cache.iterdir()):
            if d.is_dir():
                simbin.drop_linked(d)
        simbin.drop_linked(cache)


class SimbinCacheTests(unittest.TestCase):
    def test_same_sim_builds_once_and_change_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_sim_tree(root)
            self.addCleanup(_clean_cache, root)
            builds = []
            with mock.patch.object(simbin.shutil, "which", return_value="cargo"), \
                    mock.patch.object(simbin.subprocess, "run", side_effect=fake_cargo_runner(builds)):
                top1, sim1 = simbin.freeze_sim(root)
                try:
                    self.assertNotIn(root.resolve(), top1.resolve().parents)  # outside root and data/
                    exe1, built1 = simbin.build_everyday(root, sim=sim1, target=top1 / "target", jobs=2)
                finally:
                    simbin.drop_frozen_sim(top1)

                top2, sim2 = simbin.freeze_sim(root)
                try:
                    exe2, built2 = simbin.build_everyday(root, sim=sim2, target=top2 / "target", jobs=2)
                finally:
                    simbin.drop_frozen_sim(top2)

                self.assertEqual(top1, top2)
                self.assertTrue(built1)
                self.assertFalse(built2)
                self.assertEqual(exe1, exe2)
                self.assertEqual(len(builds), 1)

                # Changing a file in sim/ produces a new key and builds again
                (root / "sim" / "src" / "lib.rs").write_text(
                    'const INC: &str = include_str!("../../app/src/game/countryIncome.json");\npub fn x() -> u32 { 2 }\n',
                    encoding="utf-8",
                )
                top3, sim3 = simbin.freeze_sim(root)
                try:
                    exe3, built3 = simbin.build_everyday(root, sim=sim3, target=top3 / "target", jobs=2)
                finally:
                    simbin.drop_frozen_sim(top3)

                self.assertNotEqual(top3, top1)
                self.assertTrue(built3)
                self.assertNotEqual(exe3, exe1)
                self.assertEqual(len(builds), 2)

                # Changing an external include_str! file also invalidates the hash and rebuilds
                (root / "app" / "src" / "game" / "countryIncome.json").write_text('{"US": 2}\n', encoding="utf-8")
                top4, sim4 = simbin.freeze_sim(root)
                try:
                    exe4, built4 = simbin.build_everyday(root, sim=sim4, target=top4 / "target", jobs=2)
                finally:
                    simbin.drop_frozen_sim(top4)

                self.assertNotEqual(top4, top3)
                self.assertTrue(built4)
                self.assertEqual(len(builds), 3)

    def test_prunes_old_unused_keys_but_keeps_live_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_sim_tree(root)
            self.addCleanup(_clean_cache, root)
            lib = root / "sim" / "src" / "lib.rs"

            # Version 0 stays leased (simulates a long-running job on an older sim/)
            lib.write_text("pub fn v() -> u32 { 0 }\n", encoding="utf-8")
            top0, _ = simbin.freeze_sim(root, keep_old=1)
            try:
                tops = [top0]
                for v in (1, 2, 3):
                    time.sleep(0.02)  # distinct mtimes on .ready
                    lib.write_text(f"pub fn v() -> u32 {{ {v} }}\n", encoding="utf-8")
                    t, _ = simbin.freeze_sim(root, keep_old=1)
                    simbin.drop_frozen_sim(t)
                    tops.append(t)

                # Current (v3) and 1 old (v2) are kept; v1 is pruned; v0 is still leased so NOT pruned
                self.assertTrue(tops[0].exists())
                self.assertFalse(tops[1].exists())
                self.assertTrue(tops[2].exists())
                self.assertTrue(tops[3].exists())
            finally:
                simbin.drop_frozen_sim(top0)

            # Once v0's lease is released, the next freeze prunes v0 safely without touching root's files
            time.sleep(0.02)
            lib.write_text("pub fn v() -> u32 { 4 }\n", encoding="utf-8")
            top4, _ = simbin.freeze_sim(root, keep_old=1)
            simbin.drop_frozen_sim(top4)
            self.assertFalse(top0.exists())
            self.assertTrue((root / "data" / "packs" / "keep.bin").exists())
            self.assertTrue((root / "pipeline" / "longhaul.json").exists())

    def test_world_run_build_everyday_reuses_cache_and_reports_compile_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_sim_tree(root)
            self.addCleanup(_clean_cache, root)
            builds = []
            with mock.patch.object(simbin.shutil, "which", return_value="cargo"), \
                    mock.patch.object(simbin.subprocess, "run", side_effect=fake_cargo_runner(builds)):
                r1 = world_run.Run({"jobs": 2, "root": str(root)})
                r1.scratch = False
                r1.freeze_sim()
                try:
                    exe1 = r1.build_everyday()
                finally:
                    r1.drop_frozen_sim()

                r2 = world_run.Run({"jobs": 2, "root": str(root)})
                r2.scratch = False
                r2.freeze_sim()
                try:
                    exe2 = r2.build_everyday()
                finally:
                    r2.drop_frozen_sim()

                self.assertEqual(exe1, exe2)
                self.assertTrue(exe1.is_file())
                self.assertEqual(len(builds), 1)

            # A compile error still raises RunFault
            (root / "sim" / "src" / "lib.rs").write_text("pub fn broken() {\n", encoding="utf-8")

            def fail_cargo(cmd, stderr=None, **kw):
                if cmd[0] != "cargo":
                    return REAL_RUN(cmd, stderr=stderr, **kw)
                if stderr is not None and hasattr(stderr, "write"):
                    stderr.write("error[E0425]: cannot find value `x` in this scope\n")
                return mock.Mock(returncode=1, stdout="", stderr="")

            with mock.patch.object(simbin.shutil, "which", return_value="cargo"), \
                    mock.patch.object(simbin.subprocess, "run", side_effect=fail_cargo):
                r3 = world_run.Run({"jobs": 2, "root": str(root)})
                r3.scratch = False
                r3.freeze_sim()
                try:
                    with self.assertRaises(world_run.RunFault):
                        r3.build_everyday()
                finally:
                    r3.drop_frozen_sim()

    def test_concurrent_build_everyday_compiles_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_sim_tree(root)
            self.addCleanup(_clean_cache, root)
            builds = []
            entered = threading.Event()
            release = threading.Event()
            base_runner = fake_cargo_runner(builds)

            def slow_cargo(cmd, **kw):
                if cmd[0] == "cargo":
                    entered.set()
                    release.wait(timeout=5)
                return base_runner(cmd, **kw)

            results = []
            with mock.patch.object(simbin.shutil, "which", return_value="cargo"), \
                    mock.patch.object(simbin.subprocess, "run", side_effect=slow_cargo):
                top, sim = simbin.freeze_sim(root)
                try:
                    t1 = threading.Thread(target=lambda: results.append(simbin.build_everyday(root, sim=sim, target=top / "target")))
                    t2 = threading.Thread(target=lambda: results.append(simbin.build_everyday(root, sim=sim, target=top / "target")))
                    t1.start()
                    self.assertTrue(entered.wait(timeout=5))
                    t2.start()
                    time.sleep(0.05)
                    release.set()
                    t1.join(timeout=5)
                    t2.join(timeout=5)
                finally:
                    simbin.drop_frozen_sim(top)

            self.assertEqual(len(builds), 1)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0][0], results[1][0])
            self.assertEqual(sorted(r[1] for r in results), [False, True])

    def test_freeze_hashes_staged_copy_and_live_compile_change_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_sim_tree(root)
            self.addCleanup(_clean_cache, root)
            lib = root / "sim" / "src" / "lib.rs"
            orig_copytree = simbin.shutil.copytree

            mutated = False

            def copy_then_mutate_live(*args, **kw):
                nonlocal mutated
                res = orig_copytree(*args, **kw)
                if not mutated and Path(args[0]) == root / "sim":
                    mutated = True
                    lib.write_text("pub fn mutated_after_copy() -> u32 { 99 }\n", encoding="utf-8")
                return res

            with mock.patch.object(simbin.shutil, "copytree", side_effect=copy_then_mutate_live):
                top, sim = simbin.freeze_sim(root)
            try:
                # Key must match the copied staged sim/, never the mutated live sim/
                self.assertEqual(top.name, simbin.sim_hash(sim))
                self.assertNotEqual(top.name, simbin.sim_hash(root / "sim"))
            finally:
                simbin.drop_frozen_sim(top)

            # Live-tree build_everyday whose sim/ mutates mid-compile must not cache under the stale key
            builds = []
            base_runner = fake_cargo_runner(builds)

            def mutate_mid_cargo(cmd, **kw):
                res = base_runner(cmd, **kw)
                if cmd[0] == "cargo" and len(builds) == 1:
                    lib.write_text("pub fn mutated_mid_compile() -> u32 { 100 }\n", encoding="utf-8")
                return res

            target = root / "data" / "work" / "target"
            stale_key = simbin.sim_hash(root / "sim")
            with mock.patch.object(simbin.shutil, "which", return_value="cargo"), \
                    mock.patch.object(simbin.subprocess, "run", side_effect=mutate_mid_cargo):
                exe1, built1 = simbin.build_everyday(root, sim=root / "sim", target=target)
                self.assertTrue(built1)
                self.assertTrue(exe1.is_file())
                suffix = ".exe" if os.name == "nt" else ""
                self.assertFalse((target / f"tw-everyday-{stale_key}{suffix}").exists())
                # Next build on the now-settled live tree caches cleanly
                exe2, built2 = simbin.build_everyday(root, sim=root / "sim", target=target)
                exe3, built3 = simbin.build_everyday(root, sim=root / "sim", target=target)
                self.assertTrue(built2)
                self.assertFalse(built3)
                self.assertEqual(exe2, exe3)
                self.assertEqual(len(builds), 2)


if __name__ == "__main__":
    unittest.main()
