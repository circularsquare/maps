"""T-6175: content-keyed frozen sim/ cache and binary input keys.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_simbin_cache.py
"""
import json
import os
import sys
import tempfile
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


def _clean_cache(root):
    cache = simbin.sim_cache_dir(root)
    if cache.is_dir():
        for d in list(cache.iterdir()):
            if d.is_dir():
                simbin.drop_linked(d)
        simbin.drop_linked(cache)


class SimbinCacheTests(unittest.TestCase):
    def test_freeze_reuses_only_identical_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_sim_tree(root)
            self.addCleanup(_clean_cache, root)

            def freeze():
                with simbin.frozen_sim(root) as sim:
                    return sim

            first = freeze()
            self.assertNotIn(root.resolve(), first.resolve().parents)
            self.assertEqual(first, freeze())
            (root / "app/src/game/countryIncome.json").write_text("{}")
            second = freeze()
            self.assertNotEqual(first, second)
            (root / "sim/src/lib.rs").write_text("")
            self.assertNotEqual(second, freeze())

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

    def test_freeze_hashes_staged_copy(self):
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


class BuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="sim build ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_sim_tree(self.root)
        self.addCleanup(_clean_cache, self.root)
        self.sim = self.root / "sim"
        self.src = self.sim / "src"
        (self.sim / "Cargo.toml").write_text(
            '[package]\nname = "sim"\nversion = "0.1.0"\nedition = "2021"\n'
            '[features]\ndefault = ["track-api"]\ndemand = []\ntrack-api = []\n[lib]\ncrate-type = ["cdylib", "rlib"]\n')
        (self.sim / "Cargo.lock").write_bytes(
            b'# This file is automatically @generated by Cargo.\n# It is not intended for manual editing.\n'
            b'version = 4\n\n[[package]]\nname = "sim"\nversion = "0.1.0"\n')
        (self.sim / "build.rs").write_text(
            'fn main() { println!("cargo:rerun-if-env-changed=VALUE");\n'
            'println!("cargo:rustc-env=RATE={}", std::env::var("VALUE").unwrap());\n'
            'println!("cargo:rerun-if-env-changed=LABEL");\n'
            'println!("cargo:rustc-env=LABEL={}", std::env::var("LABEL").unwrap()); }\n')
        (self.src / "lib.rs").write_text('mod trip; mod shared; #[cfg(feature="track-api")] mod track;\n'
                                         'pub fn rate() -> u32 { trip::rate() + env!("RATE").parse::<u32>().unwrap() }\n')
        (self.src / "trip.rs").write_text('pub fn rate() -> u32 { crate::shared::N }\n')
        for name in ("shared", "track"):
            (self.src / f"{name}.rs").write_text("pub const N: u32 = 1;\n")
        (self.src / "bin").mkdir()
        (self.src / "bin/trip_bands.rs").write_text('fn main() { println!("{} {}", sim::rate(), env!("LABEL")); }\n')
        patch = mock.patch.dict(os.environ, VALUE="1", LABEL="a", CARGO_NET_OFFLINE="true")
        patch.start()
        self.addCleanup(patch.stop)
        for key in ("TW_SIM_DIR", "TW_CARGO_TARGET_DIR"):
            os.environ.pop(key, None)

    def past_fixture(self):
        # On Windows a fixture edit can share the build's clock tick, which gives no key. Backdating it would fool Cargo.
        newest = max(p.stat().st_mtime_ns for p in self.sim.rglob("*") if p.is_file())
        while time.time_ns() <= newest:
            time.sleep(0.001)

    def build(self, features="demand"):
        self.past_fixture()
        return simbin.build(self.root, "trip_bands", jobs=1, log=self.root / "build.log", features=features)[1]

    def test_track_build_uses_separate_target_dir(self):
        self.past_fixture()
        plain_exe, plain_key = simbin.build(self.root, "trip_bands", jobs=1, features="demand")
        track_exe, track_key = simbin.build(self.root, "trip_bands", jobs=1, features="demand,track-api")
        self.assertIsNotNone(plain_key)
        self.assertIsNotNone(track_key)
        self.assertNotEqual(plain_exe.parent, track_exe.parent)
        self.assertIn("track", track_exe.parts)

    def test_key_follows_compiled_modules_and_build_script_value(self):
        first = self.build()
        self.assertIsNotNone(first)
        self.assertEqual(first, self.build())
        track = self.src / "track.rs"
        track.write_text("pub const N: u32 = 2;")
        self.assertEqual(first, self.build())
        (self.src / "shared.rs").write_text("pub const N: u32 = 3;")
        shared = self.build()
        self.assertIsNotNone(shared)
        self.assertNotEqual(first, shared)
        (self.src / "trip.rs").write_text('#[path="track.rs"] mod track; pub fn rate() -> u32 { track::N }')
        trip = self.build()
        self.assertIsNotNone(trip)
        self.assertNotEqual(shared, trip)
        track.write_text("pub const N: u32 = 4;")
        used = self.build()
        self.assertIsNotNone(used)
        self.assertNotEqual(trip, used)
        os.environ["VALUE"] = "2"
        changed = self.build()
        self.assertIsNotNone(changed)
        self.assertNotEqual(used, changed)
        os.environ["LABEL"] = "b"
        labelled = self.build()
        self.assertIsNotNone(labelled)
        self.assertNotEqual(changed, labelled)

    def test_unknown_key_rebuilds_even_after_unknown_key(self):
        import market_zones
        run = simbin.subprocess.run

        def edit(cmd, **kw):
            result = run(cmd, **kw)
            if cmd[1] == "build":
                (self.src / "shared.rs").write_text("pub const N: u32 = 8;")
            return result

        with mock.patch.object(simbin.subprocess, "run", side_effect=edit):
            self.assertIsNone(self.build())
        inputs = self.root / "inputs.json"
        reg = {"cities": [], "market": {"rule": "same"}}
        with mock.patch.object(market_zones, "INPUTS", inputs):
            record = market_zones.plan_rows(reg, {}, None)[2]
            inputs.write_text(json.dumps(dict(record, zones={})))
            self.assertEqual(market_zones.plan_rows(reg, {}, None)[:2], (None, None))

    def test_world_run_builds_frozen_copy_and_faults_on_compile_error(self):
        run = world_run.Run({"jobs": 1, "root": str(self.root)})
        run.logs = self.root / "logs"
        run.scratch = False
        run.freeze_sim()
        try:
            (self.src / "lib.rs").write_text("pub fn broken() {")
            self.assertTrue(run.build_everyday().is_relative_to(run.frozen_sim))
        finally:
            run.drop_frozen_sim()
        run.freeze_sim()
        try:
            with self.assertRaises(world_run.RunFault):
                run.build_everyday()
        finally:
            run.drop_frozen_sim()


if __name__ == "__main__":
    unittest.main()
