"""T-5934: shared pipeline files are written staged, then swapped by shared_lock.replace_atomic (T-6185)."""
import builtins
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

PIPE = Path(__file__).resolve().parent
TOOLS_COUNTRY = PIPE.parent / "tools" / "country"
for p in (PIPE, TOOLS_COUNTRY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import market_drives as MD  # noqa: E402
import restore as RESTORE  # noqa: E402
import shared_lock  # noqa: E402
import world_plan as WP  # noqa: E402


def _crash_on_part_write(name_prefix, msg):
    """Return an open() wrapper that writes partial data to a matching side file, then raises."""
    real_open = builtins.open

    def wrapped(file, mode="r", *args, **kwargs):
        p = Path(file)
        if "w" in mode and p.name.startswith(name_prefix):
            f = real_open(file, mode, *args, **kwargs)
            f.write(b"HALF" if "b" in mode else "HALF")
            f.close()
            raise RuntimeError(msg)
        return real_open(file, mode, *args, **kwargs)

    return wrapped


class SharedLockAtomic(unittest.TestCase):
    def test_write_atomic_text_and_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "a.json"
            shared_lock.write_atomic(p, '{"v": 1}\n')
            self.assertEqual(p.read_text(encoding="utf-8"), '{"v": 1}\n')
            b = Path(d) / "a.bin"
            shared_lock.write_atomic(b, b"\x00\x01\x02")
            self.assertEqual(b.read_bytes(), b"\x00\x01\x02")
            self.assertEqual(list(Path(d).rglob("*.part*")), [])

    def test_mid_write_failure_keeps_old_file_and_cleans_part(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.bin"
            p.write_bytes(b"ORIGINAL")
            with self.assertRaises(RuntimeError):
                with shared_lock.staged(p) as part:
                    part.write_bytes(b"HALF")
                    raise RuntimeError("killed mid-write")
            self.assertEqual(p.read_bytes(), b"ORIGINAL")
            self.assertEqual(list(Path(d).glob("*.part*")), [])

    def test_replace_failure_keeps_old_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.json"
            p.write_text('{"ok": true}', encoding="utf-8")
            with mock.patch("shared_lock._swap", side_effect=OSError("swap killed")):
                with self.assertRaises(OSError):
                    shared_lock.write_atomic(p, '{"ok": false}')
            self.assertEqual(p.read_text(encoding="utf-8"), '{"ok": true}')
            self.assertEqual(list(Path(d).glob("*.part*")), [])

    def test_write_atomic_succeeds_after_two_refused_replaces(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.json"
            p.write_bytes(b'{"v": 1}\n')
            real_swap = shared_lock._swap
            calls = [0]

            def flaky_swap(part, path):
                calls[0] += 1
                if calls[0] <= 2:
                    raise PermissionError(13, "Permission denied", str(path))
                return real_swap(part, path)

            with mock.patch.object(shared_lock, "_swap", side_effect=flaky_swap), \
                    mock.patch.object(shared_lock.time, "sleep") as sleep:
                shared_lock.write_atomic(p, b'{"v": 2}\n')
            self.assertEqual(calls[0], 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(p.read_bytes(), b'{"v": 2}\n')
            self.assertEqual(list(Path(d).glob("*.part*")), [])

    @unittest.skipUnless(os.name == "nt" and shutil.which("node"), "the Windows swap, against a Node reader")
    def test_swap_past_a_reader_that_holds_the_file(self):
        """T-6185's invariant: a reader holding the file open (as a dev server streaming a pack does) never refuses
        the swap, and keeps reading the old bytes; os.replace alone is refused here."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "market-drives.bin"
            p.write_bytes(b"OLD")
            hold = ("const fs = require('fs'); const fd = fs.openSync(process.argv[1], 'r'); console.log('open');"
                    "process.stdin.on('data', () => {}); process.stdin.on('end', () => {"
                    " const b = Buffer.alloc(3); fs.readSync(fd, b, 0, 3, 0); console.log(b.toString()); fs.closeSync(fd); });")
            reader = subprocess.Popen(["node", "-e", hold, str(p)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                self.assertEqual(reader.stdout.readline().strip(), "open")
                part = Path(d) / "new.part"
                part.write_bytes(b"NEW")
                with mock.patch.object(shared_lock.time, "sleep", side_effect=AssertionError("the swap waited")):
                    shared_lock.replace_atomic(part, p)
                self.assertEqual(p.read_bytes(), b"NEW")
            finally:
                out, _ = reader.communicate(timeout=30)
            self.assertEqual(out.strip(), "OLD")

    def test_folders_go_to_fresh_names_only(self):
        with tempfile.TemporaryDirectory() as d:
            part, dest = Path(d) / "packs.part", Path(d) / "packs"
            (part / "sub").mkdir(parents=True)
            (part / "sub" / "a.bin").write_bytes(b"x")
            with self.assertRaises(IsADirectoryError):
                shared_lock.replace_atomic(part, dest)
            shared_lock.publish_dir(part, dest)
            self.assertEqual((dest / "sub" / "a.bin").read_bytes(), b"x")
            (Path(d) / "again").mkdir()
            with self.assertRaises(FileExistsError):
                shared_lock.publish_dir(Path(d) / "again", dest)

    def test_staged_sweeps_dead_pid_orphans_and_keeps_live_ones(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "slope60.npy"
            dead = Path(d) / "slope60.npy.999999.1.part.npy"
            live = Path(d) / "slope60.npy.888888.1.part.npy"
            mine = Path(d) / f"slope60.npy.{os.getpid()}.1.part.npy"
            for f in (dead, live, mine):
                f.write_bytes(b"orphan")
            with mock.patch.object(shared_lock, "pid_alive", side_effect=lambda pid: pid == 888888):
                with shared_lock.staged(p, suffix=".npy") as part:
                    self.assertFalse(dead.exists())
                    self.assertTrue(live.exists())
                    self.assertTrue(mine.exists())
                    part.write_bytes(b"fresh")
            self.assertEqual(p.read_bytes(), b"fresh")
            self.assertFalse(dead.exists())
            self.assertTrue(live.exists())
            self.assertTrue(mine.exists())

    def test_read_bytes_retries_permission_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mza.boundary.geojson"
            p.write_bytes(b'{"type": "FeatureCollection"}')
            real_open = builtins.open
            calls = [0]

            def flaky_open(file, mode="r", *args, **kwargs):
                calls[0] += 1
                if calls[0] <= 3:
                    raise PermissionError(13, "Permission denied", str(file))
                return real_open(file, mode, *args, **kwargs)

            with mock.patch.object(builtins, "open", side_effect=flaky_open), \
                    mock.patch.object(shared_lock.time, "sleep") as sleep:
                self.assertEqual(shared_lock.read_bytes(p), b'{"type": "FeatureCollection"}')
                self.assertEqual(calls[0], 4)
                self.assertEqual(sleep.call_count, 3)

            calls[0] = 0
            with mock.patch.object(builtins, "open", side_effect=flaky_open), \
                    mock.patch.object(shared_lock.time, "sleep") as sleep:
                self.assertEqual(shared_lock.read_json(p), {"type": "FeatureCollection"})
                self.assertEqual(calls[0], 4)
                self.assertEqual(sleep.call_count, 3)

            with mock.patch.object(builtins, "open", side_effect=PermissionError(13, "stuck")), \
                    mock.patch.object(shared_lock.time, "sleep") as sleep:
                with self.assertRaises(PermissionError):
                    shared_lock.read_bytes(p)
                self.assertEqual(sleep.call_count, 39)


class MarketDrivesAtomic(unittest.TestCase):
    def test_ferry_cells_staged_and_survives_mid_write_crash(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            src = work / "f.tsv"
            src.write_text(MD.FERRIES_HEAD + '\nway/1\t"yes"\t\t\t\tLINESTRING(0 0,0 0.1)\n', encoding="utf-8")
            out_path = work / "car_ferries.npy"
            # Seed an older valid file and bump source mtime so ferry_cells rebuilds it.
            old_arr = np.array([10, 20, 30], dtype=np.int64)
            np.save(out_path, old_arr)
            os.utime(out_path, (1000, 1000))

            def crash_save(f, arr):
                f.write(b"TRUNCATED")
                raise RuntimeError("killed mid-save")

            with mock.patch.object(MD, "FERRIES_SRC", src), mock.patch.object(MD, "fetch_ferries"):
                with mock.patch.object(MD.np, "save", side_effect=crash_save):
                    with self.assertRaises(RuntimeError):
                        MD.ferry_cells(work)
                # Old file survived whole and no .part file left behind.
                np.testing.assert_array_equal(np.load(out_path), old_arr)
                self.assertEqual(list(work.glob("*.part*")), [])

                # Normal write produces a valid .npy file (not .part.npy).
                MD.ferry_cells(work)
                loaded = np.load(out_path)
                self.assertGreater(len(loaded), 0)
                self.assertEqual(list(work.glob("*.part*")), [])

    def test_water_and_grip_staged_and_corrupt_source_cache_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            rows = {
                "a": {"lon": 0.0, "lat": 0.0, "road": 1, "country": "ES", "place": "a"},
                "b": {"lon": 0.1, "lat": 0.0, "road": 1, "country": "ES", "place": "b"},
            }
            (work / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
            ferries = work / "car_ferries.npy"
            np.save(ferries, np.zeros(0, np.int64))
            cdir = work / "sources"
            cdir.mkdir()
            # Corrupt truncated cache file (like a prior crash mid-write) must not crash build().
            (cdir / "a.json").write_text('{"recipe": "v10', encoding="utf-8")
            # Existing valid cache for b that must survive if a mid-write crash happens while rewriting b.
            old_b = json.dumps({"recipe": "old", "lon": 0.1, "lat": 0.0, "res": {}})
            (cdir / "b.json").write_text(old_b, encoding="utf-8")

            a = SimpleNamespace(work=str(work), rows=str(work / "rows.json"), jobs=1, packs=str(work),
                                out=str(work / "out.bin"), grip=str(work), zone_q=MD.ZONE_Q_MIN)

            # 1) Crash mid-write of water_burnt_sea.npy leaves no partial file behind.
            def crash_save(f, arr):
                f.write(b"HALF")
                raise RuntimeError("water killed")

            with mock.patch.object(MD, "make_slope"), mock.patch.object(MD, "zone_centres", return_value={}), \
                    mock.patch.object(MD, "ferry_cells", return_value=ferries), \
                    mock.patch.object(MD, "read_water", return_value=np.zeros((2, 2), bool)), \
                    mock.patch.object(MD, "burn_sea", return_value=0), \
                    mock.patch.object(MD, "burn_links", return_value=0), \
                    mock.patch.object(MD.np, "save", side_effect=crash_save):
                with self.assertRaises(RuntimeError):
                    MD.build(a)
            self.assertFalse((work / MD.WATER_FILE).exists())
            self.assertEqual(list(work.glob("*.part*")), [])

            # 2) Crash mid-write of grip4.npz leaves no partial file behind (after water succeeds).
            def crash_savez(f, **kw):
                f.write(b"HALF")
                raise RuntimeError("grip killed")

            grip_arr = np.zeros((2, 2), np.float32)
            with mock.patch.object(MD, "make_slope"), mock.patch.object(MD, "zone_centres", return_value={}), \
                    mock.patch.object(MD, "ferry_cells", return_value=ferries), \
                    mock.patch.object(MD, "read_water", return_value=np.zeros((2, 2), bool)), \
                    mock.patch.object(MD, "burn_sea", return_value=0), \
                    mock.patch.object(MD, "burn_links", return_value=0), \
                    mock.patch.object(MD, "read_grip", return_value=(grip_arr, grip_arr, grip_arr)), \
                    mock.patch.object(MD.np, "savez", side_effect=crash_savez):
                with self.assertRaises(RuntimeError):
                    MD.build(a)
            self.assertTrue((work / MD.WATER_FILE).exists())
            np.testing.assert_array_equal(np.load(work / MD.WATER_FILE), np.zeros((2, 2), bool))
            self.assertFalse((work / "grip4.npz").exists())

            # 3) Crash mid-write of sources/b.json keeps old_b intact; corrupt a.json was ignored without raising.
            class FakeFuture:
                def __init__(self, val):
                    self._val = val

                def result(self):
                    return self._val

            class FakePool:
                def __init__(self, *_, **__):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def submit(self, fn, job):
                    return FakeFuture(({"b": {"a": [10.0, 10.0, 0.0, 0, "", []]}}, job[1], 1, (2, 2), 0.1))

            with mock.patch.object(MD, "make_slope"), mock.patch.object(MD, "zone_centres", return_value={}), \
                    mock.patch.object(MD, "ferry_cells", return_value=ferries), \
                    mock.patch.object(MD, "read_grip", return_value=(grip_arr, grip_arr, grip_arr)), \
                    mock.patch.object(MD, "ProcessPoolExecutor", FakePool), \
                    mock.patch.object(MD, "as_completed", lambda fs: fs), \
                    mock.patch.object(builtins, "open", _crash_on_part_write("b.json.", "b killed")), \
                    mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TW_STEP_LOG", None)
                with self.assertRaises(RuntimeError):
                    MD.build(a)
            # grip4.npz was written cleanly and is readable.
            with np.load(work / "grip4.npz") as z:
                self.assertEqual(sorted(z.files), ["total", "tp1", "tp2"])
            # Old b.json survived the mid-write kill.
            self.assertEqual((cdir / "b.json").read_text(encoding="utf-8"), old_b)
            self.assertEqual(list(cdir.glob("*.part*")), [])

    def test_zone_centres_ignores_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            (work / "zones.json").write_text("{corrupt", encoding="utf-8")
            res = MD.zone_centres({}, work, work, 1)
            self.assertEqual(res, {})

    def test_make_slope_memmap_cleans_on_crash_and_sweeps_orphan(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            orphan = work / "slope60.npy.999999.1.part.npy"
            orphan.write_bytes(b"dead-slope")
            # Tiny 1 cell/deg grid (180x360) so open_memmap is instant.
            per, h, w = 1, 180, 360
            water = np.ones((h, w), dtype=bool)
            water[90:95, 180:185] = False  # one 5-degree land block (bc=36, br=18)

            class FakeFuture:
                def __init__(self, val=None, err=None):
                    self._val, self._err = val, err

                def result(self):
                    if self._err:
                        raise self._err
                    return self._val

            class CrashPool:
                def __init__(self, *_, **__):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def submit(self, fn, arg):
                    return FakeFuture(err=RuntimeError("slope killed"))

            class OkPool(CrashPool):
                def submit(self, fn, arg):
                    bc, br, sb = arg
                    return FakeFuture(val=(bc, br, np.full((sb * per, sb * per), 7, dtype=np.uint8)))

            with mock.patch.object(MD, "PER", per), mock.patch.object(MD, "H", h), mock.patch.object(MD, "W", w), \
                    mock.patch.object(MD, "read_water", return_value=water), \
                    mock.patch.object(MD, "as_completed", lambda fs: fs), \
                    mock.patch.object(shared_lock, "pid_alive", return_value=False):
                # 1) Crash mid-slope closes memmap cleanly (no PermissionError on Windows), removes .part.npy, sweeps orphan.
                with mock.patch.object(MD, "ProcessPoolExecutor", CrashPool):
                    with self.assertRaisesRegex(RuntimeError, "slope killed"):
                        MD.make_slope(work, 1)
                self.assertFalse(orphan.exists())
                self.assertFalse((work / "slope60.npy").exists())
                self.assertEqual(list(work.glob("*.part*")), [])

                # 2) Clean run swaps in a valid slope60.npy.
                with mock.patch.object(MD, "ProcessPoolExecutor", OkPool):
                    out = MD.make_slope(work, 1)
                self.assertEqual(out, work / "slope60.npy")
                arr = np.load(out)
                self.assertEqual(arr.shape, (h, w))
                self.assertEqual(int(arr[92, 182]), 7)
                self.assertEqual(list(work.glob("*.part*")), [])


class WorldPlanAtomic(unittest.TestCase):
    def test_state_pkl_survives_mid_write_crash(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            cache = work / "state.pkl"
            old_bytes = pickle.dumps({"version": "old"})
            cache.write_bytes(old_bytes)

            fake_state = {"version": "new", "packs": {}, "sources": {}, "pop": object()}
            with mock.patch.object(WP.plan_sources, "STATE", cache), \
                    mock.patch.object(WP, "build", return_value=fake_state), \
                    mock.patch.object(WP, "unresolved", return_value={}), \
                    mock.patch.object(builtins, "open", _crash_on_part_write("state.pkl.", "state killed")):
                with self.assertRaises(RuntimeError):
                    WP.main(["--fresh"])
            self.assertEqual(cache.read_bytes(), old_bytes)
            self.assertEqual(list(work.glob("*.part*")), [])

            # Normal write replaces state.pkl atomically without "pop".
            with mock.patch.object(WP.plan_sources, "STATE", cache), \
                    mock.patch.object(WP, "build", return_value=fake_state), \
                    mock.patch.object(WP, "unresolved", return_value={}), \
                    mock.patch.object(WP, "plan", side_effect=RuntimeError("stop after state")):
                with self.assertRaisesRegex(RuntimeError, "stop after state"):
                    WP.main(["--fresh"])
            self.assertEqual(pickle.loads(cache.read_bytes()), {"version": "new", "packs": {}, "sources": {}})

    def test_write_plan_survives_mid_write_crash(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            out_path = work / "world_plan.json"
            old_plan = '{"metros": [], "dropped": []}\n'
            out_path.write_text(old_plan, encoding="utf-8")

            st = {"packs": {}, "sources": {}}
            with mock.patch.object(WP, "OUT", out_path), \
                    mock.patch.object(builtins, "open", _crash_on_part_write("world_plan.json.", "plan killed")):
                with self.assertRaises(RuntimeError):
                    WP.write(st, [], [])
            self.assertEqual(out_path.read_text(encoding="utf-8"), old_plan)
            self.assertEqual(list(work.glob("*.part*")), [])


class RestoreAtomic(unittest.TestCase):
    def test_restore_survives_mid_copy_crash_and_swaps_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            tw = Path(d)
            reg_rel = Path("app") / "src" / "game" / "registry.json"
            backup_dir = tw / "data" / "work" / "pre-T999" / "pre"
            (backup_dir / reg_rel).parent.mkdir(parents=True, exist_ok=True)
            (backup_dir / reg_rel).write_text('{"cities": ["restored"]}\n', encoding="utf-8")
            live = tw / reg_rel
            live.parent.mkdir(parents=True, exist_ok=True)
            live.write_text('{"cities": ["live"]}\n', encoding="utf-8")

            def crash_copy(src, dst):
                Path(dst).write_text('{"cities": ["HALF', encoding="utf-8")
                raise OSError("copy killed")

            with mock.patch.object(RESTORE.shutil, "copy2", side_effect=crash_copy), \
                    mock.patch.object(sys, "argv", ["restore.py", "T999", "pre", "--go", "--tw", str(tw)]):
                with self.assertRaises(OSError):
                    RESTORE.main()
            self.assertEqual(live.read_text(encoding="utf-8"), '{"cities": ["live"]}\n')
            self.assertEqual(list(live.parent.glob("*.part*")), [])

            with mock.patch.object(sys, "argv", ["restore.py", "T999", "pre", "--go", "--tw", str(tw)]):
                RESTORE.main()
            self.assertEqual(live.read_text(encoding="utf-8"), '{"cities": ["restored"]}\n')
            self.assertEqual(list(live.parent.glob("*.part*")), [])


if __name__ == "__main__":
    unittest.main()
