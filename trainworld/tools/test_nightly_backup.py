"""Unit tests for tools/ops/nightly_backup.py and handoff.section_backup (T-6160).

Uses real rclone on local temp folders with RCLONE_CONFIG pointed at an empty temp file so
the user's rclone config and Google Drive are never touched.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_nightly_backup.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
PIPELINE = TOOLS.parent / "pipeline"
for _p in (str(TOOLS), str(TOOLS / "ops"), str(PIPELINE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import handoff  # noqa: E402
import nightly_backup  # noqa: E402
import shared_lock  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")


def _rel_files(root):
    if not root.is_dir():
        return set()
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


class NightlyBackupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.root = base / "trainworld"
        self.dest = base / "backup"
        self.remote = base / "drive"
        self.rclone_cfg = base / "empty-rclone.conf"
        self.rclone_cfg.write_text("", encoding="utf-8")
        self.env_patch = mock.patch.dict(os.environ, {"RCLONE_CONFIG": str(self.rclone_cfg)})
        self.env_patch.start()
        self._make_fixture()

    def tearDown(self):
        self.env_patch.stop()
        self.tmp.cleanup()

    def _make_fixture(self):
        fr = self.root / "data/frozen/20261210-040000"
        _write(fr / "packs/nyc.bin", b"NYC-PACK-BYTES")
        _write(fr / "packs/place-index/index.json", "{}")
        _write(fr / "game/registry.json", '{"cities":["nyc"]}')
        _write(fr / "manifest.json", '{"files":{}}')

        _write(self.root / "data/built/res9/nyc.bin", b"RES9-V1")
        _write(self.root / "data/built/pairs/p1.bin", b"PAIRS-V1")
        _write(self.root / "data/built/solve/scratch.bin", b"SCRATCH")

        _write(self.root / "data/work/world_run/made.json", '{"v":1}')
        _write(self.root / "data/work/pre-T1/old.bin", b"ROLLBACK")
        _write(self.root / "data/work/target/debug.rlib", b"RUST")
        _write(self.root / "data/work/zone_outlines_cache/nyc.json", "{}")
        _write(self.root / "data/work/shape_cache/realm_land.pkl", b"PIXELS")
        _write(self.root / "data/work/world_run/locks/packs.lock", "")
        _write(self.root / "data/work/tmp.part", b"PARTIAL")

        _write(self.root / "data/raw/hand_table.csv", "a,b\n1,2\n")
        _write(self.root / "data/raw/osm/planet.pbf", b"BIG-OSM")
        _write(self.root / "data/raw/osmdata/water.shp", b"BIG-WATER")
        _write(self.root / "data/sources/india-aai/table.txt", "AAI")
        _write(self.root / "data/terrain/t1.bin", b"T1")
        _write(self.root / "data/terrain-world-v2/t2.bin", b"T2")

        _write(self.root / "pipeline/world_plan.json", '{"rows":[]}')
        _write(self.root / "pipeline/borders.json", "{}")
        _write(self.root / "pipeline/zones_shipped.json", "[]")
        _write(self.root / "pipeline/unrelated.py", "print(1)\n")

    def test_first_run_scope_and_empty_old(self):
        self.assertEqual(nightly_backup.status_line(self.dest), "backup: no run yet")

        res = nightly_backup.run(self.root, self.dest, str(self.remote), stamp="20261211-040000")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["drive"], "ok")
        self.assertEqual(res["freeze"], "20261210-040000")
        self.assertFalse((self.dest / "old").exists())

        expected_disk = {
            "freeze/packs/nyc.bin",
            "freeze/game/registry.json",
            "freeze/manifest.json",
            "data/built/res9/nyc.bin",
            "data/built/pairs/p1.bin",
            "data/work/world_run/made.json",
            "pipeline/world_plan.json",
            "pipeline/zones_shipped.json",
        }
        self.assertEqual(_rel_files(self.dest / "current"), expected_disk)

        expected_drive = expected_disk | {
            "data/raw/hand_table.csv",
            "data/sources/india-aai/table.txt",
            "data/terrain/t1.bin",
            "data/terrain-world-v2/t2.bin",
        }
        self.assertEqual(_rel_files(self.remote / "current"), expected_drive)
        self.assertIn("Drive ok, moved 0 out", nightly_backup.status_line(self.dest))

    def test_change_delete_and_restore_from_disk_and_drive(self):
        res1 = nightly_backup.run(self.root, self.dest, str(self.remote), stamp="20261211-040000")
        self.assertTrue(res1["ok"], res1)

        # Modify a file and delete a folder in live data.
        _write(self.root / "data/work/world_run/made.json", '{"v":2}')
        shutil.rmtree(self.root / "data/built/res9")

        res2 = nightly_backup.run(self.root, self.dest, str(self.remote), stamp="20261212-040000")
        self.assertTrue(res2["ok"], res2)
        self.assertEqual(res2["moved"]["data/built"], 1)
        self.assertEqual(res2["moved"]["data/work"], 1)

        # current/ matches live on both disk and stand-in Drive.
        self.assertEqual((self.dest / "current/data/work/world_run/made.json").read_text(encoding="utf-8"), '{"v":2}')
        self.assertFalse((self.dest / "current/data/built/res9").exists())
        self.assertFalse((self.remote / "current/data/built/res9").exists())

        # old/<stamp2>/ holds the old version and deleted folder on both sides.
        for base in (self.dest, self.remote):
            self.assertEqual((base / "old/20261212-040000/data/work/world_run/made.json").read_text(encoding="utf-8"), '{"v":1}')
            self.assertEqual((base / "old/20261212-040000/data/built/res9/nyc.bin").read_bytes(), b"RES9-V1")

        # Restore the deleted folder from disk backup, then from Drive backup: byte for byte.
        for label, src in (("disk", self.dest / "old/20261212-040000/data/built/res9"),
                           ("drive", self.remote / "old/20261212-040000/data/built/res9")):
            target = self.root / "data/built/res9"
            if target.exists():
                shutil.rmtree(target)
            r = subprocess.run(["rclone", "copy", str(src), str(target), "--ignore-existing"],
                               capture_output=True, text=True, creationflags=NO_WINDOW)
            self.assertEqual(r.returncode, 0, f"{label}: {r.stderr}")
            self.assertEqual((target / "nyc.bin").read_bytes(), b"RES9-V1")

        # Restore an overwritten folder file via --backup-dir (moves the bad live copy aside).
        scratch = Path(self.tmp.name) / "restore-scratch"
        r = subprocess.run(["rclone", "copy", str(self.dest / "old/20261212-040000/data/work"),
                            str(self.root / "data/work"), "--backup-dir", str(scratch)],
                           capture_output=True, text=True, creationflags=NO_WINDOW)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.root / "data/work/world_run/made.json").read_text(encoding="utf-8"), '{"v":1}')
        self.assertEqual((scratch / "world_run/made.json").read_text(encoding="utf-8"), '{"v":2}')

        # Restore a single overwritten pipeline file via copyto --backup-dir.
        _write(self.root / "pipeline/world_plan.json", '{"rows":["corrupt"]}')
        scratch_file = Path(self.tmp.name) / "restore-file-scratch"
        r = subprocess.run(["rclone", "copyto", str(self.dest / "current/pipeline/world_plan.json"),
                            str(self.root / "pipeline/world_plan.json"), "--backup-dir", str(scratch_file)],
                           capture_output=True, text=True, creationflags=NO_WINDOW)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.root / "pipeline/world_plan.json").read_text(encoding="utf-8"), '{"rows":[]}')
        self.assertEqual((scratch_file / "world_plan.json").read_text(encoding="utf-8"), '{"rows":["corrupt"]}')

    def test_held_backup_lock_exits_at_once(self):
        with shared_lock.held("backup", "other-run", root=self.root):
            res = nightly_backup.run(self.root, self.dest, str(self.remote), stamp="20261211-040000")
        self.assertFalse(res["ok"])
        self.assertEqual(res["step"], "lock")
        self.assertIn("backup lock already held", res["errors"][0])

    def test_eight_runs_keep_seven_old_folders_and_logs(self):
        (self.dest / "old/keep-manual").mkdir(parents=True)
        for day in range(1, 10):
            _write(self.root / "data/work/world_run/made.json", f'{{"day":{day}}}')
            res = nightly_backup.run(self.root, self.dest, str(self.remote), stamp=f"2026120{day}-040000")
            self.assertTrue(res["ok"], res)

        # Day 1 creates current/ (no old/); days 2..9 create 8 old/ folders, pruned to newest 7 (days 3..9).
        want = [f"2026120{d}-040000" for d in range(3, 10)]
        disk_stamps = sorted(p.name for p in (self.dest / "old").iterdir() if nightly_backup._is_stamp(p.name))
        drive_stamps = sorted(p.name for p in (self.remote / "old").iterdir() if nightly_backup._is_stamp(p.name))
        self.assertEqual(disk_stamps, want)
        self.assertEqual(drive_stamps, want)
        self.assertTrue((self.dest / "old/keep-manual").is_dir())
        logs = sorted(p.stem for p in (self.dest / "logs").glob("*.log"))
        self.assertEqual(len(logs), 7)
        self.assertEqual(logs, want)

    def test_missing_freeze_fails_status_and_line(self):
        shutil.rmtree(self.root / "data/frozen")
        res = nightly_backup.run(self.root, self.dest, str(self.remote), stamp="20261211-040000")
        self.assertFalse(res["ok"])
        self.assertEqual(res["step"], "freeze")
        saved = json.loads((self.dest / "status.json").read_text(encoding="utf-8"))
        self.assertFalse(saved["ok"])
        self.assertIn("no freezes", saved["errors"][0])
        line = nightly_backup.status_line(self.dest)
        self.assertIn("FAILED at the freeze step", line)
        self.assertIn("no freezes", line)

    def test_exception_in_run_writes_failed_status(self):
        with mock.patch.object(nightly_backup.subprocess, "run", side_effect=FileNotFoundError("rclone missing")):
            res = nightly_backup.run(self.root, self.dest, str(self.remote), stamp="20261211-040000")
        self.assertFalse(res["ok"])
        self.assertEqual(res["step"], "disk (freeze)")
        saved = json.loads((self.dest / "status.json").read_text(encoding="utf-8"))
        self.assertFalse(saved["ok"])
        self.assertIn("FileNotFoundError", saved["errors"][0])
        line = nightly_backup.status_line(self.dest)
        self.assertIn("FAILED at the disk (freeze) step", line)
        self.assertIn("FileNotFoundError", line)

    def test_drive_purge_warning_preserves_copy_result(self):
        (self.remote / "old").mkdir(parents=True)
        listing = "".join(f"202612{day:02}-040000/\n" for day in range(1, nightly_backup.KEEP + 2))

        def rclone(args, log_fh=None):
            if args[0] == "lsf":
                return subprocess.CompletedProcess(args, 0, listing, "")
            if args[0] == "purge":
                return subprocess.CompletedProcess(args, 1, "", "403 appNotAuthorizedToChild")
            if args[2] == str(self.remote / "current") and fail_upload:
                return subprocess.CompletedProcess(args, 1, "", "upload failed")
            return subprocess.CompletedProcess(args, 0, "", "")

        for fail_upload in (False, True):
            with self.subTest(fail_upload=fail_upload), mock.patch.object(nightly_backup, "_run_rclone", rclone):
                res = nightly_backup.run(self.root, self.dest, str(self.remote))
                self.assertEqual(res["ok"], not fail_upload)
                self.assertEqual(res["drive"], "failed" if fail_upload else "ok")
                self.assertEqual(res["step"], "Drive" if fail_upload else "done")
                self.assertEqual(res["errors"], ["current: upload failed"] if fail_upload else [])
                self.assertEqual(res["warnings"], ["purge remote old/20261201-040000: 403 appNotAuthorizedToChild"])
                line = nightly_backup.status_line(self.dest)
                self.assertEqual(line, nightly_backup.status_line(self.dest, wake=True))
                self.assertIn("FAILED at the Drive step: current: upload failed" if fail_upload else "Drive ok", line)
                self.assertIn("cleanup warning: " + res["warnings"][0], line)

    def test_local_cleanup_errors_do_not_interrupt_backup(self):
        with mock.patch.object(nightly_backup, "_prune_disk_old", side_effect=PermissionError("locked")), \
                mock.patch.object(nightly_backup, "_prune_logs", side_effect=PermissionError("busy")):
            res = nightly_backup.run(self.root, self.dest, str(self.remote))
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["drive"], "ok")
        self.assertTrue((self.remote / "current/freeze/manifest.json").is_file())
        self.assertEqual(len(res["warnings"]), 2)
        self.assertIn("locked", res["warnings"][0])
        self.assertIn("busy", res["warnings"][1])

    def test_unsigned_in_remote_runs_disk_only(self):
        res = nightly_backup.run(self.root, self.dest, "gdrive:trainworld-backup", stamp="20261211-040000")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["drive"], "not signed in")
        self.assertIn("Drive: not signed in", nightly_backup.status_line(self.dest))

    def test_handoff_section_backup_wake_and_unreadable(self):
        now = time.mktime(time.strptime("2026-12-11 10:00:00", "%Y-%m-%d %H:%M:%S"))

        # Missing status.json: shown in both full and --wake, never crashes.
        out_full, out_wake = [], []
        handoff.section_backup(out_full, dest=self.dest, now=now, wake=False)
        handoff.section_backup(out_wake, dest=self.dest, now=now, wake=True)
        self.assertEqual(out_full, ["backup: no run yet"])
        self.assertEqual(out_wake, ["backup: no run yet"])

        # Corrupt status.json: unreadable, never crashes.
        _write(self.dest / "status.json", "{not json")
        out = []
        handoff.section_backup(out, dest=self.dest, now=now, wake=False)
        self.assertEqual(out, ["backup: status unreadable"])

        # Fresh good run: shown in full, omitted in --wake.
        _write(self.dest / "status.json", json.dumps({
            "when": "2026-12-11T04:12:00", "ok": True, "step": "done", "errors": [], "moved": {"data/work": 2}, "drive": "ok"
        }))
        out_full, out_wake = [], []
        handoff.section_backup(out_full, dest=self.dest, now=now, wake=False)
        handoff.section_backup(out_wake, dest=self.dest, now=now, wake=True)
        self.assertEqual(out_full, ["backup: last good 04:12 today, Drive ok, moved 2 out"])
        self.assertEqual(out_wake, [])

        # Stale good run (>30h): shown in both full and --wake.
        _write(self.dest / "status.json", json.dumps({
            "when": "2026-12-09T04:12:00", "ok": True, "step": "done", "errors": [], "moved": {}, "drive": "ok"
        }))
        out_wake = []
        handoff.section_backup(out_wake, dest=self.dest, now=now, wake=True)
        self.assertEqual(len(out_wake), 1)
        self.assertIn("STALE", out_wake[0])


if __name__ == "__main__":
    unittest.main()
