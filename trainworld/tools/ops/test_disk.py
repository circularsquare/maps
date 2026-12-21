"""Daily disk cleanup in isolated home, temp and checkout folders."""
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).absolute().parent))
import disk  # noqa: E402


class PruneTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root / "home"
        self.temp = self.root / "temp"
        self.maps = self.root / "maps"
        self.cli = self.home / ".gemini/antigravity-cli"
        self.seed = self.maps / ".tw-trees/_seed"
        self.now = 1700000000

    def file(self, path, days=8):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"abc")
        stamp = self.now - days * 86400
        os.utime(path, (stamp, stamp))
        return path

    def prune(self, **kwargs):
        return disk.prune_all(home=self.home, temp=self.temp, maps_root=self.maps, now=self.now, **kwargs)

    def test_two_day_scratch_and_week_old_transcripts(self):
        scratch = self.temp / "claude/bash-edit-diff"
        projects = self.home / ".claude/projects/p"
        recent = self.file(scratch / "recent", 1)
        old = self.file(scratch / "old", 3)
        kept = self.file(projects / "kept", 6)
        gone = self.file(projects / "gone", 8)
        self.prune()
        self.assertTrue(recent.exists() and kept.exists())
        self.assertFalse(old.exists() or gone.exists())

    def test_git_prunes_only_expired_objects_outside_a_landing(self):
        self.maps.mkdir()

        def git(*args, data=None):
            return subprocess.run(["git", *args], cwd=self.maps, check=True, input=data,
                                  capture_output=True, text=True, creationflags=disk.NO_WINDOW).stdout.strip()

        git("init", "-q")
        git("config", "gc.pruneExpire", "1.day.ago")
        objects = self.maps / ".git/objects"

        def blob(data):
            oid = git("hash-object", "-w", "--stdin", data=data)
            return objects / oid[:2] / oid[2:]

        old, fresh = blob("old"), blob("fresh")
        size = old.stat().st_size
        stamp = time.time() - 2 * 86400
        os.utime(old, (stamp, stamp))
        lock = self.file(self.maps / "trainworld/data/work/landing.lock")
        with mock.patch.object(disk.subprocess, "run", wraps=subprocess.run) as run:
            self.assertEqual(self.prune(), (0, 0, 1))
            run.assert_not_called()
            lock.unlink()
            with redirect_stdout(io.StringIO()) as output:
                self.prune(dry_run=True)
            self.assertIn(old.parent.name + old.name, output.getvalue())
            self.assertTrue(old.exists())
            self.assertEqual(self.prune(), (1, size, 0))
            calls = [call.args[0] for call in run.call_args_list]
            prunes = [args[args.index("prune"):] for args in calls if "prune" in args]
            expected = ["prune", "--expire", "1.day.ago"]
            self.assertEqual(prunes, [expected + ["--dry-run"], expected])
            self.assertEqual(calls[-1][-3:], ["gc", "--auto", "--quiet"])
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())

    def test_sessions_and_dry_run(self):
        db = self.cli / "conversations"
        old = [self.file(db / ("old.db" + suffix)) for suffix in ("", "-wal", "-shm")]
        old.append(self.file(self.cli / "brain/old/log"))
        kept = [self.file(db / "live.db"), self.file(db / "live.db-wal", 7), self.file(db / "live.db-shm"),
                self.file(self.cli / "brain/new/a"), self.file(self.cli / "brain/new/b/c", 1),
                self.file(self.home / ".gemini/antigravity/brain/old/log")]
        with redirect_stdout(io.StringIO()) as output:
            preview = self.prune(dry_run=True)
        self.assertEqual(preview, (4, 12, 4))
        for path in old[:3]:
            self.assertIn(f"delete {path}", output.getvalue())
        self.assertIn(f"skip {kept[0]} (recent file in group)", output.getvalue())
        self.assertNotIn(str(kept[-1]), output.getvalue())
        self.assertTrue(all(path.exists() for path in old))
        self.assertEqual(self.prune(), preview)
        self.assertFalse(any(path.exists() for path in old))
        self.assertTrue(all(path.exists() for path in kept))

    def test_claude_project_containers(self):
        temp = self.temp / "claude"
        kept = [self.file(temp / "other"), self.file(temp / "C--active/new", 1)]
        old = [self.file(temp / name) for name in ("s/a", "bash-edit-diff/b", "C--active/old",
                                                   "C--gone/c", "cache-break-state-a.json", "abcdef01/d")]
        for account, memory in ((".claude", "memory"), (".claude-2", "MEMORY")):
            projects = self.home / account / "projects"
            kept.append(self.file(projects / "p" / memory / "keep"))
            kept.append(self.file(projects / "p/nested/Memory/keep"))
            old.append(self.file(projects / "p/old.jsonl"))
            self.file(projects / "gone/session/subagents/old")
            old.append(projects / "gone")
        self.prune()
        self.assertTrue(all(path.exists() for path in kept))
        self.assertFalse(any(path.exists() for path in old))
        self.assertFalse((temp / "C--gone").exists())
        for name in ("s", "bash-edit-diff", "C--active"):
            self.assertTrue((temp / name).is_dir())

    def test_nested_reparse_point_spares_entire_entry_and_locked_file_does_not_stop_pass(self):
        brain = self.cli / "brain"
        sibling = self.file(brain / "old/a")
        link = self.file(brain / "old/nested/link/target").parent
        locked = self.file(brain / "locked")
        other = self.file(brain / "other")
        inspect, remove = disk._inspect, disk._remove

        def inspect_entry(path):
            if path == link:
                raise OSError("reparse point")
            return inspect(path)

        def remove_entry(path, info):
            if path == locked:
                raise PermissionError()
            remove(path, info)

        with mock.patch.object(disk, "_inspect", inspect_entry), mock.patch.object(disk, "_remove", remove_entry):
            self.assertEqual(self.prune(), (1, 3, 2))
        self.assertTrue(sibling.exists() and link.exists() and locked.exists())
        self.assertFalse(other.exists())

    def test_newest_file_across_native_and_cross_targets_wins_despite_new_folder_times(self):
        roots = [self.seed / "target/agent", self.maps / "trainworld/sim/target/debug",
                 self.maps / ".tw-trees/t1/trainworld/sim/target/wasm32-unknown-unknown/agent"]
        old = [self.file(root / "incremental/old/hash/session", 4) for root in roots]
        kept = [self.file(root / "incremental/warm/hash/session", 4) for root in roots]
        kept.append(self.file(roots[-1] / "incremental/warm/new/session", 3))
        kept.append(self.file(self.maps / "trainworld/data/pre-T5548/a"))
        kept.append(self.file(roots[0] / "deps/old"))
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.prune(dry_run=True), (3, 9, 3))
        self.assertIn(str(old[0].parent.parent), output.getvalue())
        self.assertEqual(self.prune(), (3, 9, 3))
        self.assertTrue(all(path.exists() for path in kept))
        self.assertFalse(any(path.parent.parent.exists() for path in old))
        self.assertFalse((self.seed / "seed.lock").exists())

    def test_empty_directories_need_age_even_before_first_file(self):
        roots = [self.cli / "brain", self.home / ".claude/projects", self.temp / "claude",
                 self.maps / "trainworld/sim/target/debug/incremental"]
        recent = [root / "abc" for root in roots] + [self.temp / "claude/C--new"]
        old = [root / "def" for root in roots] + [self.temp / "claude/C--old"]
        for folder in recent + old:
            folder.mkdir(parents=True)
        for folder in old:
            os.utime(folder, (0, 0))
        (recent[0] / "child").mkdir()
        os.utime(recent[0] / "child", (0, 0))
        recent.append(self.file(self.seed / "target/debug/incremental/abc/old"))
        with redirect_stdout(io.StringIO()):
            preview = self.prune(dry_run=True)
        self.assertEqual(preview, (len(old), 0, len(recent)))
        self.assertEqual(self.prune(), preview)
        self.assertTrue(all(path.exists() for path in recent))
        self.assertFalse(any(path.exists() for path in old))

    def test_preview_observes_stale_markers_without_removing_them(self):
        old = self.file(self.seed / "target/agent/incremental/old/data")
        warm = self.file(self.maps / "trainworld/sim/target/debug/incremental/warm/data")
        self.file(self.seed / "target/agent/incremental/warm/data", 1)
        lock = self.seed / "seed.lock"
        reader = self.seed / "readers/123.json"
        reader.parent.mkdir()
        for path in (lock, reader):
            path.write_text('{"pid": 123}', encoding="utf-8")
        with mock.patch.object(disk.agent_cargo, "_pid_alive", return_value=False):
            with redirect_stdout(io.StringIO()) as output:
                preview = self.prune(dry_run=True)
            self.assertEqual(preview, (1, 3, 2))
            self.assertIn(f"delete {old.parent}", output.getvalue())
            self.assertTrue(lock.exists() and reader.exists() and old.exists())
            self.assertEqual(self.prune(), preview)
        self.assertTrue(warm.exists())
        self.assertFalse(old.exists() or lock.exists())

    def test_live_or_unreadable_markers_protect_seed_in_both_modes(self):
        old = self.file(self.seed / "target/agent/incremental/old/data")
        for marker in (self.seed / "seed.lock", self.seed / "readers/123.json"):
            marker.parent.mkdir(exist_ok=True)
            for body in ('{"pid": 123}', '{', '{}'):
                marker.write_text(body, encoding="utf-8")
                with mock.patch.object(disk.agent_cargo, "_pid_alive", return_value=True):
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(self.prune(dry_run=True), (0, 0, 1))
                    self.assertEqual(self.prune(), (0, 0, 1))
                self.assertTrue(old.exists() and marker.exists())
            marker.unlink()

    def test_busy_seed(self):
        file = self.file(self.seed / "target/agent/incremental/old/data")
        lock = self.seed / "seed.lock"
        with mock.patch.object(disk.agent_cargo, "_acquire_lock", return_value=False):
            self.assertEqual(self.prune(), (0, 0, 1))

        def readers(_, *, read_only):
            self.assertTrue(lock.exists())
            return [1]

        main = self.maps / "trainworld/sim/target"
        tree = self.maps / ".tw-trees/t1/trainworld/sim/target"
        inspect = disk._inspect

        def check_released(path):
            if path in (main, tree):
                self.assertFalse(lock.exists())
            return inspect(path)

        for result in (readers, PermissionError("cannot list readers")):
            other = [self.file(root / "debug/incremental/old/data") for root in (main, tree)]
            with mock.patch.object(disk.agent_cargo, "_live_readers", side_effect=result), \
                    mock.patch.object(disk, "_inspect", check_released):
                self.assertEqual(self.prune(), (2, 6, 1))
            self.assertFalse(any(path.exists() for path in other))
        self.assertTrue(file.exists())
        self.assertFalse(lock.exists())
