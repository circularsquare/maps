"""Daily disk cleanup in isolated home, temp and checkout folders: docs/orchestrator/traps.md "What goes from the drive
by itself"."""
import io
import json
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

    def sources(self, tasks="- T-123 [P2] Open", **files):
        """What the scratch rule reads, with nothing named: {path under maps: text} on top."""
        texts = {"trainworld/TASKS.md": tasks, "trainworld/DECISIONS.md": "none", "trainworld/docs/a.md": "none",
                 "trainworld/tools/a.py": "none", "trainworld/checks/a.mjs": "none", "trainworld/notes/handoff.md": "none",
                 "trainworld/notes/handoff-world.md": "none", "served.json": "[]", **files}
        for path, text in texts.items():
            self.file(self.maps / path).write_text(text, encoding="utf-8")

    def profile(self, folder, days):
        self.file(folder / "Local State", days)
        return self.file(folder / "Default/IndexedDB/a", days)

    def test_recordings_go_early_unless_the_folder_is_in_use(self):
        scratch = self.maps / "artifacts/trainworld/scratch"
        self.sources(**{"trainworld/docs/a.md": "scratch/in-doc", "trainworld/notes/T-123.md": "scratch/in-note",
                        "trainworld/notes/handoff.md": "keep scratch/in-handoff/x",
                        "trainworld/notes/handoff-world.md": r"don't delete artifacts\trainworld\scratch\in-world.",
                        "served.json": json.dumps([{"name": "a", "folder": "artifacts/trainworld/scratch/on-8800/page"}])})
        self.file(self.maps / ".tw-trees/has-tree/file")
        gone, kept = [], []
        for name in ("closed", "in-doc", "t124"):
            gone += [self.profile(scratch / name / "a/chrome", 3), self.file(scratch / name / "b/x.heapsnapshot", 3),
                     self.file(scratch / name / "firefox/prefs.js", 3)]
            self.file(scratch / name / "firefox/times.json", 3)
            kept += [self.profile(scratch / name / "live", 1), self.file(scratch / name / "b/log", 3),
                     self.file(scratch / name / "b/y.cpuprofile", 1)]
        gone.append(self.file(scratch / "loose.heapprofile", 3))
        for name in ("in-note", "in-handoff", "in-world", "on-8800", "has-tree", "t123b"):
            kept += [self.profile(scratch / name / "chrome", 30), self.file(scratch / name / "x.heapsnapshot", 30)]
        link = self.profile(scratch / "closed/linked", 30)
        kept.append(link)
        inspect = disk._inspect

        def inspect_entry(path):
            if path == link:
                raise OSError("reparse point")
            return inspect(path)

        with mock.patch.object(disk, "_inspect", inspect_entry):
            with redirect_stdout(io.StringIO()):
                preview = self.prune(dry_run=True)
            self.assertTrue(all(path.exists() for path in gone + kept))
            self.assertEqual(self.prune(), preview)
        self.assertEqual([path for path in gone if path.exists()], [])
        self.assertEqual([path for path in kept if not path.exists()], [])
        log = (self.maps / "artifacts/trainworld/disk-prune.log").read_text(encoding="utf-8")
        self.assertIn(str(scratch / "closed/a/chrome"), log)
        self.assertEqual(len(log.splitlines()), preview[0])

    def test_nothing_in_scratch_goes_while_a_source_is_unreadable(self):
        scratch = self.maps / "artifacts/trainworld/scratch"
        self.sources()
        old, profile = self.file(scratch / "unused/file", 30), self.profile(scratch / "other/chrome", 30)
        for rel, broken in (("trainworld/notes/handoff.md", None), ("trainworld/notes/handoff-world.md", None),
                            ("trainworld/notes/handoff.md", ""), ("served.json", None), ("served.json", "[{"),
                            ("served.json", '[{"name": "a"}]')):
            path = self.maps / rel
            good = path.read_text(encoding="utf-8")
            path.unlink() if broken is None else path.write_text(broken, encoding="utf-8")
            with self.subTest(rel, broken=broken):
                self.prune()
                self.assertTrue(old.exists() and profile.exists())
            path.write_text(good, encoding="utf-8")
        self.prune()
        self.assertFalse(old.exists() or profile.exists())

    def test_saves_and_notes_stay_in_scratch_only(self):
        scratch = self.maps / "artifacts/trainworld/scratch"
        self.sources()
        kept = [self.file(scratch / "closed/a/b/nyc.save", 30), self.file(scratch / "closed/c/words.MD", 30)]
        gone = [self.file(scratch / "closed/a/log", 30), self.file(scratch / "closed/d/log", 30),
                self.file(self.cli / "brain/old/plan.md", 30)]
        with redirect_stdout(io.StringIO()):
            preview = self.prune(dry_run=True)
        self.assertEqual(self.prune(), preview)
        self.assertTrue(all(path.exists() for path in kept))
        self.assertFalse(any(path.exists() for path in gone) or gone[1].parent.exists())
        self.assertEqual(self.prune()[0], 0)

    def build_id(self, days):
        n, out = int((self.now - days * 86400) * 1000), ""
        while n:
            n, digit = divmod(n, 36)
            out = "0123456789abcdefghijklmnopqrstuvwxyz"[digit] + out
        return out

    def publish_builds(self):
        """Builds by age in days, the live one 10 days old, and what says so: ({name: folder}, {website file: json})."""
        folder = self.maps / "artifacts/trainworld/publish"
        ages = {"live": 10, "before": 20, "beta": 25, "older": 30, "unlisted": 12, "candidate": 5, "today": 1,
                "served-dist": 40, "served-parent": 41}
        ids = {name: self.build_id(days) for name, days in ages.items()}
        for name, build in ids.items():
            self.file(folder / name / "dist/build.json").write_text(json.dumps({"build": build}), encoding="utf-8")
            self.file(folder / name / "dist/packs/real/nyc.save")
            self.file(folder / name / "starts/nyc.save")
        labels = {ids["live"]: "v0.5.2", ids["before"]: "v0.5.1", ids["beta"]: "v0.5 beta", ids["older"]: "v0.5.1",
                  self.build_id(15): "v0.5 beta"}
        self.sources(**{"trainworld/tools/feedback-inbox/builds.json": json.dumps({"builds": labels}),
                        "served.json": json.dumps([
                            {"name": "a", "folder": "artifacts/trainworld/publish/served-dist/dist"},
                            {"name": "b", "folder": "artifacts/trainworld/publish/served-parent"}])})
        site = {"trainsworld/builds.json": {"builds": [ids["live"], ids["before"]]},
                "trainsworld/beta/beta.json": {"active": True},
                "trainsworld/beta/builds.json": {"builds": [], "unranked": [ids["beta"], ids["older"]]}}
        return {name: folder / name for name in ids}, site

    def on_site(self, site):
        return mock.patch.object(disk.freeze, "git_json", lambda repo, rev, rel: site.get(rel))

    def left(self, folders):
        return {name for name, folder in folders.items() if folder.exists()}

    def test_old_publish_builds_go(self):
        folders, site = self.publish_builds()
        source = self.file(self.maps / "trainworld/data/packs/nyc.bin", 0)
        os.link(source, folders["older"] / "dist/packs/nyc.bin")
        extra = self.file(folders["unlisted"] / "report.txt")
        upload = [self.file(folders["live"].parent / name / half / "a", days) for name, days in (("v1", 8), ("v2", 6))
                  for half in ("bin", "gz")]
        with self.on_site(site):
            with redirect_stdout(io.StringIO()):
                preview = self.prune(dry_run=True)
            self.assertEqual(self.left(folders), set(folders))
            self.assertEqual(self.prune(), preview)
            self.assertEqual(self.left(folders), set(folders) - {"older"})
            self.assertEqual([p.name for p in folders["unlisted"].iterdir()], [extra.name])
            self.assertEqual(source.read_bytes(), b"abc")
            self.assertEqual([path.exists() for path in upload], [False, False, True, True])
            site["trainsworld/beta/beta.json"] = {"active": False}
            self.prune()
            self.assertNotIn("beta", self.left(folders))

    def test_every_publish_build_stays_while_a_source_is_unreadable(self):
        folders, site = self.publish_builds()
        for rel in site:
            for broken in (None, {}, {"builds": [], "unranked": [], "active": None}):
                with self.subTest(rel, broken=broken), self.on_site({**site, rel: broken}):
                    self.prune()
                    self.assertEqual(self.left(folders), set(folders))
        for rel in ("served.json", "trainworld/tools/feedback-inbox/builds.json"):
            path = self.maps / rel
            good = path.read_text(encoding="utf-8")
            path.write_text("{", encoding="utf-8")
            with self.subTest(rel), self.on_site(site):
                self.prune()
                self.assertEqual(self.left(folders), set(folders))
            path.write_text(good, encoding="utf-8")
        (folders["live"] / "dist/build.json").unlink()
        with self.on_site(site):
            self.prune()
        self.assertEqual(self.left(folders), set(folders), "the live build is not here")

    def test_bench_builds_go_by_folder_time_and_newest_file(self):
        dist = self.maps / "artifacts/trainworld/perfbench/dist"
        for name, used, newest in (("old", 4, 4), ("used", 1, 4), ("built", 4, 1)):
            self.file(dist / name / "assets/a.js", 9)
            self.file(dist / name / "index.html", newest)
            stamp = self.now - used * 86400
            os.utime(dist / name, (stamp, stamp))
        self.prune()
        self.assertEqual({path.name for path in dist.iterdir()}, {"used", "built"})

    def test_undo_copies_are_listed_and_stay(self):
        kept = self.file(self.maps / "trainworld/data/work/pre-T1/packs/a", 90)
        self.file(self.maps / "trainworld/data/work/other/a", 90)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.prune()[0], 0)
        self.assertIn(f"undo copy {kept.parents[1]}: 0.0 GB", output.getvalue())
        self.assertNotIn("other", output.getvalue())
        self.assertTrue(kept.exists())

    def test_scratch_reads_current_references_and_trees_each_pass(self):
        tw = self.maps / "trainworld"
        scratch = self.maps / "artifacts/trainworld/scratch"
        refs = {"TASKS.md": "- T-123 [P2] scratch/from-task\n- T-124 [P4] Later",
                "DECISIONS.md": "scratch/from-decision.",
                "docs/sub/page.md": r"C:\scratch\From-Doc\save",
                "tools/example.py": "scratch/from-tool/a",
                "checks/example.mjs": "scratch/from-check/a",
                "notes/T-123-plan.md": "scratch/from-note/a",
                "notes/T-1234.md": "scratch/closed/a",
                "notes/T-124.md": "scratch/someday/a",
                "notes/handoff.md": "scratch/from-handoff/a",
                "notes/handoff-world.md": "scratch/from-world/a"}
        self.file(self.maps / "served.json").write_text("[]", encoding="utf-8")
        for path, text in refs.items():
            self.file(tw / path).write_text(text, encoding="utf-8")
        self.file(self.maps / ".tw-trees/active/file")
        kept = [self.file(scratch / name / "sub/file") for name in
                ("active", "from-doc", "from-note", "from-task", "from-tool", "from-check", "from-decision", "from-handoff",
                 "from-world")]
        kept.append(self.file(scratch / "young/file", 7))
        gone = [self.file(scratch / name / "file") for name in ("closed", "someday", "unused")]
        with redirect_stdout(io.StringIO()) as output:
            preview = self.prune(dry_run=True)
        self.assertIn("matching tree", output.getvalue())
        self.assertIn("named in docs", output.getvalue())
        self.assertTrue(all(path.exists() for path in gone))
        self.assertEqual(self.prune(), preview)
        self.assertFalse(any(path.parent.exists() for path in gone))
        self.assertTrue(all(path.exists() for path in kept))
        (tw / "notes/T-123-plan.md").unlink()
        self.prune()
        self.assertFalse((scratch / "from-note").exists())
        (tw / "TASKS.md").unlink()
        unverified = self.file(scratch / "unverified/file")
        self.prune()
        self.assertTrue(unverified.exists())

    def test_batch_age_includes_reports_and_nested_logs(self):
        runs = self.maps / "artifacts/trainworld/world_run"
        old = runs / "old"
        for name in ("report.txt", "report.json", "end.txt", "job/log", "other"):
            self.file(old / name)
        kept = [self.file(runs / "memory/log")]
        for i, recent in enumerate(("report.txt", "job/log")):
            folder = runs / str(i)
            kept.extend([self.file(folder / "first"), self.file(folder / recent, 7)])
        with redirect_stdout(io.StringIO()) as output:
            preview = self.prune(dry_run=True)
        deletes = {line for line in output.getvalue().splitlines() if line.startswith("delete ")}
        self.assertEqual(deletes, {f"delete {old / 'job'}", f"delete {old / 'other'}"})
        self.assertTrue((old / "job/log").exists())
        self.assertEqual(self.prune(), preview)
        self.assertEqual({p.name for p in old.iterdir()}, {"report.txt", "report.json", "end.txt"})
        self.assertTrue(all(path.exists() for path in kept))

    def test_temp_owners_and_reparse_points(self):
        gone = [self.file(self.temp / name / "log", 3) for name in
                ("tw-play", "playwright-artifacts-a", "t7080-master-a", "tw-vite-cache/old")]
        kept = [self.file(self.temp / name / "log") for name in
                ("tw-sim-cache", "tw-frozen-x", "other", "test-1", "tw-linked")]
        kept.extend(self.file(self.temp / name / "log", 2) for name in ("tw-play-new", "tw-vite-cache/new"))
        link = self.file(self.temp / "tw-linked/junction/target").parent
        inspect = disk._inspect

        def inspect_entry(path):
            if path == link:
                raise OSError("reparse point")
            return inspect(path)

        with mock.patch.object(disk, "_inspect", inspect_entry):
            with redirect_stdout(io.StringIO()) as output:
                preview = self.prune(dry_run=True)
            self.assertNotIn("tw-sim-cache", output.getvalue())
            self.assertNotIn("tw-frozen-", output.getvalue())
            self.assertEqual(self.prune(), preview)
        self.assertTrue(all(path.exists() for path in kept))
        self.assertFalse(any(path.parent.exists() for path in gone))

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


if __name__ == "__main__":
    unittest.main()
