"""Free space on the drive that holds trainworld, and a warning before it runs out (T-4088).

    python trainworld/tools/ops/disk.py                       one line: free space and its level
    python trainworld/tools/ops/disk.py --notify              also chime and show a Windows notification if low
    python trainworld/tools/ops/disk.py --warn-gb 2000        fake thresholds, to see it fire
    python trainworld/tools/ops/disk.py --prune --dry-run    preview the daily cleanup

C: ran out on 2026-11-23 and builds failed. Levels: "low" under 30 GB free, "urgent" under 10 GB.
serve.py runs board/watch.py tick every minute; it checks free space every 5 minutes and sends a [watch, automatic]
"disk:" message once per level crossing, chiming for Anita (tools/ping.py) with a notification naming the free space.
What takes the space and what can go: notes/T-4088.md.

The daily cleanup (watch.py runs it too): what goes and what stays is in docs/orchestrator/traps.md "What goes from the
drive by itself". What it removed is in artifacts/trainworld/disk-prune.log.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "release"))
sys.path.insert(0, str(Path(__file__).absolute().parents[2] / "pipeline"))
import agent_cargo  # noqa: E402
import builds as builds_table  # noqa: E402
import freeze  # noqa: E402
import progress  # noqa: E402
import run_report  # noqa: E402
import twpaths  # noqa: E402

TRANSCRIPT_DAYS = 7
CLAUDE_TEMP_DAYS = 2
SCRATCH_DAYS = 7
RUN_DAYS = 7
TEMP_DAYS = 2
INC_DAYS = 3
RECORDING_DAYS = 2
PUBLISH_DAYS = 2
STAGED_DAYS = 7
BENCH_DAYS = 3
ANY_AGE = float("inf")   # a cutoff for what is judged by something other than its files' times
KEPT_SUFFIXES = (".save", ".md")
RECORDINGS = (".heapsnapshot", ".heapprofile", ".cpuprofile")
STAGED = ("bin", "gz")   # deploy.py's packed copy of an upload
PUBLISH_PARTS = ("dist", "starts", *STAGED)
UNREADABLE = (OSError, ValueError, LookupError, TypeError, AttributeError)   # a source that is missing or not as expected
ROOT = Path(os.path.abspath(__file__)).parents[3]          # the maps root
WARN_GB, URGENT_GB = 30, 10
GB = 1 << 30
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def free_gb(path=ROOT):
    return shutil.disk_usage(str(path)).free / GB


def level(free, warn=WARN_GB, urgent=URGENT_GB):
    """0 fine, 1 low, 2 urgent."""
    return 2 if free < urgent else 1 if free < warn else 0


def line(free, lvl, warn=WARN_GB, urgent=URGENT_GB):
    drive = ROOT.drive or str(ROOT)
    if lvl == 2:
        return f"disk: URGENT {drive} {free:.1f} GB free (under {urgent:g} GB); builds fail at 0. Delete rebuildable output now (notes/T-4088.md)"
    if lvl == 1:
        return f"disk: low, {drive} {free:.1f} GB free (under {warn:g} GB); see notes/T-4088.md for what can go"
    return f"disk: {drive} {free:.1f} GB free, fine again"


TOAST = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$n = $t.GetElementsByTagName('text')
$n.Item(0).AppendChild($t.CreateTextNode($env:TW_TOAST_TITLE)) > $null
$n.Item(1).AppendChild($t.CreateTextNode($env:TW_TOAST_BODY)) > $null
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}WindowsPowerShell1.0powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($t))
"""


def notify(free, lvl):
    """The quiet chime, and a Windows notification with the number. Never raises."""
    drive = ROOT.drive or str(ROOT)
    title = f"{drive} is almost full" if lvl == 2 else f"{drive} is getting full"
    body = f"{free:.1f} GB free. Builds fail at 0."
    env = {**__import__("os").environ, "TW_TOAST_TITLE": title, "TW_TOAST_BODY": body}
    for cmd in ([sys.executable, str(ROOT / "tools" / "ping.py")],
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", TOAST]):
        try:
            subprocess.run(cmd, env=env, capture_output=True, timeout=30, creationflags=NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            pass


class Watch:
    """Says something once per level crossing. Back to fine only 2 GB above the warning, so it doesn't flap."""

    def __init__(self, warn=WARN_GB, urgent=URGENT_GB):
        self.warn, self.urgent, self.last = warn, urgent, 0

    def check(self, free=None):
        free = free_gb() if free is None else free
        lvl = level(free, self.warn, self.urgent)
        if lvl == 0 and self.last and free < self.warn + 2:
            lvl = 1
        if lvl == self.last:
            return None
        rising = lvl > self.last
        self.last = lvl
        return line(free, lvl, self.warn, self.urgent), (lvl if rising else 0), free


def _long_path(path):
    # Deep Claude desktop project names exceed MAX_PATH on this Python.
    if os.name == "nt" and len(path.drive) == 2 and len(str(path)) >= 248:
        return Path("\\\\?\\" + str(path.absolute()))
    return path


def _inspect(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("reparse point")
    return info


def _check_empty(info, cutoff):
    # A new session or build may still be waiting for its first file.
    if info.st_mtime >= cutoff:
        raise OSError("recent empty directory")


def _walk(path, cutoff, keep_suffixes=()):
    """Only yield a complete deletion order if every descendant is safe and old. Files with a kept suffix, and the
    folders above them, are left out of it. Returns whether there was a file, and whether one is kept."""
    path = _long_path(path)
    info = _inspect(path)
    has_file, kept = not stat.S_ISDIR(info.st_mode), False
    if not has_file:
        if path.name.casefold() == "memory":
            raise OSError("protected memory folder")
        for child in path.iterdir():
            child_file, child_kept = yield from _walk(child, cutoff, keep_suffixes)
            has_file |= child_file
            kept |= child_kept
        if not has_file:
            _check_empty(info, cutoff)
    elif info.st_mtime >= cutoff:
        raise OSError("recent file in group")
    else:
        kept = path.suffix.casefold() in keep_suffixes
    if not kept:
        yield path, info
    return has_file, kept


def _folders(top):
    """(folder, its folders, its files as (path, info)) from `top` down, never through a link. A caller clears the
    folders to go no deeper."""
    stack = [top]
    while stack:
        folder, dirs, files = _long_path(stack.pop()), [], []
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        for path in entries:
            path = _long_path(path)
            try:
                info = _inspect(path)
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                dirs.append(path)
            else:
                files.append((path, info))
        yield folder, dirs, files
        stack.extend(dirs)


def _recordings(entry, info):
    """The browser profiles and the heap and CPU recordings in a scratch entry, itself included."""
    if not stat.S_ISDIR(info.st_mode):
        if entry.suffix.casefold() in RECORDINGS:
            yield entry
        return
    for folder, dirs, files in _folders(entry):
        names = {path.name for path, _ in files}
        if "Local State" in names or {"prefs.js", "times.json"} <= names:   # Chrome, Firefox
            dirs.clear()
            yield folder
        else:
            yield from (path for path, _ in files if path.suffix.casefold() in RECORDINGS)


def _remove(path, info):
    remove = path.rmdir if stat.S_ISDIR(info.st_mode) else path.unlink
    try:
        remove()
    except PermissionError:
        if os.name != "nt" or info.st_mode & stat.S_IWRITE:
            raise
        path.chmod(stat.S_IWRITE)
        remove()


def _seed_available(lock, readers, dry_run, stack):
    for marker in (lock, readers):
        try:
            _inspect(marker)
        except FileNotFoundError:
            pass
    # Both passes leave ambiguous markers alone. A live pass still needs
    # exclusive ownership before checking readers, even after this preview.
    if agent_cargo._lock_live(lock, agent_cargo.LOCK_STALE_SEC, read_only=True):
        return False
    if not dry_run:
        if not agent_cargo._acquire_lock(lock, "prune"):
            return False
        stack.callback(agent_cargo._release_lock, lock)
    return not agent_cargo._live_readers(readers, read_only=True)


def _scratch_references(tw):
    """({name: source} from open work, {name: source} from code and docs, the task headings)."""
    import tasks

    in_use, named = {}, {}
    pattern = re.compile(r"\bscratch[/\\]+([\w.-]+)", re.I)

    def read(path, names):
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in pattern.finditer(text):
            names.setdefault(match[1].rstrip(".").casefold(), path.relative_to(tw))
        return text

    def scan(folder):
        for path in folder.iterdir():
            if path.name == "__pycache__":
                continue
            if stat.S_ISDIR(_inspect(path).st_mode):
                scan(path)
            else:
                read(path, named)

    heads = tasks.heads_of(read(tw / "TASKS.md", in_use))
    if not heads:
        raise OSError("no task headings found")
    for name in ("handoff.md", "handoff-world.md"):   # where "don't delete" is written
        if not read(tw / "notes" / name, in_use).strip():
            raise OSError(f"{name} is empty")
    read(tw / "DECISIONS.md", named)
    for folder in ("docs", "tools", "checks"):
        scan(tw / folder)
    for path in (tw / "notes").iterdir():
        match = re.fullmatch(r"(T-\d+).*\.md", path.name)
        if match and match[1] in heads and not heads[match[1]].startswith("P4 "):
            read(path, in_use)
    return in_use, named, heads


def _served(root):
    # serve.py's load() reads a broken file as no maps at all, which here would mean nothing is in use.
    rows = json.loads((root / "served.json").read_text(encoding="utf-8"))
    return [Path(os.path.abspath(root / row["folder"])) for row in rows]


def _is_served(folders, path):
    path = Path(os.path.abspath(path))
    return any(path == f or path in f.parents or f in path.parents for f in folders)


def _scratch_in_use(root, name, in_use, heads, served):
    """Why all of scratch/<name> stays, or None."""
    source = in_use.get(name.casefold())
    if source:
        return f"named in {source}"
    task = next((n for n in re.findall(r"(?<!\d)\d{3,5}(?!\d)", name) if f"T-{n}" in heads), None)
    if task:
        return f"T-{task} is open"
    if _is_served(served, root / "artifacts/trainworld/scratch" / name):
        return "in served.json"
    try:
        (root / ".tw-trees" / name).lstat()
    except FileNotFoundError:
        return None
    return "matching tree"


def _published(root):
    """(the live build's id, the ids to keep: it, an active beta's, the newest of the release before)."""
    def site(rel):
        got = freeze.git_json(root.parent / freeze.WEBSITE.name, "HEAD", rel)
        if got is None:
            raise OSError(f"{rel} cannot be read at the website's HEAD")
        return got

    live = site(f"{freeze.SITE_DIR}/builds.json")["builds"][0]
    keep = {live}
    beta = freeze.CHANNELS["beta"]
    active = site(f"{beta}/beta.json")["active"]
    if not isinstance(active, bool):
        raise ValueError("beta.json does not say whether the beta is active")
    if active:
        keep.add(site(f"{beta}/builds.json")["unranked"][0])
    labels = json.loads((root / "trainworld/tools/feedback-inbox/builds.json").read_text(encoding="utf-8"))["builds"]
    keep.add(builds_table.before(live, labels))
    return live, keep


class _Prune:
    def __init__(self, dry_run, root):
        self.dry_run = dry_run
        self.log = root / "artifacts/trainworld/disk-prune.log"
        self.removed = self.freed = self.skipped = 0

    def write(self, text):
        try:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "a", encoding="utf-8", errors="backslashreplace") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {text}\n")
        except OSError as exc:
            print(f"{self.log}: {exc}; {text}")

    def gone(self, path, note=""):
        self.removed += 1
        if self.dry_run:
            print(f"delete {path}{note}")
        else:
            self.write(f"{path}{note}")

    def skip(self, path, reason):
        self.skipped += 1
        if self.dry_run:
            print(f"skip {path} ({reason})")

    def children(self, path):
        try:
            # A junction above an entry can redirect even an ordinary child.
            for parent in reversed(path.parents):
                if not stat.S_ISDIR(_inspect(parent).st_mode):
                    return []
            if stat.S_ISDIR(_inspect(path).st_mode):
                return list(path.iterdir())
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.skip(path, exc)
        return []

    def group(self, paths, cutoff, keep=(), keep_suffixes=()):
        try:
            # Finish the whole scan before unlinking even the first sibling.
            entries = [list(_walk(path, cutoff, keep_suffixes)) for path in paths]
        except OSError as exc:
            for path in paths:
                self.skip(path, exc)
            return False
        links = defaultdict(int)
        for index, (path, order) in enumerate(zip(paths, entries)):
            if path.name.casefold() in keep or not order:
                continue
            started = False
            try:
                for item, info in order:
                    if not self.dry_run:
                        _remove(item, info)
                        started = True
                    if stat.S_ISREG(info.st_mode):
                        # Seed copies share files. Count only the last link.
                        if info.st_nlink > 1:
                            key = info.st_dev, info.st_ino
                            links[key] += 1
                            if links[key] < info.st_nlink:
                                continue
                        self.freed += info.st_size
                whole = order[-1][0] == _long_path(path)
                self.gone(path, "" if whole else f" (all but its {' and '.join(keep_suffixes)} files)")
            except OSError as exc:
                if started:
                    self.write(f"{path} (in part: {exc})")
                for remaining in paths[index:]:
                    self.skip(remaining, exc)
                return False
        return True

    def container(self, folder, cutoff, keep=False):
        before = self.skipped
        folder = _long_path(folder)
        entries = self.children(folder)
        empty = self.skipped == before
        for entry in entries:
            if entry.name.casefold() == "memory" or not self.group([entry], cutoff):
                empty = False
        if empty and not keep:
            try:
                info = _inspect(folder)
                if stat.S_ISDIR(info.st_mode):
                    if not entries:
                        _check_empty(info, cutoff)
                    if not self.dry_run:
                        folder.rmdir()
                    self.gone(folder, " (empty)")
            except OSError as exc:
                self.skip(folder, exc)

    def transcripts(self, home, temp, cutoff, scratch_cutoff):
        cli = home / ".gemini/antigravity-cli"
        sessions = defaultdict(list)
        for entry in self.children(cli / "conversations"):
            name = re.sub(r"(?<=\.db)-(wal|shm)$", "", entry.name)
            sessions[name].append(entry)
        for group in sessions.values():
            self.group(sorted(group), cutoff)
        self.container(cli / "brain", cutoff, keep=True)
        for config in (".claude", ".claude-2"):
            for project in self.children(home / config / "projects"):
                if project.name.casefold() != "memory":
                    self.container(project, cutoff)
        for entry in self.children(temp / "claude"):
            if entry.name in ("s", "bash-edit-diff"):
                self.container(entry, scratch_cutoff, keep=True)
            elif entry.name.startswith("C--"):
                self.container(entry, scratch_cutoff)
            elif (entry.match("cache-break-state-*.json") and entry.is_file()
                  or re.fullmatch(r"[a-fA-F0-9]+", entry.name) and entry.is_dir()):
                self.group([entry], scratch_cutoff)

    def scratch(self, root, cutoff, recording_cutoff):
        folder = root / "artifacts/trainworld/scratch"
        entries = self.children(folder)
        if not entries:
            return
        try:
            in_use, named, heads = _scratch_references(root / "trainworld")
            served = _served(root)
        except UNREADABLE as exc:
            self.skip(folder, repr(exc))
            return
        for entry in entries:
            try:
                info = _inspect(entry)
                why = _scratch_in_use(root, entry.name, in_use, heads, served)
                if why:
                    self.skip(entry, why)
                    continue
                if stat.S_ISDIR(info.st_mode):
                    source = named.get(entry.name.casefold())
                    if source:
                        self.skip(entry, f"named in {source}")
                    elif self.group([entry], cutoff, keep_suffixes=KEPT_SUFFIXES):
                        continue
                for path in _recordings(entry, info):
                    self.group([path], recording_cutoff, keep_suffixes=KEPT_SUFFIXES)
            except OSError as exc:
                self.skip(entry, exc)

    def own(self, folder, names):
        """The children of `folder` called `names`, or the folder itself when it holds nothing else."""
        children = self.children(folder)
        mine = [path for path in children if path.name in names]
        return [folder] if mine and len(mine) == len(children) else mine

    def publish(self, root, now):
        folder = root / "artifacts/trainworld/publish"
        entries = self.children(folder)
        if not entries:
            return
        try:
            served = _served(root)
        except UNREADABLE as exc:
            self.skip(folder, repr(exc))
            return
        builds = {}
        for entry in entries:
            try:
                if not stat.S_ISDIR(_inspect(entry).st_mode):
                    continue
                names = {path.name for path in entry.iterdir()}
                if "dist" in names:
                    build = json.loads((entry / "dist/build.json").read_text(encoding="utf-8"))["build"]
                    builds[entry] = build, builds_table.stamp_time(build) or ANY_AGE
                elif names and names <= set(STAGED):
                    if _is_served(served, entry):
                        self.skip(entry, "in served.json")
                    else:
                        self.group([entry], now - STAGED_DAYS * 86400)
            except UNREADABLE as exc:
                self.skip(entry, repr(exc))
        if not builds:
            return
        try:
            live, keep = _published(root)
            live_made = next(made for build, made in builds.values() if build == live)
        except StopIteration:
            self.skip(folder, "the live build is not here")
            return
        except UNREADABLE as exc:
            self.skip(folder, repr(exc))
            return
        for entry, (build, made) in builds.items():
            if build in keep:
                self.skip(entry, "live, the beta's or the release before")
            elif made >= min(live_made, now - PUBLISH_DAYS * 86400):
                self.skip(entry, "newer than the live build, or recent")
            elif _is_served(served, entry):
                self.skip(entry, "in served.json")
            else:
                # Linked packs carry the data's dates, so the build id alone tells its age.
                self.group(self.own(entry, PUBLISH_PARTS), ANY_AGE)

    def bench_builds(self, root, cutoff):
        for entry in self.children(root / "artifacts/trainworld/perfbench/dist"):
            try:
                info = _inspect(entry)
                if not stat.S_ISDIR(info.st_mode):
                    continue
                if info.st_mtime >= cutoff:   # perf_bench.mjs touches the folder on each use
                    self.skip(entry, "used lately")
                else:
                    self.group([entry], cutoff)
            except OSError as exc:
                self.skip(entry, exc)

    def world_runs(self, root, cutoff):
        reports = tuple(name.casefold() for name in run_report.RECORD_FILES)
        for batch in self.children(root / "artifacts/trainworld/world_run"):
            if batch.name.casefold() == "memory":
                continue
            entries = self.children(batch)
            if any(path.name.casefold() not in reports for path in entries):
                # A fresh report protects even the earliest logs of a long batch.
                self.group(entries, cutoff, keep=reports)

    def temp(self, temp, cutoff):
        for entry in self.children(temp):
            name = entry.name.casefold()
            if name == "tw-sim-cache" or name.startswith("tw-frozen-"):
                continue
            if name == "tw-vite-cache":
                self.container(entry, cutoff, keep=True)
            elif re.match(r"(tw|playwright-artifacts|t[0-9]+)-", name):
                self.group([entry], cutoff)

    def git(self, root):
        repo = root / ".git"
        if not repo.is_dir():
            return
        lock = root / "trainworld/data/work/landing.lock"

        def git(*args, timeout=30):
            return subprocess.run(["git", "--git-dir", str(repo), *args], cwd=root, check=True,
                                  capture_output=True, text=True, errors="replace", timeout=timeout,
                                  creationflags=NO_WINDOW).stdout

        def loose():
            files = [item for folder in self.children(repo / "objects") if re.fullmatch("[0-9a-f]{2}", folder.name)
                     for item in self.children(folder) if item.is_file()]
            return len(files), sum(item.stat().st_size for item in files)

        try:
            if lock.exists():
                self.skip(repo, "landing.lock")
                return
            expiry = git("config", "--default", "2.weeks.ago", "--get", "gc.pruneExpire").strip()
            if not expiry:
                self.skip(repo, "empty gc.pruneExpire")
                return
            args = ("prune", "--expire", expiry)
            if self.dry_run:
                print(git(*args, "--dry-run", timeout=300), end="")
                return
            count, size = loose()
            git(*args, timeout=300)
            if not lock.exists():
                git("gc", "--auto", "--quiet", timeout=600)
            remaining, after = loose()
            self.removed += max(0, count - remaining)
            self.freed += max(0, size - after)
        except (OSError, subprocess.SubprocessError) as exc:
            self.skip(repo, exc)

    def rust(self, root, cutoff):
        trees, _, seed, _, lock, _, readers = map(Path, agent_cargo.seed_paths(root))
        targets = [tree / "trainworld/sim/target" for tree in [root, *self.children(trees)]]
        with ExitStack() as stack:
            if self.children(seed):
                try:
                    if _seed_available(lock, readers, self.dry_run, stack):
                        targets.append(seed)
                    else:
                        self.skip(seed, "seed lock or readers")
                except OSError as exc:
                    self.skip(seed, exc)
                if seed not in targets:
                    stack.close()
            hashes = defaultdict(list)
            for target in targets:
                for top in self.children(target):
                    for profile in [top, *self.children(top)]:
                        for entry in self.children(profile / "incremental"):
                            hashes[entry.name].append(entry)
            for group in hashes.values():
                self.group(group, cutoff)


def list_undo_copies(root, run, now):
    """Never deleted here: world data drops one once a later state is checked clean, whatever its age."""
    for entry in run.children(root / "trainworld/data/work"):
        if entry.name.startswith("pre-"):
            try:
                info = _inspect(entry)
            except OSError as exc:
                run.skip(entry, exc)
                continue
            size = (sum(i.st_size for _, _, files in _folders(entry) for _, i in files)
                    if stat.S_ISDIR(info.st_mode) else info.st_size)
            print(f"undo copy {entry}: {size / GB:.1f} GB, {(now - info.st_mtime) / 86400:.0f} days old")


def remove_own(folder, names, root):
    """The children of `folder` called `names`, whatever their age, logged under the maps `root`: (all gone, bytes freed)."""
    run = _Prune(False, Path(root))
    paths = run.own(Path(folder), names)
    return bool(paths) and run.group(paths, ANY_AGE), run.freed


def prune_all(*, home=None, temp=None, maps_root=None, transcript_days=TRANSCRIPT_DAYS,
              inc_days=INC_DAYS, dry_run=False, now=None):
    now = time.time() if now is None else now
    root = Path(maps_root or twpaths.maps())
    run = _Prune(dry_run, root)
    temp = Path(temp or tempfile.gettempdir())
    with progress.Progress("prune", total=9) as status:
        run.transcripts(Path(home or Path.home()), temp,
                        now - transcript_days * 86400, now - CLAUDE_TEMP_DAYS * 86400)
        status.count = 1
        run.rust(root, now - inc_days * 86400)
        status.count = 2
        run.git(root)
        status.count = 3
        run.scratch(root, now - SCRATCH_DAYS * 86400, now - RECORDING_DAYS * 86400)
        status.count = 4
        run.world_runs(root, now - RUN_DAYS * 86400)
        status.count = 5
        run.temp(temp, now - TEMP_DAYS * 86400)
        status.count = 6
        run.publish(root, now)
        status.count = 7
        run.bench_builds(root, now - BENCH_DAYS * 86400)
        status.count = 8
        list_undo_copies(root, run, now)
    return run.removed, run.freed, run.skipped


def prune_summary(removed, freed, skipped):
    return f"pruned {removed} entries, {freed / GB:.1f} GB freed ({skipped} skipped)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--warn-gb", type=float, default=WARN_GB)
    ap.add_argument("--urgent-gb", type=float, default=URGENT_GB)
    ap.add_argument("--notify", action="store_true", help="chime and notify when low or urgent")
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--days", type=int, default=TRANSCRIPT_DAYS)
    ap.add_argument("--inc-days", type=int, default=INC_DAYS)
    a = ap.parse_args()
    if a.prune:
        if min(a.days, a.inc_days) < 1:
            ap.error("retention must be at least one day")
        sys.stdout.reconfigure(errors="backslashreplace")
        result = prune_all(transcript_days=a.days, inc_days=a.inc_days, dry_run=a.dry_run)
        print(("dry run: " if a.dry_run else "") + prune_summary(*result))
        return 0
    free = free_gb()
    lvl = level(free, a.warn_gb, a.urgent_gb)
    print(line(free, lvl, a.warn_gb, a.urgent_gb))
    if a.notify and lvl:
        notify(free, lvl)
    return lvl


if __name__ == "__main__":
    sys.exit(main())
