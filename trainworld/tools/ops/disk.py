"""Free space on the drive that holds trainworld, and a warning before it runs out (T-4088).

    python trainworld/tools/ops/disk.py                       one line: free space and its level
    python trainworld/tools/ops/disk.py --notify              also chime and show a Windows notification if low
    python trainworld/tools/ops/disk.py --warn-gb 2000        fake thresholds, to see it fire
    python trainworld/tools/ops/disk.py --prune --dry-run    preview daily transcript, scratch, Rust and Git cleanup

C: ran out on 2026-11-23 and builds failed. Levels: "low" under 30 GB free, "urgent" under 10 GB.
serve.py runs board/watch.py tick every minute; it checks free space every 5 minutes and sends a [watch, automatic]
"disk:" message once per level crossing, chiming for Anita (tools/ping.py) with a notification naming the free space.
What takes the space and what can go: notes/T-4088.md.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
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
import agent_cargo  # noqa: E402
import progress  # noqa: E402
import twpaths  # noqa: E402

TRANSCRIPT_DAYS = 7
CLAUDE_TEMP_DAYS = 2
INC_DAYS = 3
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


def _walk(path, cutoff):
    """Only yield a complete deletion order if every descendant is safe and old."""
    path = _long_path(path)
    info = _inspect(path)
    has_file = not stat.S_ISDIR(info.st_mode)
    if not has_file:
        if path.name.casefold() == "memory":
            raise OSError("protected memory folder")
        for child in path.iterdir():
            has_file |= (yield from _walk(child, cutoff))
        if not has_file:
            _check_empty(info, cutoff)
    elif info.st_mtime >= cutoff:
        raise OSError("recent file in group")
    yield path, info
    return has_file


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


class _Prune:
    def __init__(self, dry_run):
        self.dry_run = dry_run
        self.removed = self.freed = self.skipped = 0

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

    def group(self, paths, cutoff):
        try:
            # Finish the whole scan before unlinking even the first sibling.
            entries = [list(_walk(path, cutoff)) for path in paths]
        except OSError as exc:
            for path in paths:
                self.skip(path, exc)
            return False
        links = defaultdict(int)
        for index, (path, order) in enumerate(zip(paths, entries)):
            if self.dry_run:
                print(f"delete {path}")
            try:
                for item, info in order:
                    if not self.dry_run:
                        _remove(item, info)
                    if stat.S_ISREG(info.st_mode):
                        # Seed copies share files. Count only the last link.
                        if info.st_nlink > 1:
                            key = info.st_dev, info.st_ino
                            links[key] += 1
                            if links[key] < info.st_nlink:
                                continue
                        self.freed += info.st_size
                self.removed += 1
            except OSError as exc:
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
                    if self.dry_run:
                        print(f"delete {folder} (empty)")
                    else:
                        folder.rmdir()
                    self.removed += 1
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


def prune_all(*, home=None, temp=None, maps_root=None, transcript_days=TRANSCRIPT_DAYS,
              inc_days=INC_DAYS, dry_run=False, now=None):
    now = time.time() if now is None else now
    run = _Prune(dry_run)
    root = Path(maps_root or twpaths.maps())
    with progress.Progress("prune", total=3) as status:
        run.transcripts(Path(home or Path.home()), Path(temp or tempfile.gettempdir()),
                        now - transcript_days * 86400, now - CLAUDE_TEMP_DAYS * 86400)
        status.count = 1
        run.rust(root, now - inc_days * 86400)
        status.count = 2
        run.git(root)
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
        if a.dry_run:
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
