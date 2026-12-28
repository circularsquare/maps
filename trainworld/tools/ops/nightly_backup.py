"""T-6160: nightly backup of world data to disk and Google Drive via rclone.

    venv\\Scripts\\python.exe trainworld/tools/ops/nightly_backup.py [--root DIR] [--dest DIR] [--remote REMOTE]
    venv\\Scripts\\python.exe trainworld/tools/ops/nightly_backup.py status [--dest DIR] [--wake]

Two real copies of last night's world data (never hard links to live files):
  - Disk:  %USERPROFILE%\\backups\\trainworld\\current\\  (overwritten/deleted files move to old/<stamp>/, keep 3)
  - Drive: gdrive:trainworld-backup/current/            (same layout, plus Drive-only raw/sources/terrain, keep 7)

One-time Google Drive sign-in (Anita, in any terminal):
    rclone config create gdrive drive scope=drive.file

Register the 04:00 Windows scheduled task:
    powershell -NoProfile -ExecutionPolicy Bypass -File trainworld\\tools\\ops\\backup_task.ps1

Restore (from the maps root; packs/game only with no run live):
  Missing folder (adds only missing files):
    rclone copy "%USERPROFILE%\\backups\\trainworld\\current\\data\\built\\res9" trainworld\\data\\built\\res9 --ignore-existing
    rclone copy "%USERPROFILE%\\backups\\trainworld\\current\\freeze\\packs" trainworld\\data\\packs --ignore-existing
    rclone copy gdrive:trainworld-backup/current/data/built/res9 trainworld/data/built/res9 --ignore-existing
  Overwritten folder / older version (moves the bad live copy into <scratch>):
    rclone copy "%USERPROFILE%\\backups\\trainworld\\old\\<stamp>\\data\\work" trainworld\\data\\work --backup-dir <scratch>
  Single file (e.g. pipeline json or overwritten state file):
    rclone copyto "%USERPROFILE%\\backups\\trainworld\\old\\<stamp>\\pipeline\\world_plan.json" trainworld\\pipeline\\world_plan.json --backup-dir <scratch>
"""
import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
PIPELINE = TOOLS.parent / "pipeline"
for _p in (str(TOOLS), str(PIPELINE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import freeze  # noqa: E402
import run_commit  # noqa: E402
import shared_lock  # noqa: E402
import twpaths  # noqa: E402

KEEP = 7
DISK_KEEP = 3
STALE_S = 30 * 3600
STAMP_FMT = "%Y%m%d-%H%M%S"
DEFAULT_REMOTE = "gdrive:trainworld-backup"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
COMMON_EXCLUDES = ("*.part*", "*.lock")


@dataclass(frozen=True)
class Source:
    name: str
    src: str        # relative to root, or "freeze" for newest data/frozen/<stamp>
    target: str     # relative to current/
    excludes: tuple = ()
    includes: tuple = ()   # if non-empty, only these root-anchored files are synced
    disk: bool = True      # False = Drive only
    lock: str = ""         # optional shared_lock name (e.g. "packs")


_PIPELINE_FILES = tuple(p.removeprefix("pipeline/") for p in run_commit.PIPELINE_OUTPUTS if p.startswith("pipeline/"))

# One list of every backed-up folder (every top-level data/ folder except packs and frozen, plus freeze and pipeline json).
SOURCES = (
    Source("freeze", "freeze", "freeze", excludes=("/packs/place-index/**", *COMMON_EXCLUDES)),
    Source("data/built", "data/built", "data/built", excludes=("/solve/**", *COMMON_EXCLUDES), lock="packs"),
    Source("data/work", "data/work", "data/work",
           excludes=("/pre-T*/**", "/target/**", "/zone_outlines_cache/**", "/shape_cache/**", "/world_run/locks/**", *COMMON_EXCLUDES)),
    Source("pipeline", "pipeline", "pipeline", includes=_PIPELINE_FILES),
    # test saves are in no repo
    Source("saves", "../artifacts/trainworld/saves", "saves", excludes=COMMON_EXCLUDES),
    Source("data/raw", "data/raw", "data/raw", excludes=("/osm/**", "/osmdata/**", *COMMON_EXCLUDES), disk=False),
    Source("data/sources", "data/sources", "data/sources", excludes=COMMON_EXCLUDES, disk=False),
    Source("data/terrain-world-v2", "data/terrain-world-v2", "data/terrain-world-v2", excludes=COMMON_EXCLUDES, disk=False),
    Source("data/terrain", "data/terrain", "data/terrain", excludes=COMMON_EXCLUDES, disk=False),
)


def default_dest():
    return Path.home() / "backups" / "trainworld"


def _is_stamp(name):
    try:
        return datetime.strptime(name, STAMP_FMT).strftime(STAMP_FMT) == name
    except ValueError:
        return False


def _remote_name(remote):
    """Return 'gdrive:' for 'gdrive:trainworld-backup', or None for a local path."""
    if not remote or ":" not in remote:
        return None
    head = remote.split(":", 1)[0]
    if len(head) == 1 and head.isalpha():
        return None
    return head + ":"


def _remote_join(remote, *parts):
    if _remote_name(remote) is not None:
        return "/".join([remote.rstrip("/"), *(p.strip("/") for p in parts if p)])
    return str(Path(remote).joinpath(*parts))


def _run_rclone(args, log_fh=None):
    cmd = ["rclone", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if log_fh is not None:
        log_fh.write(f"$ {' '.join(cmd)}\n")
        if r.stdout:
            log_fh.write(r.stdout)
            if not r.stdout.endswith("\n"):
                log_fh.write("\n")
        if r.stderr:
            log_fh.write(r.stderr)
            if not r.stderr.endswith("\n"):
                log_fh.write("\n")
        log_fh.write(f"exit={r.returncode}\n\n")
        log_fh.flush()
    return r


def _first_error(r):
    for text in (r.stderr, r.stdout):
        for line in (text or "").splitlines():
            s = line.strip()
            if s:
                return s[:200]
    return f"rclone exited {r.returncode}"


def _filter_args(src):
    if src.includes:
        return [a for f in src.includes for a in ("--filter", f"+ /{f}")] + ["--filter", "- *"]
    return [a for ex in src.excludes for a in ("--exclude", ex)]


def _count_files(path):
    if not path.is_dir():
        return 0
    return sum(len(files) for _, _, files in os.walk(path))


def _free_gb(path):
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return round(shutil.disk_usage(p).free / (1024 ** 3), 1)
    except OSError:
        return None


def _drive_signed_in(remote, log_fh=None):
    rname = _remote_name(remote)
    if rname is None:
        return True
    r = _run_rclone(["listremotes"], log_fh=log_fh)
    if r.returncode != 0:
        return False
    return rname in {ln.strip() for ln in r.stdout.splitlines()}


def _prune_disk_old(dest, keep=DISK_KEEP):
    old = dest / "old"
    if not old.is_dir():
        return []
    stamps = sorted((p for p in old.iterdir() if p.is_dir() and _is_stamp(p.name)), key=lambda p: p.name, reverse=True)
    errs = []
    for p in stamps[keep:]:
        try:
            shutil.rmtree(p)
        except OSError as e:
            errs.append(f"prune disk old/{p.name}: {e!r}")
    return errs


def _prune_logs(dest, keep=KEEP):
    logs = dest / "logs"
    if not logs.is_dir():
        return
    files = sorted((p for p in logs.iterdir() if p.is_file() and p.suffix == ".log" and _is_stamp(p.stem)),
                   key=lambda p: p.stem, reverse=True)
    for p in files[keep:]:
        p.unlink(missing_ok=True)


def _prune_remote_old(remote, keep=KEEP, log_fh=None):
    """Prune old/<stamp>/ on remote past `keep`. Missing old/ counts as empty, not an error."""
    old_remote = _remote_join(remote, "old")
    if _remote_name(remote) is None and not Path(old_remote).is_dir():
        return []
    r = _run_rclone(["lsf", old_remote, "--dirs-only"], log_fh=log_fh)
    if r.returncode != 0:
        if r.returncode == 3 or "directory not found" in (r.stderr or "").lower():
            return []
        return [f"prune remote old: {_first_error(r)}"]
    stamps = sorted((ln.strip().rstrip("/") for ln in r.stdout.splitlines() if _is_stamp(ln.strip().rstrip("/"))),
                    reverse=True)
    errs = []
    for s in stamps[keep:]:
        pr = _run_rclone(["purge", _remote_join(remote, "old", s)], log_fh=log_fh)
        if pr.returncode != 0:
            errs.append(f"purge remote old/{s}: {_first_error(pr)}")
    return errs


def _write_status(dest, status):
    dest.mkdir(parents=True, exist_ok=True)
    shared_lock.write_atomic(dest / "status.json", json.dumps(status, indent=2) + "\n")


def run(root=None, dest=None, remote=DEFAULT_REMOTE, *, stamp=None):
    """Run one nightly backup cycle. Returns the status dict."""
    root = Path(root) if root is not None else twpaths.main()
    dest = Path(dest) if dest is not None else default_dest()
    now = datetime.now()
    stamp = stamp or now.strftime(STAMP_FMT)
    when = now.isoformat(timespec="seconds")

    if shared_lock.is_held("backup", root=root):
        w = shared_lock.who("backup", root=root) or {}
        reason = f"backup lock already held (pid {w.get('pid', '?')}: {w.get('what', '')})"
        return {"when": when, "ok": False, "step": "lock", "errors": [reason],
                "freeze": None, "moved": {}, "free_gb": _free_gb(dest), "drive": "skipped"}

    with shared_lock.held("backup", f"nightly_backup {stamp}", root=root):
        current_step = "freeze"
        newest = None
        errors, warnings, failed_step, moved = [], [], None, {}
        drive_state = "skipped"
        try:
            fs = freeze.freezes(root)
            if not fs:
                status = {"when": when, "ok": False, "step": "freeze", "errors": [f"no freezes in {freeze.frozen_dir(root)}"],
                          "freeze": None, "moved": {}, "free_gb": _free_gb(dest), "drive": "skipped"}
                _write_status(dest, status)
                return status

            newest = fs[0]
            dest.mkdir(parents=True, exist_ok=True)
            logs_dir = dest / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = logs_dir / f"{stamp}.log"

            def record_fail(step, msg):
                nonlocal failed_step
                if failed_step is None:
                    failed_step = step
                errors.append(msg)

            def prune(label, cleanup, *args, **kwargs):
                try:
                    warnings.extend(cleanup(*args, **kwargs) or [])
                except (OSError, subprocess.SubprocessError) as e:
                    warnings.append(f"prune {label}: {e!r}")

            with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
                log_fh.write(f"nightly_backup {stamp} root={root} dest={dest} remote={remote} freeze={newest.name}\n\n")
                for src in SOURCES:
                    if not src.disk:
                        continue
                    src_path = newest if src.src == "freeze" else root / src.src
                    if not src_path.is_dir():
                        continue
                    current_step = f"disk ({src.name})"
                    dst_path = dest / "current" / src.target
                    bdir = dest / "old" / stamp / src.target
                    args = ["sync", str(src_path), str(dst_path), "--backup-dir", str(bdir),
                            "--local-no-check-updated", "--stats", "0", *_filter_args(src)]
                    ctx = shared_lock.held(src.lock, f"nightly_backup {src.name}", root=root) if src.lock else contextlib.nullcontext()
                    with ctx:
                        r = _run_rclone(args, log_fh=log_fh)
                    if r.returncode != 0:
                        record_fail(current_step, f"{src.name}: {_first_error(r)}")
                    moved[src.name] = _count_files(bdir)

                prune("disk", _prune_disk_old, dest)

                current_step = "Drive"
                drive_state = "not signed in"
                if remote and _drive_signed_in(remote, log_fh=log_fh):
                    before_drive = len(errors)
                    drive_only = [s for s in SOURCES if not s.disk]
                    cur_excludes = [a for s in drive_only for a in ("--exclude", f"/{s.target}/**")]
                    r = _run_rclone(["sync", str(dest / "current"), _remote_join(remote, "current"),
                                     "--backup-dir", _remote_join(remote, "old", stamp),
                                     "--fast-list", "--stats", "0", *cur_excludes], log_fh=log_fh)
                    if r.returncode != 0:
                        record_fail("Drive", f"current: {_first_error(r)}")
                    for src in drive_only:
                        src_path = root / src.src
                        if not src_path.is_dir():
                            continue
                        r = _run_rclone(["sync", str(src_path), _remote_join(remote, "current", src.target),
                                         "--backup-dir", _remote_join(remote, "old", stamp, src.target),
                                         "--fast-list", "--local-no-check-updated", "--stats", "0", *_filter_args(src)],
                                        log_fh=log_fh)
                        if r.returncode != 0:
                            record_fail("Drive", f"{src.name}: {_first_error(r)}")
                    drive_state = "ok" if len(errors) == before_drive else "failed"
                    prune("Drive", _prune_remote_old, remote, log_fh=log_fh)

            prune("logs", _prune_logs, dest)
            status = {"when": when, "ok": not errors, "step": failed_step or "done", "errors": errors[:5],
                      "warnings": warnings, "freeze": newest.name, "moved": moved, "free_gb": _free_gb(dest), "drive": drive_state}
            _write_status(dest, status)
            return status
        except Exception as e:  # noqa: BLE001 (under pythonw, any crash must reach status.json for handoff.py)
            status = {"when": when, "ok": False, "step": failed_step or current_step, "errors": [*errors, repr(e)][:5],
                      "warnings": warnings, "freeze": newest.name if newest is not None else None, "moved": moved,
                      "free_gb": _free_gb(dest), "drive": drive_state}
            _write_status(dest, status)
            return status


def status_line(dest=None, wake=False, now=None):
    """In --wake mode omit only fresh successes without cleanup warnings."""
    path = (Path(dest) if dest is not None else default_dest()) / "status.json"
    if not path.exists():
        return "backup: no run yet"
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(st, dict) or "ok" not in st:
            return "backup: status unreadable"
    except (OSError, ValueError):
        return "backup: status unreadable"

    warnings = st.get("warnings") or []
    warning = f" (cleanup warning: {warnings[0]})" if warnings else ""
    if not st.get("ok"):
        step = st.get("step") or "unknown"
        err = (st.get("errors") or ["unknown error"])[0]
        return f"backup: FAILED at the {step} step: {err}{warning}"

    now_ts = time.time() if now is None else now
    now_dt = datetime.fromtimestamp(now_ts)
    when_s = st.get("when") or ""
    age_s = None
    when_label = when_s or "?"
    try:
        dt = datetime.fromisoformat(when_s)
        age_s = max(0.0, now_ts - dt.timestamp())
        when_label = f"{dt.strftime('%H:%M')} today" if dt.date() == now_dt.date() else dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        pass

    stale = age_s is None or age_s > STALE_S
    if wake and not stale and not warnings:
        return None

    drive = st.get("drive") or "unknown"
    drive_str = "Drive ok" if drive == "ok" else f"Drive: {drive}"
    moved_n = sum(st.get("moved", {}).values()) if isinstance(st.get("moved"), dict) else 0
    stale_note = f" (STALE, {int(age_s // 3600)}h ago)" if stale and age_s is not None else ""
    return f"backup: last good {when_label}{stale_note}, {drive_str}, moved {moved_n} out{warning}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("run", "status"), default="run")
    ap.add_argument("--root", help="trainworld/ folder (default: main tree)")
    ap.add_argument("--dest", help="local backup folder (default: %%USERPROFILE%%\\backups\\trainworld)")
    ap.add_argument("--remote", default=DEFAULT_REMOTE, help="rclone remote or local folder (default: gdrive:trainworld-backup)")
    ap.add_argument("--wake", action="store_true", help="with status: omit fresh successes without warnings")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        line = status_line(a.dest, wake=a.wake)
        if line:
            print(line)
        return 0
    res = run(a.root, a.dest, a.remote)
    if res.get("step") == "lock":
        print(f"backup: skipped ({res['errors'][0]})")
        return 1
    print(status_line(a.dest))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
