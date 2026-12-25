"""T-786: cross-process locks on the files several runners and tools share, so two runners never
lose each other's edits (docs/world-run.md, Running the pipeline).

    with shared_lock.held("registry", "register.py"):   read, change and write the file
        ...

One lock file per name in data/work/world_run/locks/ (a scratch tree's own under --root); the OS
lock goes when its process dies, so a crash leaves nothing to clean up. A lock is re-entrant within
a process (register.py holds "registry" and calls market_zones.main, which takes it too). Names in
use, always taken in this order when nested:

    backup          nightly world-data backup (tools/ops/nightly_backup.py; non-blocking)
    extract-<name>  a Geofabrik extract, for a whole region (one run reads and deletes it)
    osm-open        osm_features' GDAL reader opening, while it waits for free commit for its node index (T-1080)
    packs           a joint solve (it waits for every gate-<batch> to go; no gate starts while held)
    gate-<batch>    a region's gate, snapshot to verdicts (gates of several runs overlap)
    registry        registry.json, market-rows.json, data/work/market_rows.json, the .market.json files
    plan            world_plan.json
    made            data/work/world_run/made.json
    batch-<batch>   held by a run for its life: its claimed rows are live while it is held
    sea             osm_water's coastline FlatGeobuf, while one process makes it from the zip
    wikidata-cache  data/raw/tier0/wikidata_students.json and wikidata_parents.json, read, merged and written (T-3217)
    overpass        realnet query, from checking for a slot through the final response
    rebuildq        notes/rebuildq.json and data/work/rebuildq/state.json (tools/rebuildq.py); rebuildq-runner: held by its one runner
    master-tests    data/work/master-tests.json (tools/master_tests.py)
    sim-cache       %TEMP%/tw-sim-cache/<tree-id>/ creation and pruning (simbin.freeze_sim, T-6175)
"""
import contextlib
import datetime
import glob
import json
import os
import sys
import threading
import time
from pathlib import Path

import checkout  # noqa: E402  (beside this file, so on the path that found it)

if str(checkout.TOOLS) not in sys.path:
    sys.path.append(str(checkout.TOOLS))
try:
    import twpaths  # noqa: E402
except ImportError:  # an AWS wave's bundle ships no tools/: only the swap helpers are used there
    twpaths = None

WAIT_SAY_S = 5.0

_guard = threading.Lock()
_mine = {}  # path -> [RLock, depth, fd]


def _dir(root):
    if root is None and twpaths is None:
        raise RuntimeError(f"no tools/twpaths.py in {checkout.TOOLS}, so the shared locks' folder is unknown: pass root")
    return Path(root or twpaths.tree()) / "data/work/world_run/locks"


def _try(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _free(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


def who(name, root=None):
    """What the holder wrote when it took the lock, or None."""
    try:
        return json.loads((_dir(root) / f"{name}.who").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def held(name, what="", root=None, say=print):
    """Hold lock `name` (waiting for it) for the block."""
    path = str(_dir(root) / f"{name}.lock")
    with _guard:
        ent = _mine.setdefault(path, [threading.RLock(), 0, None])
    ent[0].acquire()
    try:
        if ent[1] == 0:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT)  # never truncates (a lock probe must not)
            t0, said = time.time(), False
            while not _try(fd):
                if not said and time.time() - t0 > WAIT_SAY_S:
                    w = who(name, root) or {}
                    say(f"    waiting for the {name} lock (held by pid {w.get('pid')}: {w.get('what')}, since {w.get('since')})")
                    said = True
                time.sleep(0.5)
            if said:
                say(f"    took the {name} lock after {time.time() - t0:.0f} s")
            ent[2] = fd
            try:
                tmp = Path(path).with_suffix(f".who.{os.getpid()}")
                tmp.write_text(json.dumps({"pid": os.getpid(), "what": what,
                                           "since": datetime.datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
                os.replace(tmp, Path(path).with_suffix(".who"))
            except OSError:
                pass  # only a note for whoever waits
        ent[1] += 1
        try:
            yield
        finally:
            ent[1] -= 1
            if ent[1] == 0:
                fd, ent[2] = ent[2], None
                _free(fd)
                os.close(fd)
    finally:
        ent[0].release()


def is_held(name, root=None):
    """Whether another process holds lock `name` now (a run's batch lock: its claims are live)."""
    path = _dir(root) / f"{name}.lock"
    if not path.exists():
        return False
    try:
        fd = os.open(str(path), os.O_RDWR)
    except OSError:
        return False
    try:
        if _try(fd):
            _free(fd)
            return False
        return True
    finally:
        os.close(fd)


def live_locks(root=None):
    """[(name, who_dict)] for every lock currently held under `root`, sorted by name."""
    d = _dir(root)
    if not d.is_dir():
        return []
    return [(p.stem, who(p.stem, root=root) or {}) for p in sorted(d.glob("*.lock")) if is_held(p.stem, root=root)]


_NO_POSIX_RENAME = {1, 50, 87}  # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED, ERROR_INVALID_PARAMETER: the volume lacks the flag


def _posix_rename(part, path):
    """T-6185: rename `part` over `path` with POSIX semantics (FileRenameInfoEx), so a reader that shares delete (Node,
    Rust, a dev server's stream, leaked or not) keeps the old file and never refuses the swap; a plain os.replace is
    refused by any open handle on the name. Falls back to os.replace where the volume lacks the flag (not NTFS)."""
    import ctypes
    import ctypes.wintypes as w
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = w.HANDLE
    k32.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    k32.SetFileInformationByHandle.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    k32.CloseHandle.argtypes = [w.HANDLE]
    target = os.path.abspath(path)

    class RenameInfoEx(ctypes.Structure):  # FILE_RENAME_INFO with a Flags field; ctypes pads after it on x64
        _fields_ = [("Flags", w.DWORD), ("RootDirectory", w.HANDLE), ("FileNameLength", w.DWORD),
                    ("FileName", w.WCHAR * (len(target) + 1))]

    # DELETE, share all, OPEN_EXISTING; FILE_FLAG_OPEN_REPARSE_POINT so a symlinked part moves the link, as os.replace does
    h = k32.CreateFileW(os.path.abspath(part), 0x00010000, 7, None, 3, 0x00200000, None)
    if h is None or h == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        info = RenameInfoEx(0x1 | 0x2, None, len(target) * 2, target)  # REPLACE_IF_EXISTS | POSIX_SEMANTICS
        ok = k32.SetFileInformationByHandle(h, 22, ctypes.byref(info), ctypes.sizeof(info))  # FileRenameInfoEx
        err = 0 if ok else ctypes.get_last_error()
    finally:
        k32.CloseHandle(h)  # before any retry or fallback: this handle would refuse them
    if err in _NO_POSIX_RENAME:
        os.replace(part, path)
    elif err:
        raise ctypes.WinError(err)


def _swap(part, path):
    if os.name == "nt":
        _posix_rename(part, path)
    else:
        os.replace(part, path)


def replace_atomic(part, path):
    """The one swap of a finished file `part` over `path` (docs/world-run.md, the writers' rule). Readers mid-read keep
    the old file; later opens get the new one. On NTFS only a Python open() of `path` itself (no FILE_SHARE_DELETE, one
    read long) or a memory map of it can refuse, so that is retried for 20 s. Elsewhere it is a plain os.replace, which
    any open handle on `path` refuses. Files only: a folder goes to a fresh name with publish_dir."""
    if os.path.isdir(part):
        raise IsADirectoryError(f"{part} is a folder: publish it to a fresh name with shared_lock.publish_dir")
    for k in range(80):
        try:
            _swap(part, path)
            return
        except PermissionError:
            if k == 79:
                raise
            time.sleep(0.25)


def publish_dir(part, dest):
    """Move the finished folder `part` to `dest`, a name that must not exist yet. Windows refuses to rename a folder
    while any file under it is open, so a folder is never swapped over a live name; nothing can hold files under a
    name that does not exist yet."""
    if os.path.lexists(dest):
        raise FileExistsError(f"{dest} exists: a folder is published only to a fresh name")
    os.replace(part, dest)


def _sweep_stale_parts(path, suffix):
    """Remove orphaned side files for `path` left behind by dead processes (e.g. a hard kill)."""
    prefix = f"{path.name}."
    tail = f".part{suffix}"
    me = os.getpid()
    for sib in path.parent.glob(f"{glob.escape(prefix)}*{glob.escape(tail)}"):
        mid = sib.name[len(prefix):-len(tail)]
        pid_s = mid.split(".", 1)[0]
        if pid_s.isdigit():
            pid = int(pid_s)
            if pid != me and not pid_alive(pid):
                try:
                    sib.unlink(missing_ok=True)
                except OSError:
                    pass


@contextlib.contextmanager
def staged(path, suffix=""):
    """Yield a side path in `path`'s folder; swap it in with replace_atomic on clean exit, or remove it on error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _sweep_stale_parts(path, suffix)
    part = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part{suffix}")
    try:
        yield part
        replace_atomic(part, path)
    except BaseException:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_atomic(path, data):
    """Write a text or binary file whole or not at all, so a reader never sees half of it; swapped in by
    replace_atomic, so a reader holding the old file keeps it."""
    with staged(path) as part:
        if isinstance(data, (bytes, bytearray, memoryview)):
            with open(part, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        else:
            with open(part, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())


def read_bytes(path):
    """A file another process may be replacing or unlinking a hard link to: tried again while Windows has it locked."""
    for k in range(40):
        try:
            with open(path, "rb") as f:
                return f.read()
        except PermissionError:
            if k == 39:
                raise
            time.sleep(0.25)


def read_json(path):
    """A JSON file another process may be replacing: tried again while Windows has it locked."""
    return json.loads(read_bytes(path).decode("utf-8"))


def pid_alive(pid, since=None):
    """Whether process `pid` runs, and with `since` started by then (the core ledger's check, cores.py at the maps root)."""
    if not pid:
        return False
    if str(checkout.MAPS) not in sys.path:
        sys.path.append(str(checkout.MAPS))
    import cores
    return cores.alive(int(pid), since=since)


def lock_file_live(path, limit_s=45 * 60):
    """A {pid, since} lock file (landing.lock, snapbuild.lock, a WASM rebuild marker) whose owner lives and that is under
    limit_s old; one being written (unreadable, under 10 s old) counts. A merge window (landing.lock with no pid) does not.
    Windows reuses ids, so the owner must have started before the file's last write. That is its mtime, not `since`: an
    owner that waits long touches its marker."""
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            written = os.fstat(f.fileno()).st_mtime  # age and pid of the one file opened: a new owner can replace it any time
            pid = json.load(f).get("pid")
    except FileNotFoundError:
        return False
    except (ValueError, AttributeError):
        return time.time() - written < 10
    except OSError:
        try:
            return time.time() - path.stat().st_mtime < 10
        except OSError:
            return False
    return time.time() - written <= limit_s and pid_alive(pid, written)


def wait_landing(root, say=None):
    lock = Path(root) / "data/work/landing.lock"
    said = False
    while lock_file_live(lock):
        if not said:
            (say or (lambda m: print(m, flush=True)))("    a landing is under way: waiting")
            said = True
        time.sleep(5)


def app_busy(root):
    """T-4571, T-4881: why root's app/ is not fit to read now, or None. checks/agent-tree.mjs holds data/work/landing.lock from
    before a landing's merge until its commit is in, and a process whose landing changed sim/ keeps
    data/work/wasm-rebuild/<pid>.json until it has rebuilt the main tree's WASM (the same rule as its wasmMarkers)."""
    work = Path(root) / "data/work"
    if lock_file_live(work / "landing.lock"):
        return "a landing is under way"
    owed = sorted(p.stem for p in (work / "wasm-rebuild").glob("*.json") if p.stem.isdigit() and lock_file_live(p))
    if owed:
        return f"the main tree's WASM is being rebuilt (pid {', '.join(owed)})"
    return None


def wait_app(root, say=None):
    """Waits while app_busy(root) gives a reason (readers of the main tree's app/ and WASM: a gate's app/ copy, the corridor
    file, freeze.py build of the main tree); says each reason once."""
    said = None
    while True:
        why = app_busy(root)
        if why is None:
            return
        if why != said:
            (say or (lambda m: print(m, flush=True)))(f"    {why}: waiting before reading app/")
            said = why
        time.sleep(5)
