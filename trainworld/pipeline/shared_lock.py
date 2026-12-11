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
    rebuildq        data/work/rebuildq/state.json (tools/rebuildq.py); rebuildq-runner: held by its one runner
    sim-cache       %TEMP%/tw-sim-cache/<tree-id>/ creation and pruning (simbin.freeze_sim, T-6175)
    sim-build-<key> building the cached rates test binary for sim content key `<key>` (simbin.build_everyday, T-6175)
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

CHECKOUT = Path(__file__).resolve().parents[2]   # this file's checkout: code (cores.py, tools/twpaths.py), never data
sys.path.append(str(CHECKOUT / "trainworld" / "tools"))
import twpaths  # noqa: E402

WAIT_SAY_S = 5.0

_guard = threading.Lock()
_mine = {}  # path -> [RLock, depth, fd]


def _dir(root):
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


def replace_atomic(part, path):
    """Swap `part` into `path` with os.replace, retrying briefly while Windows has `path` open."""
    for k in range(80):
        try:
            os.replace(part, path)
            return
        except PermissionError:
            if k == 79:
                raise
            time.sleep(0.25)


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
    """Yield a side path in `path`'s folder; swap it in with os.replace on clean exit, or remove it on error."""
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
    """Write a text or binary file whole or not at all, so a reader never sees half of it. Windows refuses the
    rename while another process has the file open; that is brief, so it is tried again."""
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


def pid_alive(pid):
    """Whether process `pid` runs (the core ledger's check, cores.py at the maps root)."""
    if not pid:
        return False
    if str(CHECKOUT) not in sys.path:
        sys.path.append(str(CHECKOUT))
    import cores
    return cores.alive(int(pid))


def lock_file_live(path, limit_s=45 * 60):
    """A {pid, since} lock file (landing.lock, snapbuild.lock, a WASM rebuild marker) whose owner lives and that is under
    limit_s old; one being written (unreadable, under 10 s old) counts. A merge window (landing.lock with no pid) does not."""
    path = Path(path)
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    try:
        pid = json.loads(path.read_text(encoding="utf-8")).get("pid")
    except FileNotFoundError:
        return False
    except (OSError, ValueError, AttributeError):
        return age < 10
    return age <= limit_s and pid_alive(pid)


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
