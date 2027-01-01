"""Decides when a long job may start, so jobs from every project share this computer's cores and memory.

    python cores.py list
    python cores.py claim 6 religiondots-build --pid 12345 "python build.py --jobs N"
    python cores.py release religiondots-build
    python cores.py cap          # show the cap
    python cores.py cap 12       # set it (1-16); default 10

Nobody reserves cores.  The cap says how many cores jobs may use, counted from the top; the rest are Anita's
(job_cores).  Every job may run on all of the job cores, and Windows shares them out.  A job only waits to start, until
the job cores have room for it by measurement:

    room = job cores - how busy they were over the last 20 s or more - the full number of every claim under 60 s old

After its first minute a claim's number holds nothing back: what the job uses shows in the measurement.  Memory has to
have room too: KEEP_FREE_GB stays free, counting JOB_GB for this job and for each one under 60 s old.  With no other job
alive the first in line always starts, and it also starts while the jobs alive and it ask for MIN_JOBS cores or fewer
together, or programs that claim nothing could stop all work.  Where the cores can't be measured
(Linux), every claim counts in full for its whole life.

If fewer than n cores have room it prints one line ("waiting for 8 cores: 9 of 14 busy") and re-checks every few seconds
until they do, then prints the number granted as its last line (the waiting line goes to stderr), so a script can read it:

    jobs=$(python cores.py claim 8 mybuild --pid $$ | tail -n 1)

    --min m        take fewer than asked: granted once there is room for m (then min(n, room)).
                   Default m = n.  Size --jobs or workers to the number printed.
    --timeout s    give up after s seconds (default 1800): prints why on stderr, exits 2, claims
                   nothing.  Always check the exit code.
    --timeout 0    do not wait: grant or fail at once.
    --timeout owner  wait while the process named by --pid lives.
    --first        wait ahead of every other waiting claim (a landing's run).
    --alone mask   the claim has these cores to itself (a timing run, trainworld/tools/ops/bench_hold.ps1, which also
                   moves everything else off them): they stop counting as job cores while it lives.

Room goes to whoever has waited longest: a claim starts only if every older waiting claim's need still fits
afterwards.  A nested claim waits behind nobody, and one waiting on a full pool (not on room) holds nobody back.  A
name that asks again within 2 minutes of giving up keeps its first waiting time.

A claim never waits on itself: the claim being replaced (same name) is left out and is replaced
rather than nested into, even if an ancestor holds that name.  A claim whose process (--pid, else
this one) descends from a process holding a differently named claim is inside that claim: it is
granted that claim's count at once and adds nothing to the ledger (unless it enters a pool its
enclosing claim is not in, in which case it is capped to the pool and recorded as nested so the
pool counts it without double-counting it), so its release finds nothing.

A claim that has to wait is listed in cores-waiting.json beside the ledger (name, cores, the waiting
process's pid) until it is granted or gives up (then 2 minutes as a row with no pid: its place), so a filler of spare cores (trainworld/tools/rebuildq.py)
can see that someone wants cores and start nothing new.  `list` prints each as "waiting for n: name".

Pools: `--pool <name>` or `TW_CORE_POOL` in the environment (e.g. `world`) tags the claim with that pool
and caps it under POOLS (6 cores for `world`, T-5935), by the claims' numbers for their whole life; an
unknown pool name is refused.  A claim with no pool behaves without any pool cap.  When `--pid` is omitted
and `TW_CLAIM_PID` names an ancestor pid (set by an agent launcher), the claim is recorded under that pid so
child claims nest inside it via `enclosing()`.  `list` shows each claim's `[pool]` and active pool totals.

Nothing is enforced on any process; this is a promise between agents.  A claim whose process (pid and start time) is gone is dropped on the next call, so
a job that dies needs no one to release it.  Claiming a name that already exists replaces that claim.  A claim made
without --pid is dropped after 6 hours, so a detached job must pass --pid.

The ledger is cores.json at the maps root (trainworld/tools/twpaths.py, asked at each use; a test gets its own), also
from a worktree's or .tw-snap's copy of this file (win_pin.py reads its cap there too).  Standard library only.
"""
import json
import math
import os
import pathlib
import re
import runpy
import sys
import time

sys.path.append(str(pathlib.Path(os.path.abspath(__file__)).parent / "trainworld" / "tools"))
import twpaths  # noqa: E402


def ledger_path():
    return twpaths.ledgers()["cores"]


def waiting_path():
    # Its own file, not a key in the ledger: an older copy of this script rewrites the ledger with only the keys it knows.
    return twpaths.ledgers()["waiting"]


MACHINE = 16
DEFAULT_CAP = 10
NO_PID_HOURS = 6
NEW_S = 60                      # a claim's number counts in full this long; then the measurement shows the job
SAMPLE_S = 20                   # least time a measurement covers when an earlier call left its counters
STALE_S = 120                   # counters older than this say too little about now
FRESH_S = 2                     # how long a call measures when it has no such counters
MIN_JOBS = 8                    # cores that jobs may ask for together however busy the computer is
KEEP_FREE_GB = 8                # of memory, for Anita's own programs
JOB_GB = 5                      # what a job may grow to: checks take 2.4-5.2 GB, Rust builds 2.4-4.9 (notes/T-7931-plan.md)
IN_USE = "in-use"
LOCK_WAIT_S = 45                # longer than LOCK_STALE_S, so a call outlasts a lock left behind
LOCK_STALE_S = 30
GAVE_UP_S = 120                 # how long a claim that gave up keeps its place
POOL_ENV = "TW_CORE_POOL"
CLAIM_PID_ENV = "TW_CLAIM_PID"
POOLS = {"world": 6}            # per-pool core allowance; her 12-09: world data always gets its 6 cores


def open_process(pid):
    """(kernel32, a handle on the process or None).  Windows only."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32, k32.OpenProcess(0x1000, False, pid)     # PROCESS_QUERY_LIMITED_INFORMATION


_FILETIME_EPOCH = 11644473600   # seconds from 1601-01-01 (Windows FILETIME) to 1970-01-01 (Unix epoch)
_BOOT_TIME = None


def _linux_btime():
    global _BOOT_TIME
    if _BOOT_TIME is None:
        try:
            for line in pathlib.Path("/proc/stat").read_text().splitlines():
                if line.startswith("btime "):
                    _BOOT_TIME = int(line.split()[1])
                    break
        except (OSError, ValueError):
            return None
    return _BOOT_TIME


def born(pid):
    """Process start time as Unix epoch seconds (rounded to 0.01 s), or None when unreadable."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    info = lineage(pid)
    if not info:
        return None
    if sys.platform == "win32":
        return round(info[1] / 1e7 - _FILETIME_EPOCH, 2)
    btime = _linux_btime()
    if btime is None:
        return None
    return round(btime + info[1] / os.sysconf("SC_CLK_TCK"), 2)


def _pid_running(pid):
    """True if any process with this id is running (including one whose handle OpenProcess refuses)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32, h = open_process(pid)
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        if not h:
            # Access denied means the process exists but is not ours; anything else, it is gone.
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == 259                    # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def alive(pid, born=None, since=None):
    """True if pid is running and matches born (exact start time) or since (old record: started <= since + 2 s)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if not _pid_running(pid):
        return False
    if born is None and since is None:
        return True
    actual = globals()["born"](pid)
    if actual is None:
        return False
    if born is not None:
        try:
            return actual == round(float(born), 2)
        except (TypeError, ValueError):
            return False
    try:
        return actual <= float(since) + 2
    except (TypeError, ValueError):
        return False


def lineage(pid):
    """(parent's pid, start time) of a process, or None when it cannot be read."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32, h = open_process(pid)
        if not h:
            return None
        try:
            ntdll = ctypes.WinDLL("ntdll")
            ntdll.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                        wintypes.ULONG, ctypes.c_void_p]
            k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.c_void_p] * 4
            info = (ctypes.c_size_t * 6)()              # PROCESS_BASIC_INFORMATION; the last is the parent
            times = (ctypes.c_ulonglong * 4)()          # created, exited, kernel, user
            if ntdll.NtQueryInformationProcess(h, 0, info, ctypes.sizeof(info), None):
                return None
            if not k32.GetProcessTimes(h, *(ctypes.byref(times, 8 * i) for i in range(4))):
                return None
            return info[5], times[0]
        finally:
            k32.CloseHandle(h)
    try:
        # The name before ")" may hold spaces, so fields are counted from after it.
        fields = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    return int(fields[1]), int(fields[19])


def ancestors(pid):
    """The pids of the process's parent, that one's parent, and so on."""
    child = lineage(pid)
    while child:
        parent = lineage(child[0])
        # Windows reuses pids: a "parent" that started after its child is a stranger, and following it can loop.
        if not parent or parent[1] > child[1]:
            return
        yield child[0]
        child = parent


def job_cores(cap, total=MACHINE):
    """The cores jobs run on, counted from the top; the ones below are Anita's (never fewer than 2)."""
    if total <= 2:
        return list(range(total // 2, total))
    return list(range(max(2, min(total - 2, total - (cap or total))), total))


def core_times():
    """(idle, all) seconds of each core since the computer started, or None when they can't be read."""
    if sys.platform != "win32":
        return None
    import ctypes
    query = ctypes.WinDLL("ntdll").NtQuerySystemInformation
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
    rows, size = (ctypes.c_longlong * (6 * 64))(), ctypes.c_ulong()     # 48 bytes a core
    if query(8, rows, ctypes.sizeof(rows), ctypes.byref(size)):         # SystemProcessorPerformanceInformation
        return None
    starts = range(0, size.value // 8, 6)
    return [rows[i] / 1e7 for i in starts], [(rows[i + 1] + rows[i + 2]) / 1e7 for i in starts]     # kernel time holds idle


def busy_between(old, new):
    """How busy each core was (0-1) between two core_times(), or None when they don't follow each other (a restart)."""
    idle = [b - a for a, b in zip(old[0], new[0])]
    spent = [b - a for a, b in zip(old[1], new[1])]
    if len(old[0]) != len(new[0]) or min(idle, default=-1) < 0 or min(spent) <= 0:
        return None
    return [min(1, max(0, 1 - i / s)) for i, s in zip(idle, spent)]


def reading():
    """How busy each core has been (0-1) over the last 20 s to 2 minutes, or over 2 s taken now when no call left counters
    that recent.  None when the cores can't be measured.  Call it before Locked(): it may take those 2 s."""
    if os.environ.get(twpaths.OVERRIDE):
        return None             # a test's ledger has nothing to do with how busy the computer is
    return measure(load_path())


def load_path():
    # A name that starts with the ledger's: a worker may write only those (twpaths.writable)
    p = ledger_path()
    return p.with_name(p.name + ".load")


def measure(path):
    now, times = time.time(), core_times()
    if times is None:
        return None
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        age, busy = now - kept["t"], kept["busy"]
        if 0 <= age < SAMPLE_S and len(busy) == len(times[0]):
            return busy
        busy = busy_between(kept["times"], times) if SAMPLE_S <= age <= STALE_S else None
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        busy = None
    if busy is None:
        time.sleep(FRESH_S)
        first, now, times = times, time.time(), core_times()
        busy = busy_between(first, times)
        if busy is None:
            return None
    tmp = path.with_name(f"{path.name}.{os.getpid()}")
    try:
        tmp.write_text(json.dumps({"t": now, "times": times, "busy": busy}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:             # a sandbox, or another call reading it: the next call measures for itself
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return busy


def free_ram():
    """GB of memory free, or None when it can't be read."""
    if sys.platform != "win32" or os.environ.get(twpaths.OVERRIDE):
        return None
    import ctypes
    status = (ctypes.c_ulonglong * 8)(64)       # MEMORYSTATUSEX: its size, then the total and the available bytes
    return status[2] / 2**30 if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(status) else None


SANDBOX_REFUSED = "from inside the sandbox"


def os_lock(f):
    """Take the system's lock on an open file, without waiting; the system drops it when the process ends."""
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


class Locked:
    """Agents in different sessions claim at once; without this one write can undo another.

    Callers take the system's lock on <ledger>.oslock, then make <ledger>.lock with their pid in it.  The second is all
    that copies of this script from before 12-25 know, and they leave it empty.  So a pid found there under the system's
    lock was left by a process that has ended."""
    def __enter__(self):
        p = ledger_path()
        self.path = p.with_name(p.name + ".lock")
        end = time.monotonic() + LOCK_WAIT_S
        try:
            self.guard = open(p.with_name(p.name + ".oslock"), "ab")
        except OSError:             # a sandbox that can't write here: making the lock below says so
            self.guard = None
        try:
            self.take(end)
        except BaseException:       # an importer may catch the exit and live on: it must not keep the lock
            if self.guard:
                self.guard.close()
            raise

    def take(self, end):
        while self.guard and not os_lock(self.guard):
            if time.monotonic() >= end:
                self.give_up()
            time.sleep(0.05)
        denied = 0
        while time.monotonic() < end:
            missing_denied = False
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    if self.guard:
                        os.write(fd, str(os.getpid()).encode("ascii"))
                finally:
                    os.close(fd)
                return
            except FileExistsError:
                pass
            except PermissionError:    # Windows: EACCES while another caller's lock is being deleted, or sandbox refusal
                missing_denied = bool(os.environ.get(twpaths.SANDBOXED_RUN)) and not self.path.exists()
            denied = denied + 1 if missing_denied else 0
            if denied >= 20:           # ~2 s in a row (0.1 s apart): real sandbox refusal, not pending delete
                tree = pathlib.Path(twpaths.worker_tree()).name
                owner = f" ({tree})" if tree else ""
                sys.exit(
                    f"cannot create {self.path} {SANDBOX_REFUSED}: run cores.py or agent_cargo.py "
                    "as a command of its own (no chaining with ; | &&, no script block, and no bare --). "
                    f"Claim and release under your tree's name{owner}. "
                    "agent_cargo.py test takes --ignored, --nocapture, --save and --secs with no bare --."
                )
            try:
                left = self.guard and self.path.stat().st_size
                if left or time.time() - self.path.stat().st_mtime > LOCK_STALE_S:
                    self.path.unlink(missing_ok=True)
                    continue
            except (FileNotFoundError, PermissionError):
                pass
            time.sleep(0.1)
        self.give_up()

    def give_up(self):
        sys.exit(f"{self.path} has been held for {LOCK_WAIT_S} s; delete it if nothing is claiming")

    def __exit__(self, *exc):
        try:
            for _ in range(20):
                try:
                    return self.path.unlink(missing_ok=True)
                except PermissionError:     # Windows: something has it open; if it stays, the next call removes it
                    time.sleep(0.05)
        finally:
            if self.guard:
                self.guard.close()


def load():
    """(cap, claims) from cores.json; defaults if it is missing or half-written."""
    try:
        data = json.loads(ledger_path().read_text(encoding="utf-8"))
        cap = int(data.get("cap", DEFAULT_CAP))
        return cap, [c for c in data.get("claims", []) if isinstance(c, dict) and "name" in c and c["name"] != IN_USE]
    except (OSError, ValueError, TypeError, AttributeError):
        return DEFAULT_CAP, []


def in_use(cap, claims, busy):
    """A row for copies of this script from before T-7931, which add up the rows' cores: it makes their sum cap - room.
    They drop a row with no pid after 6 hours, so its time makes them drop it 5 minutes after the last new copy wrote it."""
    return {"name": IN_USE, "cores": cap - room(cap, claims, busy) - claimed(claims), "pid": None,
            "note": "measured, for older copies of cores.py", "t": int(time.time()) - NO_PID_HOURS * 3600 + 300}


def save(cap, claims, busy=None):
    if busy is not None:
        for c in claims:
            c.pop("idle", None)         # an older copy leaves a row marked idle out of its sum
        claims = claims + [in_use(cap, claims, busy)]
    ledger = ledger_path()
    tmp = ledger.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"cap": cap, "claims": claims}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for _ in range(20):
        try:
            return os.replace(tmp, ledger)
        except PermissionError:         # Windows: another call is reading it this instant
            time.sleep(0.05)
    os.replace(tmp, ledger)


def prune(claims):
    """(kept, dropped): claims whose process has ended, or that had no PID and are old."""
    kept, dropped = [], []
    now = time.time()
    for c in claims:
        pid = c.get("pid")
        ok = alive(int(pid), born=c.get("born"), since=c.get("t")) if pid else now - c.get("t", 0) < NO_PID_HOURS * 3600
        (kept if ok else dropped).append(c)
    return kept, dropped


def load_waiting_file():
    try:
        rows = json.loads(waiting_path().read_text(encoding="utf-8"))
        return [w for w in rows if isinstance(w, dict)]
    except (OSError, ValueError, TypeError):
        return []


def load_waiting():
    """Claims waiting now, their dead waiters dropped.  Read under Locked() when it is to be written back."""
    return [w for w in load_waiting_file()
            if w.get("pid") and alive(int(w["pid"]), born=w.get("born"), since=w.get("t"))]


def load_gave_up():
    """{name: row} of claims that gave up lately.  No "pid" in them, so nothing takes one for a waiter."""
    now = time.time()
    return {w["name"]: w for w in load_waiting_file() if not w.get("pid") and now - w.get("gave_up", 0) < GAVE_UP_S}


def save_waiting(rows):
    if rows == load_waiting_file():
        return      # the ledger is polled every few seconds while a claim waits
    waiting = waiting_path()
    if not rows:
        waiting.unlink(missing_ok=True)
        return
    tmp = waiting.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, waiting)


def my_waiting(rows, name):
    return next((w for w in rows if w["pid"] == os.getpid() and w["name"] == name), None)


def set_waiting(name, cores, on, **tags):
    """Mark (on, with its pool, first and nested tags) or unmark this process's claim as waiting.  Call under Locked()."""
    rows, gone = load_waiting(), load_gave_up()
    mine = my_waiting(rows, name)
    was = mine or gone.pop(name, None)
    if on:
        row = {"name": name, "cores": cores, "pid": os.getpid(), "t": was["t"] if was else round(time.time(), 3)}
        b = born(os.getpid())
        if b is not None:
            row["born"] = b
        row.update((k, v) for k, v in tags.items() if v)
        if mine:
            rows[rows.index(mine)] = row
        else:
            rows.append(row)
    elif mine:
        rows.remove(mine)
    gone.pop(name, None)
    save_waiting(rows + list(gone.values()))


def give_up(name):
    """Unmark this process's claim, keeping its waiting time for a retry.  Call under Locked()."""
    mine = my_waiting(load_waiting(), name)
    set_waiting(name, 0, False)
    if mine:
        save_waiting(load_waiting_file() + [{"name": name, "t": mine["t"], "gave_up": round(time.time(), 3)}])


def queue_place(w):
    return not w.get("first"), w.get("t", 0), w.get("pid", 0)


def ahead(claims, others, name, first):
    """(cores, {pool: cores}) to leave for the claims waiting ahead of `name`; `others` are all claims but its own."""
    rows = load_waiting()
    was = min((w for w in rows if w["name"] == name), key=queue_place, default=None) or load_gave_up().get(name)
    place = not first, was["t"] if was else float("inf"), os.getpid()
    total, pools = 0, {}
    for w in sorted(rows, key=queue_place):
        if w["name"] == name or queue_place(w) >= place:
            continue
        need, pool = w["cores"], w.get("pool")
        own = [c for c in claims if c["name"] == w["name"]]     # a resize: it needs only what it adds
        if pool in POOLS:
            if need - claimed(own, pool) > POOLS[pool] - claimed(others, pool) - pools.get(pool, 0):
                continue            # waiting on its pool, not on room
            pools[pool] = pools.get(pool, 0) + max(0, need - claimed(own, pool))
        if not w.get("nested"):
            total += max(0, need - claimed(own))
    return total, pools


def cores_of(claims):
    return sum(int(c.get("cores", 0)) for c in claims)


def claimed(claims, pool=None):
    """The sum of the claims' numbers, or of a pool's."""
    return cores_of(c for c in claims if (c.get("pool") == pool if pool else not c.get("nested")))


def is_new(c):
    """Whether a job started too recently for the measurement to show what it uses."""
    return time.time() - c.get("t", 0) < NEW_S and not c.get("nested")


def shared_cores(cap, claims, total):
    """The job cores that no timing run has to itself."""
    alone = 0
    for c in claims:
        alone |= c.get("alone", 0)
    return [i for i in job_cores(cap, total) if not alone >> i & 1]


def room(cap, claims, busy):
    """Whole cores a new job could use now; below 0 when too much has just started. `busy` is reading()'s."""
    if busy is None:
        return cap - claimed(claims)
    cores = shared_cores(cap, claims, len(busy))
    new = cores_of(c for c in claims if is_new(c) and not c.get("alone"))
    return min(cap, math.floor(len(cores) - sum(busy[i] for i in cores) - new))


def refusal(cap, claims, need, busy, kept=0):
    """Why a job that needs `need` cores can't start now beside `claims`, or None. `kept`: cores left for older waiters."""
    others = [c for c in claims if c.get("pid") or is_new(c) or busy is None]
    if not others and not kept:
        return None
    free = room(cap, claims, busy)
    if free - kept < need and (kept or claimed(others) + need > min(MIN_JOBS, cap)):
        longer = f", {kept} kept for claims waiting longer" if kept else ""
        if busy is None:
            return f"waiting for {need} cores: cap {cap}, claimed {claimed(claims)}{longer}"
        shared = len(shared_cores(cap, claims, len(busy)))
        return f"waiting for {need} cores: {shared - free} of {shared} busy{longer}"
    ram, wanted = free_ram(), KEEP_FREE_GB + JOB_GB * (1 + sum(map(is_new, others)))
    if ram is not None and ram < wanted:
        return f"waiting for memory: {ram:.0f} GB free, {wanted} needed"
    return None


def claim_pid(pid, pool, chain):
    """The pid to record on a claim: explicit --pid, else TW_CLAIM_PID for pooled claims when in chain."""
    if pid is not None:
        return pid
    if pool is None:
        return None
    raw = os.environ.get(CLAIM_PID_ENV, "").strip()
    return int(raw) if raw.isdigit() and int(raw) in chain else None


def enclosing(claims, pid, chain=None):
    """The claims of the nearest ancestor of pid that holds any."""
    for up in (ancestors(pid) if chain is None else chain):
        held = [c for c in claims if c.get("pid") == up]
        if held:
            return held
    return []


def age(c):
    s = max(0, int(time.time() - c.get("t", time.time())))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def report_pruned(dropped):
    for c in dropped:
        why = f"pid {c['pid']} is gone" if c.get("pid") else f"older than {NO_PID_HOURS} h with no pid"
        print(f"dropped {c['name']} ({c.get('cores')} cores): {why}")


def update(change):
    """Measure, lock, load, prune, let change(cap, claims, busy) edit the claims, save.  Returns what change returns."""
    busy = reading()
    with Locked():
        cap, claims = load()
        claims, dropped = prune(claims)
        report_pruned(dropped)
        result = change(cap, claims, busy)
        save(cap, claims, busy)
    return result


def cmd_list():
    def change(cap, claims, busy):
        for c in claims:
            pid = f"pid {c['pid']}" if c.get("pid") else "no pid"
            pool = f"[{c['pool']}] " if c.get("pool") else ""
            new = "just started: " if busy is not None and is_new(c) else ""
            print(f"{c['name']:24} {c['cores']:>2} {'core ' if c['cores'] == 1 else 'cores'} {pid:12} {age(c):>7}  {pool}{new}{c.get('note', '')}")
        if not claims:
            print("no claims")
        for w in sorted(load_waiting(), key=queue_place):
            print(f"waiting for {w['cores']}: {w['name']} (pid {w['pid']}, {age(w)})")
        pools = "".join(f", {p} {claimed(claims, p)}/{lim}" for p, lim in POOLS.items() if claimed(claims, p))
        # The board, tasks.py and handoff.py read this line. Its "claimed" is every core in use, claimed or not
        free = room(cap, claims, busy)
        print(f"claimed {cap - free} of cap {cap} (machine {MACHINE}), free {max(0, free)}{pools}")
    update(change)


def cmd_claim(n, name, pid, note, low, timeout, pool=None, first=False, alone=0):
    pool = (pool if pool is not None else os.environ.get(POOL_ENV, "")).strip() or None
    if pool is not None and pool not in POOLS:
        sys.exit(f"unknown pool {pool!r}; known: {', '.join(sorted(POOLS))}")
    pool_cap = POOLS.get(pool)

    def change(cap, claims, busy):
        chain = list(ancestors(pid or os.getpid()))
        record_pid = claim_pid(pid, pool, chain)
        others = [c for c in claims if c["name"] != name]     # a claim never waits on its own
        outer = enclosing(others, pid or os.getpid(), chain)
        if pid is None and record_pid is not None:            # separate hand claims from a worker never nest in each other
            outer = [c for c in outer if c.get("pid") != record_pid]
        if outer and (pool_cap is None or all(c.get("pool") == pool for c in outer)):
            print(f"inside the claim of {', '.join(c['name'] for c in outer)}: no claim of its own")
            return cores_of(outer), None
        nested = bool(outer)
        want = min(n, cap) if pool_cap is None else min(n, cap, pool_cap)
        if nested:
            want = min(want, cores_of(outer))
        need = min(low, want)
        kept, kept_pools = (0, {}) if nested else ahead(claims, others, name, first)
        why = None if nested else refusal(cap, others, need, busy, kept)
        pool_held = claimed(others, pool) if pool_cap is not None else 0
        pool_free = pool_cap - pool_held - kept_pools.get(pool, 0) if pool_cap is not None else want
        if why is None and pool_free < need:
            why = f"waiting for {need} cores: pool {pool} cap {pool_cap}, claimed {pool_held}"
        if why:
            set_waiting(name, need, True, pool=pool, first=first, nested=nested)
            return None, why
        set_waiting(name, need, False)
        free = cores_of(outer) if nested else max(need, room(cap, others, busy) - kept)
        granted = min(want, free, pool_free)
        entry = {"name": name, "cores": granted, "pid": record_pid, "note": note, "t": int(time.time())}
        if record_pid:
            b = born(record_pid)
            if b is not None:
                entry["born"] = b
        if pool:
            entry["pool"] = pool
        if nested:
            entry["nested"] = True
        if alone:
            entry["alone"] = alone
        claims[:] = others + [entry]
        if granted < n:
            if pool_free < min(want, free):
                print(f"asked for {n}, pool {pool} cap is {pool_cap} and others hold {pool_held}: granted {granted}")
            else:
                print(f"asked for {n}, cap is {cap} with room for {free}: granted {granted}")
        return granted, None
    start = last_said = time.time()
    owner = born(pid) if timeout == float("inf") else None
    said = None                 # the reason without its numbers, which change at every look
    while True:
        if timeout == float("inf") and not alive(pid, born=owner):
            with Locked():
                set_waiting(name, 0, False)
            sys.exit(2)
        granted, why = update(change)
        if granted is not None:
            print(granted)
            return
        if re.sub(r"\d+", "", why) != said or time.time() - last_said > 300:
            print(why, file=sys.stderr, flush=True)       # stdout stays the number alone
            said, last_said = re.sub(r"\d+", "", why), time.time()
        if time.time() - start >= timeout:
            with Locked():
                give_up(name)
            print(f"cores.py: {name} gave up after {int(time.time() - start)} s, {why}; nothing claimed",
                  file=sys.stderr)
            sys.exit(2)
        time.sleep(min(3, max(0.1, timeout - (time.time() - start))))


def cmd_total():
    # Benchmarks in trees from before T-7931 run this and stop on another exit code
    def change(cap, claims, busy):
        print(f"claimed {cap - room(cap, claims, busy)} of cap {cap}")
    update(change)


def cmd_release(name):
    def change(cap, claims, busy):
        kept = [c for c in claims if c["name"] != name]
        if len(kept) == len(claims):
            print(f"{name} has no claim")
        else:
            print(f"released {name}")
        claims[:] = kept
    update(change)


def cmd_cap(n):
    if n is None:
        def change(cap, claims, busy):
            print(cap)
        return update(change)
    if not 1 <= n <= MACHINE:
        sys.exit(f"cap must be 1-{MACHINE}")

    busy = reading()
    with Locked():
        old, claims = load()
        claims, dropped = prune(claims)
        report_pruned(dropped)
        print(f"cap {old} -> {n}")
        save(n, claims, busy)


def number(text, what):
    try:
        return int(text, 0)
    except ValueError:
        sys.exit(f"{what} must be a whole number, got {text!r}")


def main():
    args = sys.argv[1:]
    pid = None
    if "--pid" in args:               # may sit anywhere, so the note can follow it
        i = args.index("--pid")
        if i + 1 >= len(args):
            sys.exit("--pid needs a process id")
        pid = number(args[i + 1], "--pid")
        del args[i:i + 2]
    pool = None
    if "--pool" in args:
        i = args.index("--pool")
        if i + 1 >= len(args):
            sys.exit("--pool needs a name")
        pool = args[i + 1]
        del args[i:i + 2]
    first = "--first" in args
    if first:
        args.remove("--first")
    opts = {}
    for flag in ("--min", "--timeout", "--since", "--alone"):
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                sys.exit(f"{flag} needs a number")
            if flag == "--timeout" and args[i + 1] == "owner":
                if not pid:
                    sys.exit("--timeout owner needs --pid")
                opts[flag] = float("inf")
            else:
                opts[flag] = number(args[i + 1], flag)
            del args[i:i + 2]
    if args == ["list"] and pid is None:
        return cmd_list()
    if args == ["total"]:
        return cmd_total()
    if args[:1] == ["claim"] and len(args) in (3, 4):
        n = number(args[1], "cores")
        if n < 1:
            sys.exit("claim at least 1 core")
        low = opts.get("--min", n)
        if low < 1:
            sys.exit("--min is at least 1")
        return cmd_claim(n, args[2], pid, args[3] if len(args) == 4 else "", low, opts.get("--timeout", 1800),
                         pool=pool, first=first, alone=opts.get("--alone", 0))
    if args[:1] == ["release"] and len(args) == 2:
        return cmd_release(args[1])
    if args[:1] == ["cap"] and len(args) in (1, 2):
        return cmd_cap(number(args[1], "cap") if len(args) == 2 else None)
    sys.exit(__doc__)


def shared_copy():
    """The cores.py beside the ledger when this file is another tree's copy, else None. Everyone waits in one queue, so one program has to
    decide it: an older copy at the head, on older rules, held up everyone behind it."""
    main_copy = ledger_path().parent / "cores.py"
    if main_copy.is_file() and not os.path.samefile(main_copy, __file__):
        return main_copy
    return None


if __name__ == "__main__":
    other = shared_copy()
    if other:
        sys.path[0] = str(other.parent)
        sys.argv[0] = str(other)
        runpy.run_path(str(other), run_name="__main__")
    else:
        main()
