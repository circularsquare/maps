"""A shared ledger of CPU cores, so long jobs from different projects stay under one cap.

    python cores.py list
    python cores.py claim 6 religiondots-build --pid 12345 "python build.py --jobs N"
    python cores.py release religiondots-build
    python cores.py cap          # show the cap
    python cores.py cap 12       # set it (1-16); default 10
    python cores.py total        # exit 3 when over the cap

The machine has 16 cores.  Anita's cap is about 10 in all, every agent together, while she is
using it, and 12-15 overnight or while she is away.  Set the cap when that changes.

A claim is never granted past the cap.  If fewer than n cores are free it prints one line
("waiting for 8 cores: cap 14, claimed 14") and re-checks every few seconds until they are, then
prints the number granted as its last line (the waiting line goes to stderr), so a script can read it:

    jobs=$(python cores.py claim 8 mybuild --pid $$ | tail -n 1)

    --min m        take fewer than asked: granted once at least m are free (then min(n, free)).
                   Default m = n.  Size --jobs or workers to the number printed.
    --timeout s    give up after s seconds (default 1800): prints why on stderr, exits 2, claims
                   nothing.  Always check the exit code.
    --timeout 0    do not wait: grant or fail at once.
    --first        wait ahead of every other waiting claim (a landing's run).

Free cores go to whoever has waited longest: a claim takes cores only if every older waiting claim's need still fits
afterwards.  A nested claim waits behind nobody, and one waiting on a full pool (not on the cap) holds nobody back.  A
name that asks again within 2 minutes of giving up keeps its first waiting time.

A claim never waits on itself: the claim being replaced (same name) counts as free and is replaced
rather than nested into, even if an ancestor holds that name.  A claim whose process (--pid, else
this one) descends from a process holding a differently named claim is inside that claim: it is
granted that claim's count at once and adds nothing to the ledger (unless it enters a pool its
enclosing claim is not in, in which case it is capped to the pool and recorded as nested so the
pool counts it without double-counting the shared cap), so its release finds nothing.

A claim that has to wait is listed in cores-waiting.json beside the ledger (name, cores, the waiting
process's pid) until it is granted or gives up (then 2 minutes as a row with no pid: its place), so a filler of spare cores (trainworld/tools/rebuildq.py)
can see that someone wants cores and start nothing new.  `list` prints each as "waiting for n: name".

Pools: `--pool <name>` or `TW_CORE_POOL` in the environment (e.g. `world`) tags the claim with that pool
and caps it under POOLS (6 cores for `world`, T-5935) as well as the shared cap, under the ledger lock; an
unknown pool name is refused.  A claim with no pool behaves without any pool cap.  When `--pid` is omitted
and `TW_CLAIM_PID` names an ancestor pid (set by an agent launcher), the claim is recorded under that pid so
child claims nest inside it via `enclosing()`.  `list` shows each claim's `[pool]` and active pool totals.

    python cores.py total [--since EPOCH]   exit 0 if claimed <= cap (and, with --since, the ledger
                   was never seen over the cap since then), else exit 3: a timing run calls it
                   before and after and refuses to record a time when it fails.

Nothing is enforced on any process; this is a promise between agents.  A claim whose process (pid and start time) is gone is dropped on the next call, so
a job that dies releases its cores without anyone remembering to.  Claiming a name that already exists replaces that claim.

A claim whose processes have done nothing for 10 minutes stops counting against the cap, and counts again as soon as
they work.  Its row stays, and `list` marks it "idle 12m, not counted".  Any call measures it, at most every 30 s.

A claim made without --pid belongs to the agent session that made it: it counts while that session runs something, and
is dropped when the session ends or after 6 hours.  A detached job is not under its session, so it must pass --pid.

The ledger is cores.json at the maps root (trainworld/tools/twpaths.py, asked at each use; a test gets its own), also
from a worktree's or .tw-snap's copy of this file (checks/cores.mjs and win_pin.py read it there too).  Standard
library only.
"""
import json
import os
import pathlib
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
IDLE_S = 600                    # a claim quiet this long stops counting
SAMPLE_S = 30                   # least time between two measurements of a claim
MAX_GAP_S = 90                  # the most quiet one gap can add: nobody saw what ran in a longer one
LOCK_WAIT_S = 45                # longer than LOCK_STALE_S, so a call outlasts a lock left behind
LOCK_STALE_S = 30
GAVE_UP_S = 120                 # how long a claim that gave up keeps its place
BUSY = 0.05                     # of one core. Idle sessions read up to 0.005, working claims mostly 0.95 and up (notes/T-7551.md)
AGENTS = {"claude.exe", "agy.exe", "codex.exe"}     # their own CPU is an agent talking, not a job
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


def snapshot():
    """{pid: (parent, start time, CPU seconds, name)} of every process, or None when it can't be read."""
    if sys.platform != "win32":
        return None
    import ctypes
    import struct
    try:
        query = ctypes.WinDLL("ntdll").NtQuerySystemInformation
        query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
        size, need = 1 << 20, ctypes.c_ulong()
        for _ in range(5):
            buf = ctypes.create_string_buffer(size)
            status = query(5, buf, size, ctypes.byref(need)) & 0xFFFFFFFF       # SystemProcessInformation
            if status != 0xC0000004:                    # STATUS_INFO_LENGTH_MISMATCH: processes were added meanwhile
                break
            size = need.value + (1 << 18)
        if status:
            return None
        raw, base, at, procs = buf.raw, ctypes.addressof(buf), 0, {}
        while True:
            step = struct.unpack_from("<I", raw, at)[0]
            started, user, kernel, length, name = struct.unpack_from("<qqqH6xQ", raw, at + 32)
            pid, parent = struct.unpack_from("<QQ", raw, at + 80)
            text = raw[name - base:name - base + length].decode("utf-16-le", "replace") if name else ""
            procs[pid] = parent, started, (user + kernel) / 1e7, text.lower()
            if not step:
                return procs
            at += step
    except (OSError, AttributeError, struct.error):
        return None


def tree_cpu(procs, kids, root, skip=()):
    """CPU seconds of root and its descendants, without the agent programs' own and the trees under skip."""
    total, todo, seen = 0.0, [root], {root}
    while todo:
        up = todo.pop()
        _, started, cpu, name = procs[up]
        total += 0 if name in AGENTS else cpu
        for kid in kids.get(up, ()):
            # Windows reuses pids: a "child" older than its parent is a stranger's
            if kid not in seen and kid not in skip and procs[kid][1] >= started:
                seen.add(kid)
                todo.append(kid)
    return total


def due(c, now):
    return not 0 <= now - c.get("seen", 0) < SAMPLE_S


def measure(claims, procs, now):
    """Bring each claim's idle seconds up to date from one process list."""
    kids = {}
    for pid, row in procs.items():
        kids.setdefault(row[0], []).append(pid)
    named = {c["pid"] for c in claims if c.get("pid")}
    for c in claims:
        root = c.get("pid") or c.get("owner")
        if root not in procs or not due(c, now):
            continue
        cpu = tree_cpu(procs, kids, root, () if c.get("pid") else named)
        gap = max(0, now - c.get("seen", now))
        # A fall is work too: a child that was busy has ended and took its seconds with it
        worked = abs(cpu - c.get("cpu", cpu)) >= BUSY * gap
        c["idle"] = 0 if worked else round(c.get("idle", 0) + min(gap, MAX_GAP_S))
        c["cpu"], c["seen"] = round(cpu, 2), round(now, 1)


def is_idle(c):
    return c.get("idle", 0) >= IDLE_S


def owner_of(chain, procs):
    """The process a claim without --pid belongs to: the nearest agent program above it, else TW_CLAIM_PID's.
    In that order because a builder's TW_CLAIM_PID (tools/builder.py) lives only as long as one command."""
    for up in chain:
        if up in (procs or {}) and procs[up][3] in AGENTS:
            return up
    raw = os.environ.get(CLAIM_PID_ENV, "").strip()
    return int(raw) if raw.isdigit() and alive(int(raw)) else None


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
    global OVER
    try:
        data = json.loads(ledger_path().read_text(encoding="utf-8"))
        cap = int(data.get("cap", DEFAULT_CAP))
        claims = [c for c in data.get("claims", []) if isinstance(c, dict) and "name" in c]
        OVER = float(data.get("over", 0))
        return cap, claims
    except (OSError, ValueError, TypeError, AttributeError):
        return DEFAULT_CAP, []


OVER = 0.0      # when a call last saw the ledger over its cap (epoch seconds); see "total --since"


def save(cap, claims):
    global OVER
    if claimed(claims) > cap:
        OVER = time.time()
    ledger = ledger_path()
    tmp = ledger.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"cap": cap, "claims": claims, "over": OVER}, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for _ in range(20):
        try:
            return os.replace(tmp, ledger)
        except PermissionError:         # Windows: another call is reading it this instant
            time.sleep(0.05)
    os.replace(tmp, ledger)


def owner_gone(c):
    return bool(c.get("owner")) and not alive(c["owner"], born=c.get("owner_born"))


def prune(claims):
    """(kept, dropped): claims whose process or session has ended, or that had no PID and are old."""
    kept, dropped = [], []
    now = time.time()
    for c in claims:
        pid = c.get("pid")
        if pid:
            ok = alive(int(pid), born=c.get("born"), since=c.get("t"))
        else:
            ok = now - c.get("t", 0) < NO_PID_HOURS * 3600 and not owner_gone(c)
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
    """(cap cores, {pool: cores}) to leave for the claims waiting ahead of `name`; `others` are all claims but its own."""
    rows = load_waiting()
    was = my_waiting(rows, name) or load_gave_up().get(name)
    place = not first, was["t"] if was else float("inf"), os.getpid()
    total, pools = 0, {}
    for w in sorted(rows, key=queue_place):
        if w["name"] == name or queue_place(w) >= place:
            continue
        need, pool = w["cores"], w.get("pool")
        own = [c for c in claims if c["name"] == w["name"]]     # a resize: the claim it replaces counts as free
        if pool in POOLS:
            if need - claimed(own, pool) > POOLS[pool] - claimed(others, pool) - pools.get(pool, 0):
                continue            # waiting on its pool, not on the cap
            pools[pool] = pools.get(pool, 0) + max(0, need - claimed(own, pool))
        if not w.get("nested"):
            total += max(0, need - claimed(own))
    return total, pools


def cores_of(claims):
    return sum(int(c.get("cores", 0)) for c in claims)


def claimed(claims, pool=None):
    """Cores that count against the cap, or against a pool's."""
    return cores_of(c for c in claims if not is_idle(c) and (c.get("pool") == pool if pool else not c.get("nested")))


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
        why = (f"pid {c['pid']} is gone" if c.get("pid") else f"its session (pid {c['owner']}) ended" if owner_gone(c)
               else f"older than {NO_PID_HOURS} h with no pid")
        print(f"dropped {c['name']} ({c.get('cores')} cores): {why}")


def update(change):
    """Lock, load, prune, measure, let change(cap, claims) edit them, save.  Returns what change returns."""
    with Locked():
        cap, claims = load()
        claims, dropped = prune(claims)
        report_pruned(dropped)
        now = time.time()
        if any(due(c, now) for c in claims):
            procs = snapshot()
            if procs:
                measure(claims, procs, now)
        result = change(cap, claims)
        save(cap, claims)
    return result


def cmd_list():
    def change(cap, claims):
        total = claimed(claims)
        for c in claims:
            pid = f"pid {c['pid']}" if c.get("pid") else "no pid"
            pool = f"[{c['pool']}] " if c.get("pool") else ""
            idle = f"idle {c['idle'] // 60}m, not counted: " if is_idle(c) else ""
            print(f"{c['name']:24} {c['cores']:>2} {'core ' if c['cores'] == 1 else 'cores'} {pid:12} {age(c):>7}  {pool}{idle}{c.get('note', '')}")
        if not claims:
            print("no claims")
        for w in sorted(load_waiting(), key=queue_place):
            print(f"waiting for {w['cores']}: {w['name']} (pid {w['pid']}, {age(w)})")
        over = f"  (over by {total - cap})" if total > cap else ""
        pools = "".join(f", {p} {claimed(claims, p)}/{lim}" for p, lim in POOLS.items() if claimed(claims, p))
        print(f"claimed {total} of cap {cap} (machine {MACHINE}), free {max(0, cap - total)}{over}{pools}")
    update(change)


def cmd_claim(n, name, pid, note, low, timeout, pool=None, first=False):
    pool = (pool if pool is not None else os.environ.get(POOL_ENV, "")).strip() or None
    if pool is not None and pool not in POOLS:
        sys.exit(f"unknown pool {pool!r}; known: {', '.join(sorted(POOLS))}")
    pool_cap = POOLS.get(pool)

    def change(cap, claims):
        chain = list(ancestors(pid or os.getpid()))
        record_pid = claim_pid(pid, pool, chain)
        others = [c for c in claims if c["name"] != name]     # a claim never waits on its own
        outer = enclosing(others, pid or os.getpid(), chain)
        if pid is None and record_pid is not None:            # separate hand claims from a worker never nest in each other
            outer = [c for c in outer if c.get("pid") != record_pid]
        if outer and (pool_cap is None or all(c.get("pool") == pool for c in outer)):
            print(f"inside the claim of {', '.join(c['name'] for c in outer)}: no claim of its own")
            return cores_of(outer), None        # even an idle one's: this child is about to work
        nested = bool(outer)
        want = min(n, cap) if pool_cap is None else min(n, cap, pool_cap)
        if nested:
            want = min(want, cores_of(outer))
        need = min(low, want)
        held = claimed(others)
        kept, kept_pools = (0, {}) if nested else ahead(claims, others, name, first)
        free = cores_of(outer) if nested else max(0, cap - held - kept)
        pool_held = claimed(others, pool) if pool_cap is not None else 0
        pool_free = max(0, pool_cap - pool_held - kept_pools.get(pool, 0)) if pool_cap is not None else free
        avail = min(free, pool_free)
        longer = f", {kept} kept for claims waiting longer" if kept else ""
        if avail < need:
            set_waiting(name, need, True, pool=pool, first=first, nested=nested)
            if pool_cap is not None and pool_free < need and free >= need:
                return None, f"waiting for {need} cores: pool {pool} cap {pool_cap}, claimed {pool_held}"
            return None, f"waiting for {need} cores: cap {cap}, claimed {held}{longer}"
        set_waiting(name, need, False)
        granted = min(want, avail)
        entry = {"name": name, "cores": granted, "pid": record_pid, "note": note, "t": int(time.time())}
        if record_pid:
            b = born(record_pid)
            if b is not None:
                entry["born"] = b
        else:
            owner = owner_of(chain, snapshot())
            if owner:
                entry["owner"], entry["owner_born"] = owner, born(owner)
                print("no --pid: counted while this session runs something; a detached job needs --pid", file=sys.stderr)
        if pool:
            entry["pool"] = pool
        if nested:
            entry["nested"] = True
        claims[:] = others + [entry]
        if granted < n:
            if pool_cap is not None and pool_free < min(n, cap, free):
                print(f"asked for {n}, pool {pool} cap is {pool_cap} and others hold {pool_held}: granted {granted}")
            else:
                print(f"asked for {n}, cap is {cap} and others hold {held}{longer}: granted {granted}")
        return granted, None
    start = last_said = time.time()
    said = None
    while True:
        granted, why = update(change)
        if granted is not None:
            print(granted)
            return
        if why != said or time.time() - last_said > 300:
            print(why, file=sys.stderr, flush=True)       # stdout stays the number alone
            said, last_said = why, time.time()
        if time.time() - start >= timeout:
            with Locked():
                give_up(name)
            print(f"cores.py: {name} gave up after {int(time.time() - start)} s, {why}; nothing claimed",
                  file=sys.stderr)
            sys.exit(2)
        time.sleep(min(3, max(0.1, timeout - (time.time() - start))))


def cmd_total(since):
    def change(cap, claims):
        total = claimed(claims)
        over = total > cap or (since is not None and OVER and OVER >= since)
        print(f"claimed {total} of cap {cap}" + (" (over)" if total > cap else "")
              + (f", ledger was over the cap at {int(OVER)}" if since is not None and OVER and OVER >= since else ""))
        return over
    if update(change):
        sys.exit(3)


def cmd_release(name):
    def change(cap, claims):
        kept = [c for c in claims if c["name"] != name]
        if len(kept) == len(claims):
            print(f"{name} has no claim")
        else:
            print(f"released {name}")
        claims[:] = kept
    update(change)


def cmd_cap(n):
    if n is None:
        def change(cap, claims):
            print(cap)
        return update(change)
    if not 1 <= n <= MACHINE:
        sys.exit(f"cap must be 1-{MACHINE}")

    with Locked():
        old, claims = load()
        claims, dropped = prune(claims)
        report_pruned(dropped)
        print(f"cap {old} -> {n}")
        save(n, claims)


def number(text, what):
    try:
        return int(text)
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
    for flag in ("--min", "--timeout", "--since"):
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                sys.exit(f"{flag} needs a number")
            opts[flag] = number(args[i + 1], flag)
            del args[i:i + 2]
    if args == ["list"] and pid is None:
        return cmd_list()
    if args == ["total"]:
        return cmd_total(opts.get("--since"))
    if args[:1] == ["claim"] and len(args) in (3, 4):
        n = number(args[1], "cores")
        if n < 1:
            sys.exit("claim at least 1 core")
        low = opts.get("--min", n)
        if low < 1:
            sys.exit("--min is at least 1")
        return cmd_claim(n, args[2], pid, args[3] if len(args) == 4 else "", low, opts.get("--timeout", 1800),
                         pool=pool, first=first)
    if args[:1] == ["release"] and len(args) == 2:
        return cmd_release(args[1])
    if args[:1] == ["cap"] and len(args) in (1, 2):
        return cmd_cap(number(args[1], "cap") if len(args) == 2 else None)
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
