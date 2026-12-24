"""Windows spawn-time process pinning off Anita's reserved bottom cores (T-5179, T-6035).

Three roots pin at startup so Windows inheritance carries the affinity mask (and lowered CPU/IO priority)
to every child process without a polling loop:
  - Session root: `--session` / `pin_session()` pins the nearest ancestor `claude.exe` off reserved cores
    (Normal raised to AboveNormal; BelowNormal/Idle kept) from the SessionStart hook.
  - Detached-run root: `--ancestor cmd.exe` pins `tools/country/start_hidden.ps1`'s WMI `cmd.exe`
    (BelowNormal, VeryLow IO) before running the job's `.cmd`.
  - Self-pinning tools (`pin_self`, `pin_claimed`, `checks/cores.mjs`): pin builds and browser checks
    at BelowNormal/Idle CPU and VeryLow IO priority.

Also shares artifacts/trainworld/check-cores.json with checks/cores.mjs so builds (agent_cargo.py,
snap8800.py, snap_wasm.py) and browser checks pick mutually disjoint subsets of cores. From pin_claimed to
release_claimed a build is tied to its process (`tie`), so no compiler runs on after its claim is dropped.

CLI:
  python trainworld/tools/win_pin.py [--pid PID] [--mask 0xFFFC] [--priority above_normal|below_normal|idle]
                                     [--io-priority very_low|low|normal] [--json]
  python trainworld/tools/win_pin.py --session [--json]
  python trainworld/tools/win_pin.py --ancestor NAME [--mask 0xFFFC] [--priority ...] [--io-priority ...] [--json]
  python trainworld/tools/win_pin.py --query [--pid PID] [--json]
"""

import argparse
import atexit
import contextlib
import json
import os
import pathlib
import sys
import time

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
_TREE_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(_TOOLS_DIR), str(_TREE_ROOT)):
    if _p not in sys.path:
        sys.path.append(_p)
import cores  # noqa: E402
import twpaths  # noqa: E402

ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
IDLE_PRIORITY_CLASS = 0x00000040
NORMAL_PRIORITY_CLASS = 0x00000020

PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

PROCESS_IO_PRIORITY = 33
IO_PRIORITY_VERY_LOW = 0
IO_PRIORITY_LOW = 1
IO_PRIORITY_NORMAL = 2

MIN_RESERVED = 2
_REGISTRY_LOCK_STALE_SEC = 10.0
_REGISTRY_LOCK_WAIT_SEC = 2.0

_PRIORITY_MAP = {
    "above_normal": ABOVE_NORMAL_PRIORITY_CLASS,
    "below_normal": BELOW_NORMAL_PRIORITY_CLASS,
    "idle": IDLE_PRIORITY_CLASS,
}
_IO_PRIORITY_MAP = {
    "very_low": IO_PRIORITY_VERY_LOW,
    "low": IO_PRIORITY_LOW,
    "normal": IO_PRIORITY_NORMAL,
}

_ATEXIT_REGISTERED = set()

JOB_KILL_ON_CLOSE = 0x2000
JOB_BREAKAWAY_OK = 0x0800
JOB_SILENT_BREAKAWAY_OK = 0x1000
_JOB = None  # this process's job handle; Windows closes it when the process ends, however it ends


def ledger_path():
    return twpaths.ledgers()["cores"]


def registry_path():
    if os.environ.get("TW_CORE_REGISTRY"):
        return pathlib.Path(os.environ["TW_CORE_REGISTRY"]).resolve()
    return twpaths.ledgers()["pins"]


def read_cap(path=None):
    """Read cap from cores.json, or None when missing/unreadable."""
    p = pathlib.Path(path) if path is not None else ledger_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        cap = int(data.get("cap", 0))
        return cap if cap > 0 else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def compute_reserved(total_cores, cap, min_reserved=MIN_RESERVED):
    """Number of bottom logical cores reserved for Anita (matches checks/cores.mjs)."""
    if total_cores <= 1:
        return 0
    if total_cores == 2:
        return 1
    floor = min(min_reserved, total_cores - 1)
    if cap is None or cap <= 0:
        return floor
    ceiling = max(floor, total_cores - 2)
    return max(floor, min(ceiling, total_cores - cap))


def compute_allowed_mask(total_cores, cap, min_reserved=MIN_RESERVED):
    """Bitmask of logical cores usable by agent work (all cores minus reserved bottom cores)."""
    if total_cores <= 0:
        return 0
    reserved = compute_reserved(total_cores, cap, min_reserved=min_reserved)
    return ((1 << total_cores) - 1) & ~((1 << reserved) - 1)


def pick_cores(n, total_cores, taken_mask, reserved):
    """Pick n core indices from top down, skipping taken_mask while enough free cores remain."""
    free, used = [], []
    for c in range(total_cores - 1, reserved - 1, -1):
        (used if (taken_mask & (1 << c)) else free).append(c)
    return sorted((free + used)[: max(1, int(n))])


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _win_apis():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetCurrentProcess.argtypes = []
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.GetProcessAffinityMask.restype = wintypes.BOOL
    k32.GetProcessAffinityMask.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.GetPriorityClass.restype = wintypes.DWORD
    k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k32.SetPriorityClass.restype = wintypes.BOOL
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]

    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtSetInformationProcess.restype = ctypes.c_long
    ntdll.NtSetInformationProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    ntdll.NtQueryInformationProcess.restype = ctypes.c_long
    ntdll.NtQueryInformationProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    return ctypes, k32, ntdll


def _process_image_name(pid):
    """Return the image basename (e.g. 'claude.exe') for pid, or None."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if not k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return None
        return os.path.basename(buf.value[: size.value])
    finally:
        k32.CloseHandle(h)


def nearest_ancestor(name, pid=None):
    """First ancestor pid whose image basename equals name (case-insensitive), else None."""
    if not name:
        return None
    target = name.lower()
    start = os.getpid() if pid is None else int(pid)
    for anc in cores.ancestors(start):
        img = _process_image_name(anc)
        if img and img.lower() == target:
            return anc
    return None


def _open_handle(k32, pid, access):
    if pid is None or int(pid) == os.getpid():
        return k32.GetCurrentProcess(), False
    h = k32.OpenProcess(access, False, int(pid))
    return h, bool(h)


def query_process(pid=None):
    """Query affinity, CPU priority class, and IO priority of pid (default: current process)."""
    if sys.platform != "win32":
        return {"platform": sys.platform}
    ctypes, k32, ntdll = _win_apis()
    h, close_it = _open_handle(k32, pid, PROCESS_QUERY_INFORMATION)
    if not h:
        return {"error": f"OpenProcess failed ({ctypes.get_last_error()})", "pid": pid}
    try:
        proc_mask = ctypes.c_size_t(0)
        sys_mask = ctypes.c_size_t(0)
        aff_ok = bool(k32.GetProcessAffinityMask(h, ctypes.byref(proc_mask), ctypes.byref(sys_mask)))
        prio = int(k32.GetPriorityClass(h))
        io_val = ctypes.c_ulong(0)
        ret_len = ctypes.c_ulong(0)
        io_status = int(ntdll.NtQueryInformationProcess(
            h, PROCESS_IO_PRIORITY, ctypes.byref(io_val), ctypes.sizeof(io_val), ctypes.byref(ret_len)
        ))
        return {
            "pid": os.getpid() if pid is None else int(pid),
            "affinity": int(proc_mask.value) if aff_ok else None,
            "system_affinity": int(sys_mask.value) if aff_ok else None,
            "priority_class": prio or None,
            "io_priority": int(io_val.value) if io_status == 0 else None,
            "io_status": io_status,
        }
    finally:
        if close_it:
            k32.CloseHandle(h)


def pin_process(pid=None, mask=None, priority="below_normal", io_priority="very_low", respect_env=True):
    """Pin pid (default: current process) off reserved bottom cores, at BelowNormal/Idle CPU and VeryLow IO priority.

    Never widens an already narrower non-reserved affinity mask when mask is None, and never raises
    Idle CPU priority back up to BelowNormal. Fails open on OS errors so callers are never broken.
    """
    target_pid = os.getpid() if pid is None else int(pid)
    if sys.platform != "win32":
        return {"pinned": False, "pid": target_pid, "skipped": "non-win32"}
    if respect_env and (os.environ.get("TW_NOPIN") or os.environ.get("TW_CORE_HOLD")):
        return {"pinned": False, "pid": target_pid, "skipped": "env"}
    try:
        ctypes, k32, ntdll = _win_apis()
        h, close_it = _open_handle(k32, pid, PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION)
        if not h:
            return {"pinned": False, "pid": target_pid, "error": f"OpenProcess failed ({ctypes.get_last_error()})"}
        try:
            cur_mask_c = ctypes.c_size_t(0)
            sys_mask_c = ctypes.c_size_t(0)
            if not k32.GetProcessAffinityMask(h, ctypes.byref(cur_mask_c), ctypes.byref(sys_mask_c)):
                return {"pinned": False, "pid": target_pid, "error": f"GetProcessAffinityMask failed ({ctypes.get_last_error()})"}
            cur_mask = int(cur_mask_c.value)
            sys_mask = int(sys_mask_c.value)
            total_cores = sys_mask.bit_length() or (os.cpu_count() or 16)
            cap = read_cap()
            reserved = compute_reserved(total_cores, cap)
            allowed = (compute_allowed_mask(total_cores, cap) & sys_mask) or sys_mask

            if mask is not None:
                req = int(mask) & allowed
                target_mask = req if req else allowed
            else:
                narrowed = cur_mask & allowed
                target_mask = narrowed if narrowed else allowed

            aff_ok = True
            if target_mask != cur_mask:
                aff_ok = bool(k32.SetProcessAffinityMask(h, ctypes.c_size_t(target_mask)))

            cur_prio = int(k32.GetPriorityClass(h))
            want_prio = _PRIORITY_MAP.get(priority) if isinstance(priority, str) else priority
            prio_ok = True
            final_prio = cur_prio
            if want_prio:
                # Never raise BelowNormal/Idle; above_normal only raises Normal (keeps claude_agent workers lowered).
                should_set = (
                    (want_prio == IDLE_PRIORITY_CLASS and cur_prio != IDLE_PRIORITY_CLASS)
                    or (want_prio == BELOW_NORMAL_PRIORITY_CLASS and cur_prio not in (BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS))
                    or (want_prio == ABOVE_NORMAL_PRIORITY_CLASS and cur_prio == NORMAL_PRIORITY_CLASS)
                )
                if should_set:
                    prio_ok = bool(k32.SetPriorityClass(h, want_prio))
                    if prio_ok:
                        final_prio = want_prio

            want_io = _IO_PRIORITY_MAP.get(io_priority) if isinstance(io_priority, str) else io_priority
            io_ok = True
            io_status = 0
            final_io = None
            if want_io is not None:
                cur_io = ctypes.c_ulong(IO_PRIORITY_NORMAL)
                ret_len = ctypes.c_ulong(0)
                q_st = int(ntdll.NtQueryInformationProcess(
                    h, PROCESS_IO_PRIORITY, ctypes.byref(cur_io), ctypes.sizeof(cur_io), ctypes.byref(ret_len)
                ))
                final_io = int(cur_io.value) if q_st == 0 else None
                if q_st != 0 or int(cur_io.value) > int(want_io):
                    new_io = ctypes.c_ulong(int(want_io))
                    io_status = int(ntdll.NtSetInformationProcess(
                        h, PROCESS_IO_PRIORITY, ctypes.byref(new_io), ctypes.sizeof(new_io)
                    ))
                    io_ok = io_status == 0
                    if io_ok:
                        final_io = int(want_io)

            return {
                "pinned": bool(aff_ok and prio_ok),
                "pid": target_pid,
                "mask": target_mask,
                "prev_mask": cur_mask,
                "allowed_mask": allowed,
                "reserved": reserved,
                "cap": cap,
                "priority_class": final_prio,
                "io_priority": final_io,
                "affinity_ok": aff_ok,
                "priority_ok": prio_ok,
                "io_ok": io_ok,
                "io_status": io_status,
            }
        finally:
            if close_it:
                k32.CloseHandle(h)
    except Exception as e:
        return {"pinned": False, "pid": target_pid, "error": str(e)}


def pin_self(mask=None, priority="below_normal", io_priority="very_low"):
    """Pin the current process at startup."""
    return pin_process(None, mask=mask, priority=priority, io_priority=io_priority)


def pin_session():
    """Pin the nearest ancestor claude.exe off reserved cores (Normal -> AboveNormal). Silent, fails open."""
    if sys.platform != "win32":
        return {"pinned": False, "skipped": "non-win32"}
    try:
        pid = nearest_ancestor("claude.exe")
        if pid is None:
            return {"pinned": False, "skipped": "no-ancestor"}
        return pin_process(pid, priority="above_normal", io_priority=None)
    except Exception as e:
        return {"pinned": False, "error": str(e)}


@contextlib.contextmanager
def _registry_lock(reg_path):
    lock = reg_path.with_name(reg_path.name + ".lock")
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    deadline = time.time() + _REGISTRY_LOCK_WAIT_SEC
    while time.time() < deadline:
        try:
            os.close(os.open(str(lock), os.O_CREAT | os.O_EXCL))
            acquired = True
            break
        except (FileExistsError, PermissionError):
            try:
                if time.time() - lock.stat().st_mtime > _REGISTRY_LOCK_STALE_SEC:
                    lock.unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(0.05)
    try:
        yield acquired
    finally:
        if acquired:
            try:
                lock.unlink(missing_ok=True)
            except OSError:
                pass


def _read_registry(reg_path):
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _write_registry(reg_path, data):
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = reg_path.with_name(f"{reg_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(15):
        try:
            os.replace(tmp, reg_path)
            return
        except PermissionError:
            time.sleep(0.03)
    try:
        os.replace(tmp, reg_path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def allocate_cores(n, pid=None, total_cores=None):
    """Allocate a disjoint subset of n non-reserved cores in check-cores.json for pid."""
    my_pid = os.getpid() if pid is None else int(pid)
    total = int(total_cores) if total_cores else (os.cpu_count() or 16)
    cap = read_cap()
    reserved = compute_reserved(total, cap)
    reg_path = registry_path()
    with _registry_lock(reg_path):
        reg = _read_registry(reg_path)
        taken = 0
        kept = {}
        for k, m in reg.items():
            try:
                p = int(k)
                mv = int(m)
            except (ValueError, TypeError):
                continue
            if p == my_pid:
                continue
            if _pid_alive(p):
                kept[str(p)] = mv
                taken |= mv
        cores = pick_cores(n, total, taken, reserved)
        mask = 0
        for c in cores:
            mask |= 1 << c
        kept[str(my_pid)] = mask
        try:
            _write_registry(reg_path, kept)
        except OSError:
            pass
    return {"cores": cores, "mask": mask, "reserved": reserved, "pid": my_pid}


def release_cores(pid=None):
    """Remove pid's entry from check-cores.json."""
    my_pid = str(os.getpid() if pid is None else int(pid))
    reg_path = registry_path()
    if not reg_path.exists():
        return
    try:
        with _registry_lock(reg_path):
            reg = _read_registry(reg_path)
            if my_pid in reg:
                del reg[my_pid]
                _write_registry(reg_path, reg)
    except OSError:
        pass


def _set_job(flags):
    """Put this process in its own Windows job with these limit flags, or change them. Says so and goes on if refused."""
    global _JOB
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("times", ctypes.c_longlong * 2), ("flags", wintypes.DWORD), ("working_set", ctypes.c_size_t * 2),
                    ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
                    ("io", ctypes.c_ulonglong * 6), ("memory", ctypes.c_size_t * 4)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = _JOB or k32.CreateJobObjectW(None, None)  # no security attributes: children don't inherit the handle
    limits = Limits(flags=flags)
    ok = job and k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    if ok and not _JOB:
        ok = k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
    if ok:
        _JOB = job
        return
    print(f"win_pin: Windows refused the job for this build ({ctypes.get_last_error()})", file=sys.stderr)
    if job and not _JOB:
        k32.CloseHandle(job)


def tie():
    """From here on, Windows ends every process this one starts when this one ends, also when it is killed."""
    _set_job(JOB_KILL_ON_CLOSE | JOB_BREAKAWAY_OK)


def untie():
    """What this process starts from now on outlives it again.

    Silent breakaway, not just no kill flag: a child in this job would also be in the venv python.exe launcher's job,
    which ends its processes when the launcher does.
    """
    if _JOB:
        _set_job(JOB_SILENT_BREAKAWAY_OK | JOB_BREAKAWAY_OK)


def pin_claimed(n, priority="below_normal", io_priority="very_low"):
    """Allocate n disjoint non-reserved cores and pin the current process to that subset, tied until release_claimed."""
    tie()
    if os.environ.get("TW_NOPIN") or os.environ.get("TW_CORE_HOLD"):
        return {"pinned": False, "skipped": "env"}
    if os.environ.get("TW_CORE_MASK"):
        try:
            explicit = int(os.environ["TW_CORE_MASK"], 0)
            return pin_self(mask=explicit, priority=priority, io_priority=io_priority)
        except ValueError:
            pass
    alloc = allocate_cores(max(1, int(n)))
    pid = os.getpid()
    if pid not in _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED.add(pid)
        atexit.register(release_cores, pid)
    res = pin_self(mask=alloc["mask"], priority=priority, io_priority=io_priority)
    res["cores"] = alloc["cores"]
    return res


def release_claimed():
    """Release this process's disjoint core subset from check-cores.json, and untie it."""
    untie()
    release_cores(os.getpid())


def _parse_int(val):
    return int(val, 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pin a Windows process off reserved bottom cores.")
    ap.add_argument("--pid", type=int, default=None, help="target PID (default: current process)")
    ap.add_argument("--mask", type=_parse_int, default=None, help="explicit affinity mask (decimal or 0x hex)")
    ap.add_argument("--priority", choices=("above_normal", "below_normal", "idle"), default="below_normal")
    ap.add_argument("--io-priority", choices=("very_low", "low", "normal"), default="very_low")
    ap.add_argument("--session", action="store_true", help="pin nearest ancestor claude.exe (Normal -> AboveNormal)")
    ap.add_argument("--ancestor", default=None, help="pin nearest ancestor process with this image basename")
    ap.add_argument("--query", action="store_true", help="only query current affinity/priority/IO priority")
    ap.add_argument("--json", action="store_true", help="print result as JSON")
    args = ap.parse_args(argv)
    if args.query:
        res = query_process(args.pid)
    elif args.session:
        res = pin_session()
    elif args.ancestor:
        pid = nearest_ancestor(args.ancestor)
        if pid is None:
            res = {"pinned": False, "skipped": "no-ancestor", "ancestor": args.ancestor}
        else:
            res = pin_process(pid=pid, mask=args.mask, priority=args.priority, io_priority=args.io_priority)
    else:
        res = pin_process(pid=args.pid, mask=args.mask, priority=args.priority, io_priority=args.io_priority)
    if args.json:
        print(json.dumps(res))
    else:
        mask = res.get("mask") or res.get("affinity")
        mtxt = f"0x{mask:X}" if isinstance(mask, int) else "?"
        print(f"pid={res.get('pid')} mask={mtxt} prio={res.get('priority_class')} io={res.get('io_priority')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
