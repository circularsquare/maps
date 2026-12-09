"""T-4655: the rebuild queue. Jobs that wait for spare cores (rebuilds that need no agent, checks over the data),
started one at a time when the core ledger has room, so free compute does queued work.

    venv\Scripts\python.exe trainworld/tools/rebuildq.py status [--json]   every job and why it is or isn't starting
    venv\Scripts\python.exe trainworld/tools/rebuildq.py tick              start the top ready job if it may start now
    venv\Scripts\python.exe trainworld/tools/rebuildq.py run [--why W]     tick every minute until nothing is left to start
    venv\Scripts\python.exe trainworld/tools/rebuildq.py stop              the runner starts nothing more and ends (a job running finishes)
    venv\Scripts\python.exe trainworld/tools/rebuildq.py again <id> [--why W]
                                                                           forget a job's done or failed record so it can run again
    venv\Scripts\python.exe trainworld/tools/rebuildq.py check             the queue file's format, and that each command's script is there and does not refuse a flag it is given (--go)

The queue is notes/rebuildq.json in the main tree, edited by hand, top job first:

    {"jobs": [{
      "id": "t1988-air",                 short and unique; its claim in cores.py is rq-<id>
      "task": "T-1988",
      "what": "every market pack's airports and direct routes refreshed",
      "cmd": ["{py}", "-I", "trainworld/pipeline/market_zones.py", "--air"],
                                         run from the maps root; {py} the venv's python, {cores} the cores granted
      "cores": 2, "min": 2,              cores wanted, and the fewest it will start with (default: cores)
      "writes": ["packs", "registry"],   what it writes; two jobs sharing a tag never run at once ("packs" meets
                                         "packs:<anything>")
      "locks": "packs",                  "packs" (default when writes has packs): the runner holds the world run's
                                         packs lock for the job; "own": the command takes it itself (light_pass, a join)
      "backup": true,                    packs writers: data/packs hard-linked into data/work/pre-<task>/ first
                                         (default true; false when the command backs up itself);
                                         a clean end deletes it unless it is one of the 2 newest in data/work or
                                         another job of the task is still to end; a failed job keeps it
      "kind": "rebuild",                 rebuild | check | country (a country add: night only, her 11-28)
      "when": "any",                     any | night (22:00-08:00 local)
      "after": ["other-id"],             jobs that must have ended clean first
      "not_before": "2026-11-29T09:00",  local time
      "hold": "Anita: ...",              set: never started (waits on her word, or on something named here)
      "need_gb": 3,                      disk the job takes before it ends (a rebuild's backup); it starts only when free disk
                                         stays above MIN_FREE_GB (60; FLOOR_GB, 5, for a job that writes no packs) after it
      "asked": {"on": "2026-11-28", "words": "..."},
                                         set when Anita asked for it: the date and her words, so tools/stalled.py names
                                         it her way if it fails or waits over a day (without it, the task's Context)
      "est_min": 5}]}

A job is ready when it is not held, its after jobs are done, it is in its window, and its task is not marked taking in
TASKS.md (an agent is still on the task's code: a job run before that code is in does nothing, T-5708).
A job starts only when all of these hold (status prints the first that doesn't):
  - no STOP file (data/work/rebuildq/STOP), no landing under way (data/work/landing.lock, held until its commit is in; the
    main tree's WASM rebuild after it doesn't stop a job, whose gates wait for it themselves)
  - no claim is waiting in cores.py (cores-waiting.json): claims coming in stop new starts; a running job finishes
  - the disk keeps MIN_FREE_GB free beyond the job's need_gb, a packs writer's room to rewrite packs; FLOOR_GB for any
    other job (REBUILDQ_MIN_FREE_GB overrides MIN_FREE_GB, for tests)
  - the job's cores fit inside the world pool (cores.py POOLS["world"]) and the ledger has them free under the shared
    cap (no extra reserve, day or night)
  - a packs writer: no world run owns data/packs (no batch-*, gate-* or packs lock held) and 8800 isn't building
    (data/work/snapbuild.lock, snap8800.py)
  - nothing running shares one of its writes tags
Only the top job that is ready (not held, its after jobs done, in its window, no overlap) is considered; if it doesn't fit
the cores, nothing starts, so a big job isn't starved by small ones below it.

Each job runs in its own process (rebuildq.py exec <id>), which claims the cores with its own pid (TW_CORES=<granted> for
the command, so a child that claims honours it), takes the packs lock and makes the backup, runs the command with its
output in artifacts/trainworld/rebuildq/<id>-<stamp>.log, and records the end in data/work/rebuildq/state.json. A job
that ends clean after writing data commits the tracked game json it left and, when it ran under the packs lock this runner holds, freezes (T-4760,
run_commit.py and freeze.py; a live world run does both at its own end); a job
that fails stays failed (its log named) until "again"; nothing is retried. A run fault is not the job's failure
(T-5708; its log says RUN FAULT or that sim/ did not compile, or the runner itself raised): the job stays ready and the
runner writes STOP with the reason, so one fault does not fail every job behind it; "run" again clears STOP.
A failed or faulted record keeps simbin.ran_on, a stamp of the code and of the job's entry and plan rows (T-5719): "again",
and "run" over a faulted job, refuse while it still matches, unless --why "<diagnosis or T-id>" (40 characters or more,
kept on the record as "again", which tools/stalled.py shows beside the next failure). Each end is also written to the
job's log, so a state.json lost or corrupt is read back from the logs and a failed job stays failed. The runner never runs as a standing process
by itself: the orchestrator starts it (tools/country/start_hidden.ps1 on a .cmd) and it ends when nothing is left to
start. Every path is asked of tools/twpaths.py at its use (the main tree's, or a test's own from tools/testroot.py).
"""
import contextlib
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
_maps = HERE.parents[1]
CORES = _maps / "cores.py"      # this tree's copy; any copy uses the main tree's ledger
ROOT_PATHS = ("MAPS", "TW", "QUEUE", "WORK", "STATE_DIR", "STATE", "STOP", "LOGS", "PY")
TICK_S = int(os.environ.get("REBUILDQ_TICK", 60))
WORLD_POOL = "world"            # pool name in cores.py POOLS (6 cores, day and night)
MIN_FREE_GB = float(os.environ.get("REBUILDQ_MIN_FREE_GB", 60))
FLOOR_GB = 5
# a fault of the machinery the job runs on, not of the job (world_run.py prints RUN FAULT; a sim/ copy that won't build)
FAULT = re.compile(r"RUN FAULT|did not compile|could not compile")
NIGHT = (22, 8)
KINDS = ("rebuild", "check", "country")
FIELDS = {"id", "task", "what", "cmd", "cores", "min", "writes", "locks", "backup", "kind", "when", "after",
          "not_before", "hold", "est_min", "need_gb", "note", "asked"}
NO_WINDOW = 0x08000000

sys.path.insert(0, str(HERE.parent / "pipeline"))
import freeze  # noqa: E402
import run_commit  # noqa: E402
import shared_lock  # noqa: E402
import simbin  # noqa: E402

sys.path.insert(0, str(_maps))
import cores as ledger  # noqa: E402

sys.path.insert(0, str(HERE))
import tasks  # noqa: E402
import twpaths  # noqa: E402


def paths():
    """Every path the queue reads or writes (ROOT_PATHS), from twpaths at each use. Nothing else names these paths."""
    maps = twpaths.maps()
    tw = twpaths.main()
    work = tw / "data" / "work"
    return types.SimpleNamespace(
        MAPS=maps, TW=tw, QUEUE=tw / "notes" / "rebuildq.json", WORK=work, STATE_DIR=work / "rebuildq",
        STATE=work / "rebuildq" / "state.json", STOP=work / "rebuildq" / "STOP",
        LOGS=maps / "artifacts" / "trainworld" / "rebuildq", PY=maps / "venv" / "Scripts" / "python.exe")


def __getattr__(name):   # rebuildq.QUEUE etc. for readers outside this file, asked at the moment of use
    if name in ROOT_PATHS:
        return getattr(paths(), name)
    raise AttributeError(name)


def now():
    return datetime.datetime.now()


def stamp(t=None):
    return (t or now()).isoformat(timespec="seconds")


def is_night(t=None):
    h = (t or now()).hour
    return h >= NIGHT[0] or h < NIGHT[1]


def load_queue():
    try:
        return shared_lock.read_json(paths().QUEUE).get("jobs", [])
    except FileNotFoundError:
        return []


def load_state():
    try:
        return shared_lock.read_json(paths().STATE)
    except (FileNotFoundError, ValueError):
        return {"jobs": ended_from_logs()}


END = " rebuildq end: "
LOG_NAME = re.compile(r"^(.+)-(\d{8}-\d{6})\.log$")


def ended_from_logs():
    """{id: record} of each job whose newest log ends failed or faulted (its END line), for a state.json lost or broken."""
    newest = {}
    for p in sorted(paths().LOGS.glob("*.log")) if paths().LOGS.is_dir() else []:
        m = LOG_NAME.match(p.name)
        if m:
            newest[m.group(1)] = p
    out = {}
    for jid, p in newest.items():
        line = next((ln for ln in reversed(p.read_text(encoding="utf-8", errors="replace").splitlines()) if END in ln), "")
        try:
            rec = json.loads(line.split(END, 1)[1]) if line else {}
        except ValueError:
            rec = {}
        if rec.get("status") in ("failed", "faulted", "not frozen"):
            out[jid] = rec
    return out


def job_entries(job):
    """What a job runs on besides the code (simbin.ran_on): its queue entry and the world plan rows its --rows names."""
    cmd = [str(a) for a in job.get("cmd", [])]
    ids = set(cmd[cmd.index("--rows") + 1].split(",")) if "--rows" in cmd[:-1] else set()
    try:
        rows = [r for r in shared_lock.read_json(paths().TW / "pipeline" / "world_plan.json")["metros"] if r.get("id") in ids]
    except (FileNotFoundError, ValueError, KeyError):
        rows = []
    return [job, *rows]


def unchanged(job, rec):
    """Why a retry of a failed or faulted job is refused (nothing changed since), or None."""
    if rec.get("status") not in ("failed", "faulted") or not simbin.unchanged(paths().TW, rec, *job_entries(job)):
        return None
    return (f"{job['id']}: nothing changed since {rec.get('ended')}: {rec.get('why')} (see {rec.get('log')}); land a fix "
            f"or change its entry or rows, or say why with --why \"<diagnosis or T-id>\" ({simbin.WHY_MIN} characters or more)")


def retry_why(argv):
    """--why's value (simbin.why_given), None when not given."""
    i = argv.index("--why") if "--why" in argv else None
    return simbin.why_given(None if i is None else (argv[i + 1:] or [""])[0], "--why")


def change_state(fn):
    """Read, change and write the state under its lock (the runner and every job's process write it)."""
    q = paths()
    q.STATE_DIR.mkdir(parents=True, exist_ok=True)
    with shared_lock.held("rebuildq", "rebuildq state", root=q.TW):
        st = load_state()
        out = fn(st)
        shared_lock.write_atomic(q.STATE, json.dumps(st, indent=1, ensure_ascii=False) + "\n")
    return out


def writes_packs(job):
    return any(w == "packs" or w.startswith("packs:") for w in job.get("writes", []))


def overlaps(a, b):
    def norm(ws):
        return {"packs" if w.startswith("packs") else w for w in ws}
    return bool(norm(a.get("writes", [])) & norm(b.get("writes", [])))


def pid_alive(pid):
    return bool(pid) and ledger.alive(int(pid))


def run_owns_packs():
    """Why a world run, light pass or freeze owns data/packs now, or None."""
    q = paths()
    locks = q.WORK / "world_run" / "locks"
    for p in sorted(locks.glob("batch-*.lock")) + sorted(locks.glob("gate-*.lock")) + [locks / "packs.lock"]:
        if p.exists() and shared_lock.is_held(p.stem, root=q.TW):
            w = shared_lock.who(p.stem, root=q.TW) or {}
            return f"{p.stem} is held (pid {w.get('pid')}: {w.get('what')})"
    return None


def taken_tasks():
    """The task ids marked taking in TASKS.md: an agent is still on them."""
    tw = paths().TW
    try:
        text = (tw / "TASKS.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    return {t for ids in tasks.Root(str(tw)).taken_by(text).values() for t in ids}


def job_status(job, st, taken=frozenset()):
    """(status, reason): running, done, failed, waits (held), blocked (rule of its own), ready. A job a run fault
    stopped (status faulted) is ready again."""
    rec = st["jobs"].get(job["id"]) or {}
    s = rec.get("status")
    if s == "running":
        return ("running", "") if pid_alive(rec.get("pid")) else ("failed", "its process died")
    if s in ("done", "failed", "not frozen"):
        return s, rec.get("why", "")
    if job.get("hold"):
        return "waits", job["hold"]
    if job.get("task") in taken:
        return "blocked", f"{job['task']} is taking in TASKS.md: its code is not in yet"
    for a in job.get("after", []):
        if (st["jobs"].get(a) or {}).get("status") != "done":
            return "blocked", f"after {a}"
    if job.get("not_before") and now() < datetime.datetime.fromisoformat(job["not_before"]):
        return "blocked", f"not before {job['not_before']}"
    if (job.get("when") == "night" or job.get("kind") == "country") and not is_night():
        return "blocked", "night only"
    return "ready", ""


def snapshot():
    """Jobs with their status, and what is running."""
    jobs, st, taken = load_queue(), load_state(), taken_tasks()
    rows = [(j, *job_status(j, st, taken)) for j in jobs]
    return rows, st


def why_not(job, rows):
    """None if the job may start now, else the first rule that stops it; the claim is the exec's."""
    q = paths()
    if q.STOP.exists():
        return "STOP file: " + q.STOP.read_text(encoding="utf-8", errors="replace").strip()
    if shared_lock.lock_file_live(q.WORK / "landing.lock"):
        return "a landing is under way"
    free_gb = shutil.disk_usage(q.TW).free / 1e9
    keep = MIN_FREE_GB if writes_packs(job) else FLOOR_GB
    if free_gb - job.get("need_gb", 0) < keep:
        return f"{free_gb:.0f} GB of disk free; it needs {job.get('need_gb', 0):g} and {keep:g} stay free"
    waiting = ledger.load_waiting()
    if waiting:
        return "a claim is waiting: " + ", ".join(f"{w['name']} ({w['cores']})" for w in waiting)
    for j, s, _ in rows:
        if s == "running" and overlaps(j, job):
            return f"{j['id']} is running and writes the same"
    if writes_packs(job):
        owner = run_owns_packs()
        if owner:
            return f"a run owns data/packs: {owner}"
        if shared_lock.lock_file_live(q.WORK / "snapbuild.lock"):
            return "8800 is building (snapbuild.lock)"
    cap, claims = ledger.load()
    claims, _ = ledger.prune(claims)
    pool_cap = ledger.POOLS[WORLD_POOL]
    pool_held = ledger.claimed(claims, WORLD_POOL)
    free = cap - ledger.claimed(claims)
    need = job.get("min", job["cores"])
    if need > pool_cap - pool_held:
        return f"{WORLD_POOL} pool uses {pool_held} of {pool_cap}; it needs {need}"
    if need > free:
        return f"{free} of cap {cap} free; it needs {need}"
    return None


def top_ready(rows):
    return next((j for j, s, _ in rows if s == "ready"), None)


def tick():
    """Start the top ready job if it may start; returns what happened in a line."""
    rows, st = snapshot()

    def mark_dead(st):
        # read again under the lock: a job's process records its end under it before it exits, so a running record
        # whose process is gone here really died
        for rec in st["jobs"].values():
            if rec.get("status") == "running" and not pid_alive(rec.get("pid")):
                rec.update(status="failed", why="its process died", ended=stamp())
    change_state(mark_dead)
    job = top_ready(rows)
    if job is None:
        return "nothing ready"
    why = why_not(job, rows)
    if why:
        return f"{job['id']} waits: {why}"
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "exec", job["id"]], cwd=str(paths().MAPS), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=NO_WINDOW if os.name == "nt" else 0)
    return f"started {job['id']}"


def leftover(rows):
    """Whether the runner has anything left to wait for: a job running or ready, one blocked only by the clock, or
    one after such a job."""
    live = {j["id"] for j, s, r in rows if s in ("running", "ready") or (s == "blocked" and not r.startswith("after "))}
    grew = True
    while grew:
        grew = False
        for j, s, r in rows:
            if j["id"] not in live and s == "blocked" and r[len("after "):] in live:
                live.add(j["id"])
                grew = True
    return bool(live)


def run(why=None):
    q = paths()
    if shared_lock.is_held("rebuildq-runner", root=q.TW):
        print("a runner is already running")
        return 1
    if q.STOP.exists() and not retry(load_queue(), why):
        return 1
    q.STOP.unlink(missing_ok=True)
    with shared_lock.held("rebuildq-runner", "rebuildq run", root=q.TW):
        while True:
            print(stamp(), tick(), flush=True)
            rows, _ = snapshot()
            if q.STOP.exists():
                if not any(s == "running" for _, s, _ in rows):
                    print(stamp(), "stopped")
                    return 0
            elif not leftover(rows):
                print(stamp(), "nothing left to start")
                return 0
            time.sleep(TICK_S)


def retry(jobs, why, forget=False):
    """Let `jobs` run again: "again" forgets their records (forget), "run" clears STOP over its faulted ones. Refused,
    saying so, while one failed unchanged and no why is given; a why is kept on the record. True when allowed."""
    def go(st):
        recs = {j["id"]: st["jobs"].get(j["id"]) or {} for j in jobs}
        if not forget:
            recs = {jid: r for jid, r in recs.items() if r.get("status") == "faulted"}
        refused = [w for j in jobs if j["id"] in recs and (w := unchanged(j, recs[j["id"]]))]
        if refused and not why:
            print("\n".join(refused))
            return False
        for jid, rec in recs.items():
            if forget:
                st["jobs"].pop(jid, None)
                if why:
                    st["jobs"][jid] = {"again": why}
                print(f"{jid} forgotten")
            elif why:
                rec["again"] = why
        return True
    return change_state(go)


def backup(job):
    """data/packs hard-linked into data/work/pre-<task>/ (every pack writer replaces files, so a link keeps the old
    file at no space). Kept if it is already there: the first backup of a task is the state before it."""
    dest = backup_dir(job) / "packs"
    if dest.exists():
        return dest, "kept"
    src = twpaths.data() / "packs"
    tmp = dest.with_name("packs.part")
    shutil.rmtree(tmp, ignore_errors=True)
    n = 0
    for root, _, files in os.walk(src):
        rel = Path(root).relative_to(src)
        (tmp / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            os.link(Path(root) / f, tmp / rel / f)
            n += 1
    os.replace(tmp, dest)
    return dest, f"{n} files"


KEEP_BACKUPS = 2


def backup_dir(job):
    return paths().WORK / f"pre-{(job.get('task') or job['id']).replace('-', '')}"


def prune_backup(job, jobs, st, keep=KEEP_BACKUPS):
    """A job that ended clean drops its own backup, unless it is one of the newest `keep` backups in data/work or another
    job of the same task has not ended yet (it would restart from a later state). Returns what it did, or None."""
    dest = backup_dir(job)
    if not (dest / "packs").is_dir():
        return None
    task = job.get("task") or job["id"]
    for j in jobs:
        if j["id"] != job["id"] and (j.get("task") or j["id"]) == task and \
                (st["jobs"].get(j["id"]) or {}).get("status") not in ("done", "failed", "not frozen"):
            return f"{dest.name} kept: {j['id']} of the same task has not ended"
    newest = sorted((d for d in paths().WORK.glob("pre-*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)[:keep]
    if dest in newest:
        return f"{dest.name} kept: one of the newest {keep} backups"
    shutil.rmtree(dest, ignore_errors=True)
    return f"{dest.name} deleted"


def exec_job(jid):
    job = next((j for j in load_queue() if j["id"] == jid), None)
    if job is None:
        return f"no job {jid}"
    q = paths()
    q.LOGS.mkdir(parents=True, exist_ok=True)
    log = q.LOGS / f"{jid}-{now().strftime('%Y%m%d-%H%M%S')}.log"

    def begin(st):
        old = st["jobs"].get(jid) or {}
        if old.get("status") == "running" and pid_alive(old.get("pid")):
            return False
        st["jobs"][jid] = {"status": "running", "pid": os.getpid(), "started": stamp(), "log": str(log),
                           **({"again": old["again"]} if old.get("again") else {})}
        return True
    if not change_state(begin):
        return f"{jid} is already running"

    def unstart(st):
        st["jobs"].pop(jid, None)
    name = f"rq-{jid}"
    pool_env = {**os.environ, ledger.POOL_ENV: WORLD_POOL}
    r = subprocess.run([sys.executable, str(CORES), "claim", str(job["cores"]), name, "--pid", str(os.getpid()),
                        "--min", str(job.get("min", job["cores"])), "--timeout", "0", f"rebuildq {jid}: {job['what']}"[:120]],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=pool_env,
                       creationflags=NO_WINDOW if os.name == "nt" else 0)
    if r.returncode != 0:
        change_state(unstart)
        return f"{jid}: no cores ({r.stderr.strip()})"
    granted = int(r.stdout.strip().splitlines()[-1])
    rc, why, on, freeze_err = None, "", None, None
    try:
        with open(log, "w", encoding="utf-8", errors="replace") as out, contextlib.ExitStack() as hold:
            out.write(f"{stamp()} rebuildq {jid} ({job.get('task', '')}): {job['what']}; {granted} cores\n")
            if writes_packs(job) and job.get("locks", "packs") == "packs":
                if shared_lock.is_held("packs", root=q.TW):
                    change_state(unstart)
                    return f"{jid}: the packs lock was taken meanwhile"
                hold.enter_context(shared_lock.held("packs", f"rebuildq {jid}", root=q.TW, say=lambda s: out.write(s + "\n")))
                owner = run_owns_packs_but_packs()
                if owner:       # a run started between the check and the lock
                    change_state(unstart)
                    return f"{jid}: {owner}"
            if writes_packs(job) and job.get("backup", True):
                dest, what = backup(job)
                out.write(f"{stamp()} backup {dest}: {what}\n")
            cmd = [str(a).replace("{py}", str(q.PY)).replace("{cores}", str(granted)).replace("{maps}", str(q.MAPS))
                   for a in job["cmd"]]
            env = {**pool_env, "TW_CORES": str(granted), "REBUILDQ_JOB": jid, "PYTHONUNBUFFERED": "1"}
            if not env.get("TW_SIM_DIR"):
                sim = hold.enter_context(simbin.frozen_sim(q.TW, say=lambda s: out.write(f"{stamp()} {s.strip()}\n")))
                if sim is not None:
                    env["TW_SIM_DIR"] = str(sim)
                    out.write(f"{stamp()} sim/ frozen at {sim}\n")
            out.write(f"{stamp()} {subprocess.list2cmdline(cmd)}\n")
            out.flush()
            on = simbin.ran_on(q.TW, *job_entries(job))   # at the start: a fix landing mid-run was not tried
            rc = subprocess.run(cmd, cwd=str(q.MAPS), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, creationflags=NO_WINDOW if os.name == "nt" else 0).returncode
            out.write(f"{stamp()} exit {rc}\n")
            if rc == 0 and job.get("writes") and job.get("kind") != "check":
                freeze_err = finish_data(job, out, owned=writes_packs(job) and job.get("locks", "packs") == "packs")
            if rc == 0 and writes_packs(job) and job.get("backup", True):
                what = prune_backup(job, load_queue(), load_state())
                if what:
                    out.write(f"{stamp()} backup: {what}\n")
    except Exception as e:  # noqa: BLE001 (the record must say why whatever went wrong)
        why = f"{type(e).__name__}: {e}"
    finally:
        subprocess.run([sys.executable, str(CORES), "release", name], capture_output=True,
                       creationflags=NO_WINDOW if os.name == "nt" else 0)

    why = why or (run_fault(log) if rc else "")
    status = "faulted" if why else "failed" if rc else "not frozen" if freeze_err else "done"
    if why:
        q.STOP.write_text(f"{stamp()} {jid}: {why} (see {log})", encoding="utf-8")
    if freeze_err and not why and not rc:
        tell_not_frozen(jid, job, freeze_err, log)

    fields = dict(status=status, rc=rc, ended=stamp(), why=why or freeze_err or (f"exit {rc}" if rc else ""))
    if status != "done" and on:
        fields["ran_on"] = on

    def end(st):
        if (st["jobs"].get(jid) or {}).get("pid") != os.getpid():
            return
        st["jobs"][jid].update(fields)
        with open(log, "a", encoding="utf-8") as out:
            out.write(f"{stamp()}{END}{json.dumps(st['jobs'][jid], ensure_ascii=False)}\n")
    change_state(end)
    return f"{jid}: {status} {why or rc}"


def run_fault(log):
    """The log's first line saying the run itself broke (FAULT), or None."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return next((ln.strip()[:300] for ln in text.splitlines() if FAULT.search(ln)), None)


def tell_not_frozen(jid, job, err, log):
    """T-5896 (E): notify the orchestrator via tell.py when a clean data job's freeze is refused or fails."""
    q = paths()
    tell = q.TW / "tools" / "tell.py"
    if not tell.is_file():
        return
    msg = f"rebuildq job {jid} ({job.get('task', '')}) ended clean but freeze was refused: {err} (see {log})"
    try:
        subprocess.run([str(q.PY), str(tell), "send", msg, "--need", "--title", f"rebuildq {jid} not frozen",
                        "--from", "rebuildq"], cwd=str(q.MAPS), capture_output=True,
                       creationflags=NO_WINDOW if os.name == "nt" else 0, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def finish_data(job, out, owned):
    """T-4760, T-5896: a job that wrote data and ended clean freezes first (when it held the packs lock and no run is
    live; a job that takes the packs lock itself, like light_pass or a join, freezes on its own), then commits dirty
    pipeline files and syncs master's game json from the newest passing freeze (run_commit.commit). Returns the freeze
    error string when the freeze was refused or failed, else None."""
    def say(s):
        out.write(f"{stamp()} {s.strip()}\n")
    tw = paths().TW
    freeze_err = None
    if owned and not freeze.live_runs(tw):
        try:
            freeze.freeze(tw, f"rebuildq {job['id']}", locked=True)
        except SystemExit as x:
            freeze_err = str(x)[:300]
            say(f"not frozen: {x}")
        except Exception as e:  # noqa: BLE001
            freeze_err = f"{type(e).__name__}: {e}"[:300]
            say(f"freeze failed: {freeze_err}")
    what, problem = run_commit.commit(tw, f"rebuildq {job['id']} ({job.get('task', '')})", say=say)
    say(f"run commit: {what}")
    if problem:
        say(f"PROBLEM: {problem}")
    return freeze_err


def run_owns_packs_but_packs():
    """run_owns_packs for a process holding the packs lock itself (its own lock reads as held)."""
    q = paths()
    locks = q.WORK / "world_run" / "locks"
    for p in sorted(locks.glob("batch-*.lock")) + sorted(locks.glob("gate-*.lock")):
        if shared_lock.is_held(p.stem, root=q.TW):
            return f"{p.stem} is held"
    return None


def age(t):
    s = int((now() - datetime.datetime.fromisoformat(t)).total_seconds())
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m"


def status(as_json):
    rows, st = snapshot()
    top = top_ready(rows)
    gate = why_not(top, rows) if top else None
    out = []
    for j, s, why in rows:
        rec = st["jobs"].get(j["id"]) or {}
        if j is top:
            why = gate or "starts at the next tick"
        out.append({"id": j["id"], "task": j.get("task"), "what": j["what"], "cores": j["cores"], "status": s,
                    "why": why, "started": rec.get("started"), "ended": rec.get("ended"), "log": rec.get("log")})
    if as_json:
        ended = sorted((r for r in out if r["ended"]), key=lambda r: r["ended"])
        print(json.dumps({"jobs": out, "running": [r for r in out if r["status"] == "running"],
                          "queued": sum(r["status"] in ("ready", "blocked") for r in out),
                          "waits": sum(r["status"] == "waits" for r in out),
                          "last": ended[-1] if ended else None,
                          "runner": shared_lock.is_held("rebuildq-runner", root=paths().TW)}, ensure_ascii=False))
        return
    if not out:
        print(f"no jobs in {paths().QUEUE}")
    for r in out:
        when = f" {age(r['ended'])} ago" if r["ended"] else (f" for {age(r['started'])}" if r["status"] == "running" else "")
        print(f"{r['id']:22} {r['status']:8} {r['cores']:>2}  {r['task'] or '':7} {r['what'][:60]}{when}"
              + (f"\n{'':24}{r['why']}" if r["why"] else ""))
    print("runner: " + ("running" if shared_lock.is_held("rebuildq-runner", root=paths().TW) else "not running"))


def refused_flag(script, flag):
    """Whether a script refuses a flag it is given, unconditionally: `if "<flag>" in sys.argv:` straight into a
    SystemExit. T-4673: a copy of plan_edit.py made for dry runs refused --go, and five queued jobs ran it."""
    try:
        text = script.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return bool(re.search(r"if\s+[\"']" + re.escape(flag) + r"[\"']\s+in\s+sys\.argv[^\n]*\n(?:\s*#[^\n]*\n)*\s*raise\s+SystemExit", text))


def sibling_imports(script):
    """The modules a script imports that sit beside it, when the script never touches sys.path: run as `python -I`
    (as the queue's commands are) it cannot find them."""
    import ast
    try:
        src = script.read_text(encoding="utf-8-sig")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return []
    if "sys.path" in src:
        return []
    found = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names = [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            names = [n.module.split(".")[0]]
        else:
            continue
        found.update(m for m in names if (script.parent / (m + ".py")).exists())
    return sorted(found)


def check_command(jid, cmd):
    """Problems with a job's command that would make it fail when it runs: a script that is not there, or one that
    refuses a flag the job passes (apply flags such as --go)."""
    bad = []
    maps = twpaths.maps()
    args = [str(a).replace("{maps}", str(maps)) for a in cmd]
    for a in args:
        if a.startswith("-") or a.startswith("{") or not re.search(r"\.(py|mjs|cmd|ps1)$", a):
            continue
        path = Path(a) if Path(a).is_absolute() else maps / a
        if not path.exists():
            bad.append(f"{jid}: {a} is not there")
        elif path.suffix == ".py":
            if "-I" in args and (sib := sibling_imports(path)):
                bad.append(f"{jid}: {a} imports {', '.join(sib)} from its own folder and sets no sys.path, so python -I cannot find them")
            for flag in (x for x in args if x.startswith("--")):
                if refused_flag(path, flag):
                    bad.append(f"{jid}: {a} refuses {flag}, so the job always fails")
    return bad


def check():
    jobs, bad, seen = load_queue(), [], set()
    for j in jobs:
        jid = j.get("id", "?")
        if jid in seen:
            bad.append(f"{jid}: twice")
        seen.add(jid)
        for k in ("id", "what", "cmd", "cores"):
            if k not in j:
                bad.append(f"{jid}: no {k}")
        for k in set(j) - FIELDS:
            bad.append(f"{jid}: unknown field {k}")
        if j.get("kind", "rebuild") not in KINDS:
            bad.append(f"{jid}: kind {j.get('kind')}")
        if j.get("when", "any") not in ("any", "night"):
            bad.append(f"{jid}: when {j.get('when')}")
        if j.get("locks", "packs") not in ("packs", "own"):
            bad.append(f"{jid}: locks {j.get('locks')}")
        if not re.fullmatch(r"[a-z0-9-]+", str(jid)):
            bad.append(f"{jid}: an id is lowercase letters, digits and dashes")
        if not isinstance(j.get("cmd"), list):
            bad.append(f"{jid}: cmd is a list of arguments")
        if isinstance(j.get("cmd"), list):
            bad.extend(check_command(jid, j["cmd"]))
        if "asked" in j and not (isinstance(j["asked"], dict) and re.fullmatch(r"\d{4}-\d\d-\d\d", str(j["asked"].get("on")))
                                 and str(j["asked"].get("words") or "").strip()):
            bad.append(f"{jid}: asked is {{\"on\": \"YYYY-MM-DD\", \"words\": \"her words\"}}")
        if isinstance(j.get("cores"), int) and j["cores"] > ledger.MACHINE:
            bad.append(f"{jid}: {j['cores']} cores")
        low = j.get("min", j.get("cores"))
        world_cap = ledger.POOLS[WORLD_POOL]
        if isinstance(low, int) and low > world_cap:
            bad.append(f"{jid}: min {low} is above the {WORLD_POOL} pool's {world_cap} cores (can never start)")
    for j in jobs:
        for a in j.get("after", []):
            if a not in seen:
                bad.append(f"{j['id']}: after {a}, which is not in the queue")
    print("\n".join(bad) or f"{len(jobs)} jobs, all well formed")
    return 1 if bad else 0


def main(argv):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    cmd = argv[0] if argv else ""
    if cmd == "status":
        return status("--json" in argv)
    if cmd == "tick":
        print(tick())
        return 0
    if cmd == "run":
        return run(retry_why(argv))
    if cmd == "stop":
        q = paths()
        q.STATE_DIR.mkdir(parents=True, exist_ok=True)
        q.STOP.write_text(stamp(), encoding="utf-8")
        print("the runner starts nothing more; a job running finishes")
        return 0
    if cmd == "again" and (len(argv) == 2 or len(argv) == 4 and argv[2] == "--why"):
        job = next((j for j in load_queue() if j["id"] == argv[1]), {"id": argv[1]})
        return 0 if retry([job], retry_why(argv), forget=True) else 1
    if cmd == "check":
        return check()
    if cmd == "exec" and len(argv) == 2:
        print(exec_job(argv[1]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
