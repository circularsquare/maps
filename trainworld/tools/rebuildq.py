"""T-4655: the rebuild queue. Jobs that wait for spare cores (rebuilds that need no agent, checks over the data),
started one at a time in their turn for cores, so free compute does queued work.

    venv\Scripts\python.exe trainworld/tools/rebuildq.py status [--json]   every job and why it is or isn't starting
    venv\Scripts\python.exe trainworld/tools/rebuildq.py busy              refuse a landing while job code is in use (one path per stdin line)
    venv\Scripts\python.exe trainworld/tools/rebuildq.py tables            world outputs outside the compiled simulation
    venv\Scripts\python.exe trainworld/tools/rebuildq.py tick              start the top ready job if it may start now (hand tick does not reap spawn faults or .err files; use run)
    venv\Scripts\python.exe trainworld/tools/rebuildq.py run [--why W]     tick every minute (every 10 seconds while in line for cores) until nothing is left to start
    venv\Scripts\python.exe trainworld/tools/rebuildq.py pause             the runner starts nothing more and ends (a job running finishes)
    venv\Scripts\python.exe trainworld/tools/rebuildq.py again <id> [--why W]
                                                                           retry a job still in the queue
    venv\Scripts\python.exe trainworld/tools/rebuildq.py check             the queue file's format, that each command's script is there and does not refuse a flag it is given (--go), and that no two unfinished jobs build the same rows

Only rebuildq.py edits notes/rebuildq.json in the main tree, top job first:

    add <file.json> [--before <id>]     one job or a list, each with a fresh id and open task
    set <id> <field> <json>             null removes a field (except id and hold)
    hold <id...> --until T-1,a-2026-12-15-3,v0.6 [--why text]
    hold <id...> --her "words" [--on YYYY-MM-DD]
    lift <id...>                        even an expired hold needs review before lifting
    drop <id...>                        include jobs that depend on the ones dropped
    cores <n>                           set world_cores

    {"world_cores": 6,                   cores (1..POOLS["world"]) for every {cores} job with no "cores" of its own
     "jobs": [{
      "id": "t1988-air",                 short and unique; its claim in cores.py is rq-<id>
      "task": "T-1988",
      "what": "every market pack's airports and direct routes refreshed",
      "cmd": ["{py}", "-I", "trainworld/pipeline/market_zones.py", "--air"],
                                         run from the maps root; {py} the venv's python, {cores} the cores granted;
                                         a .cmd file runs as ["cmd", "/c", "path\\to.cmd"]
      "cores": 2, "min": 2,              optional when cmd uses {cores} (then wants world_cores, starts with min(min or 4, world_cores));
                                         a job with its own "cores" keeps it (default min: cores)
      "writes": ["packs", "registry"],   what it writes; two jobs sharing a tag never run at once ("packs" meets
                                         "packs:<anything>")
      "locks": "packs",                  "packs" (default when writes has packs): the runner holds the world run's
                                         packs lock for the job; "own": the command takes it itself (light_pass, a join)
      "backup": true,                    packs writers: data/packs hard-linked into data/work/pre-<task>/ first
                                         (default true; false when the command backs up itself);
                                         a clean end deletes it unless it is one of the 2 newest in data/work or
                                         another job of the task is still to end; a failed job keeps it
      "kind": "rebuild",                 rebuild | check | country (runs like rebuild)
      "after": ["other-id"],             jobs that must have ended clean first
      "folded_into": "other-id",         never runs: its rows ride along other-id and it ends done when other-id does
      "again_after": "other-id",         builds the same rows again after other-id (in after chain, different task id)
      "rows": ["abc", "def"],            required on unreadable packs writers (build_city.py, .ps1/.cmd); refused on readable commands
      "not_before": "2026-11-29T09:00",  local time
      "gives_way": true,                 true or absent: stands in no line for cores and starts only when nobody waits for
                                         any (a big run at night)
      "hold": {"until": ["T-1"], "why": "..."}, or {"her": {"on": "2026-12-15", "words": "..."}}
      "need_gb": 3,                      disk the job takes before it ends (a rebuild's backup); it starts only when free disk
                                         stays at or above MIN_FREE_GB (40; FLOOR_GB, 5, for a job that writes no packs) after it
      "asked": {"on": "2026-11-28", "words": "..."},
                                         set when Anita asked for it: the date and her words, so tools/stalled.py names
                                         it her way if it fails or waits over a day (without it, the task's Context)
      "est_min": 5}]}

A job is ready when it is not held, its after jobs are done, it is past any not_before, and its task is open and not marked taking in
TASKS.md (an agent is still on the task's code: a job run before that code is in does nothing, T-5708).
A job starts only when all of these hold (status prints the first that doesn't):
  - no STOP file (data/work/rebuildq/STOP), no landing under way (data/work/landing.lock, held until its commit is in; the
    main tree's WASM rebuild after it doesn't stop a job, whose gates wait for it themselves)
  - the disk keeps MIN_FREE_GB free beyond the job's need_gb, a packs writer's room to rewrite packs; FLOOR_GB for any
    other job (REBUILDQ_MIN_FREE_GB overrides MIN_FREE_GB, for tests)
  - the job's cores fit inside the world pool (cores.py POOLS["world"])
  - a packs writer: no world run owns data/packs (no batch-*, gate-* or packs lock held) and 8800 isn't building
    (data/work/snapbuild.lock, snap8800.py)
  - nothing running shares one of its writes tags
  - last, its turn for cores: once the rest holds, the runner stands in cores.py's line for it under its claim's name, and
    it starts when there is room beside every claim that has waited longer. Any other refusal takes it out of the line, so
    it keeps no cores idle; back in, it has the place it had. A gives_way job starts only when no claim waits at all
Only the top job that is ready (not held, its after jobs done, past any not_before, no overlap) is considered; if it doesn't fit
the cores, nothing starts, so a big job isn't starved by small ones below it.

Each job runs in its own process (rebuildq.py exec <id>), which claims the cores with its own pid (TW_CORES=<granted> for
the command, so a child that claims honours it), freezes sim/ before taking the packs lock and making the backup, runs the command with its
output in artifacts/trainworld/rebuildq/<id>-<stamp>.log, and records the end in data/work/rebuildq/state.json. A job
that ends clean after writing data freezes under the runner's packs lock if it owns it, then commits after releasing the lock (T-4760,
run_commit.py and freeze.py; a live world run does both at its own end); a job
that reports held countries at the end of its packs lock keeps its backup until its countries
clear on the fit board. Then it counts as done and normal pruning applies. A failed job stays failed until "again".
A run fault is not the job's failure
(T-5708; its log says RUN FAULT or that sim/ did not compile, or the runner itself raised): the job stays ready and the
runner writes STOP with the reason, so one fault does not fail every job behind it; "run" again clears STOP.
A failed or faulted record keeps simbin.ran_on, a stamp of the code and of the job's entry and plan rows (T-5719): "again",
and "run" over a faulted job, refuse while it still matches, unless --why "<diagnosis or T-id>" (40 characters or more,
kept on the record as "again", which tools/stalled.py shows beside the next failure). Each end is also written to the
job's log, so a state.json lost or corrupt is read back from the logs and a failed job stays failed. The runner never runs as a standing process
by itself: the orchestrator starts it (tools/country/start_hidden.ps1 on a .cmd) and it ends when nothing is left to
start. Every path is asked of tools/twpaths.py at its use (the main tree's, or a test's own from tools/testroot.py).
"""
import argparse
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
import uuid
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
_maps = HERE.parents[1]
CORES = _maps / "cores.py"      # this tree's copy; any copy uses the main tree's ledger
ROOT_PATHS = ("MAPS", "TW", "QUEUE", "WORK", "STATE_DIR", "STATE", "STOP", "LOGS", "PY")
TICK_S = int(os.environ.get("REBUILDQ_TICK", 60))
LINE_S = min(TICK_S, 10)        # between looks while in line: cores are kept for the job until the next one
WORLD_POOL = "world"            # pool name in cores.py POOLS
DEFAULT_MIN = 4                 # default minimum cores for a {cores} job sized by world_cores
MIN_FREE_GB = float(os.environ.get("REBUILDQ_MIN_FREE_GB", 40))
FLOOR_GB = 5
# a fault of the machinery the job runs on, not of the job (world_run.py prints RUN FAULT; a sim/ copy that won't build)
FAULT = re.compile(r"RUN FAULT|did not compile|could not compile")
EXIT_RE = re.compile(r" exit (-?\d+)\s*$")
KINDS = ("rebuild", "check", "country")
ENDED = ("done", "failed", "not frozen")
FINISHED = (*ENDED, "fit held", "stopped")
FIELDS = {"id", "task", "what", "cmd", "cores", "min", "writes", "locks", "backup", "kind", "after",
          "not_before", "hold", "est_min", "need_gb", "note", "asked", "folded_into", "again_after", "rows",
          "gives_way"}
NO_WINDOW = 0x08000000

sys.path.insert(0, str(HERE.parent / "pipeline"))
import fit_board  # noqa: E402
import freeze  # noqa: E402
import run_report  # noqa: E402
import run_commit  # noqa: E402
import shared_lock  # noqa: E402
import simbin  # noqa: E402
import world_run  # noqa: E402

sys.path.insert(0, str(_maps))
import cores as ledger  # noqa: E402

sys.path.insert(0, str(HERE))
import inbox  # noqa: E402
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


def load_queue_data():
    try:
        return shared_lock.read_json(paths().QUEUE)
    except FileNotFoundError:
        return {}


def load_queue():
    return load_queue_data().get("jobs", [])


def load_world_cores():
    return load_queue_data().get("world_cores")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def uses_cores(job):
    cmd = job.get("cmd")
    return isinstance(cmd, list) and any("{cores}" in str(a) for a in cmd)


def job_cores(job, world_cores=None):
    """(want, min) cores for `job`. A job with its own `cores` keeps it; a `{cores}` job with no `cores` wants
    `world_cores` and starts with min(its `min` or DEFAULT_MIN, world_cores)."""
    if "cores" in job:
        want = job["cores"]
        return want, job.get("min", want)
    if uses_cores(job):
        wc = load_world_cores() if world_cores is None else world_cores
        if wc is None:
            return None, None
        low = job.get("min", DEFAULT_MIN)
        return wc, min(low, wc) if _is_int(low) and _is_int(wc) else low
    return None, None


def load_state():
    try:
        return shared_lock.read_json(paths().STATE)
    except (FileNotFoundError, ValueError):
        return {"jobs": ended_from_logs()}


END = " rebuildq end: "
LOG_NAME = re.compile(r"^(.+)-(\d{8}-\d{6})\.log$")


def end_record(line):
    try:
        return json.loads(line.split(END, 1)[1]) if END in line else {}
    except ValueError:
        return {}


def ended_from_logs():
    """Recover the newest END records, including done jobs that dependencies may still name."""
    newest = {}
    for p in sorted(paths().LOGS.glob("*.log")) if paths().LOGS.is_dir() else []:
        m = LOG_NAME.match(p.name)
        if m:
            newest[m.group(1)] = p
    out = {}
    for jid, p in newest.items():
        line = next((ln for ln in reversed(p.read_text(encoding="utf-8", errors="replace").splitlines()) if END in ln), "")
        rec = end_record(line)
        if rec.get("status") in (*FINISHED, "faulted"):
            out[jid] = rec
    return out


class InvalidPlaces(ValueError):
    """A job's selection can become invalid between queue validation and launch."""


def command(cmd):
    """The queue's executable script and its arguments, ignoring Python interpreter options."""
    if cmd and Path(cmd[0]).name.lower() in ("{py}", "python", "python3", "python.exe", "python3.exe"):
        cmd = cmd[1:]
        while cmd and cmd[0] in ("-I", "-u", "-B"):
            cmd = cmd[1:]
    return (Path(cmd[0]).name.lower(), cmd[1:]) if cmd else ("", [])


def named_job(args):
    if not args or args[0] not in world_run.KINDS:
        raise InvalidPlaces(f"bad world_run args: expected one of {', '.join(world_run.KINDS)}")
    try:
        opts = world_run.parse_kind(args[0], args[1:])
        root = Path(opts["root"].replace("{maps}", str(paths().MAPS))) if opts["root"] else paths().TW
        return opts, world_run.places(args[0], opts["names"], root)
    except (SystemExit, OSError, ValueError, KeyError) as e:
        raise InvalidPlaces(f"bad world_run args: {e}") from e


def job_entries(job, launch=None):
    """Stamp the queue entry and selected inputs. Pin a launching command to those same ids."""
    cmd = [str(a) for a in job.get("cmd", [])]
    script, args = command(cmd)
    if script == "world_run.py":
        opts, selected = named_job(args)
        if launch is not None:
            pos = next(i for i in range(len(cmd) - len(args) + 1, len(cmd))
                       if cmd[i] == opts["names"] and cmd[i - 1] not in ("--root", "--jobs", "--why", "--fresh"))
            launch[pos] = ",".join(selected)
        return [job, *selected.values()]
    return [job]


def unchanged(job, rec):
    """Why a retry of a failed or faulted job is refused (nothing changed since), or None."""
    if rec.get("status") not in ("failed", "faulted"):
        return None
    try:
        entries = job_entries(job)
    except InvalidPlaces as e:
        return f"{job['id']}: {e}"
    if not simbin.unchanged(paths().TW, rec, *entries):
        return None
    return (f"{job['id']}: nothing changed since {rec.get('ended')}: {rec.get('why')} (see {rec.get('log')}); land a fix "
            f"or change its entry or rows, or say why with --why \"<diagnosis or T-id>\" ({simbin.WHY_MIN} characters or more)")


def flag_value(argv, flag):
    """Value following `flag` in `argv`, or None when `flag` is absent."""
    if flag not in argv:
        return None
    i = argv.index(flag)
    return (argv[i + 1:] or [""])[0]


def log_reason(path):
    """Prefer the run's own summary over individual rows, which can predate this attempt."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f if l.strip()]
    except OSError:
        return "its log is gone"
    if reason := run_report.last_end(lines):
        return reason[:140]
    tests = (lambda l: l.startswith("problem: "),
             lambda l: "refused" in l, lambda l: "did not start" in l, lambda l: re.match(r"\w*(Error|Exception)\b", l))
    body = [l for l in lines if not EXIT_RE.search(l) and END not in l]
    hit = next((l for t in tests for l in body if t(l)), body[-1] if body else "no output")
    hit = re.sub(r"\([^()]{30,}\)", "(...)", hit)
    return hit[:140]


def retry_why(argv):
    """--why's value (simbin.why_given), None when not given."""
    return simbin.why_given(flag_value(argv, "--why"), "--why")


def change(fn, *, edit=False):
    """Publish state first so a removed dependency already has its done record."""
    q = paths()
    q.STATE_DIR.mkdir(parents=True, exist_ok=True)
    with shared_lock.held("rebuildq", "rebuild queue", root=q.TW):
        try:
            data = load_queue_data()
        except (OSError, ValueError):
            if edit:
                raise
            # A broken queue must not prevent recording the end of a live process.
            data = {}
        st = load_state()
        original = json.dumps(data, indent=2, ensure_ascii=False)
        before = json.dumps(st, indent=1, ensure_ascii=False)
        if edit:
            view = task_view()
            old = set(problems(data=data, st=st, view=view))
            out = fn(data, st, view)
            new = [p for p in problems(data=data, st=st, view=view) if p not in old]
            if new:
                raise ValueError("\n".join(new))
        else:
            out = fn(data, st)
        after = json.dumps(st, indent=1, ensure_ascii=False)
        if after != before:
            shared_lock.write_atomic(q.STATE, after + "\n")
        updated = json.dumps(data, indent=2, ensure_ascii=False)
        if updated != original:
            shared_lock.write_atomic(q.QUEUE, updated + "\n")
    return out


def change_state(fn):
    return change(lambda data, st: fn(st))


def writes_packs(job):
    return any(w == "packs" or w.startswith("packs:") for w in job.get("writes", []))


def overlaps(a, b):
    def norm(ws):
        return {"packs" if w.startswith("packs") else w for w in ws}
    return bool(norm(a.get("writes", [])) & norm(b.get("writes", [])))


def pid_alive(pid):
    return bool(pid) and ledger.alive(int(pid))


# Frozen sim/ compiles this game table in via junction.
COMPILED_TABLE = "app/src/game/countryIncome.json"

# The files under checks/ that jobs use, and what uses each. test_rebuildq.py fails when pipeline/ uses another one.
JOB_CHECKS = {
    "checks/pack_gate.py": "world_run.py and light_pass.py gate packs with it",
    "checks/pack_gate_fleet.json": "pack_gate.py reads its ranges",
    "checks/t2213_packs_load.py": "light_pass.py's load step",
    "checks/market_check.py": "queue jobs run it as their command",
    "checks/town_centres.py": "queue jobs run it as their command",
}


def busy(files):
    paths_in_tree = (f.replace("\\", "/").removeprefix("trainworld/") for f in files)
    if not any(
        p == COMPILED_TABLE
        or p in JOB_CHECKS
        or (p.startswith("pipeline/") and not p.endswith(".md") and p not in run_commit.OUTPUTS)
        for p in paths_in_tree
    ):
        return None
    live = {jid: rec for jid, rec in load_state()["jobs"].items()
            if rec.get("status") == "running" and pid_alive(rec.get("pid"))}
    reasons = [f"{jid} started {rec.get('started')} (log {rec.get('log')})" for jid, rec in live.items()]
    root = paths().TW
    for batch in freeze.live_runs(root):
        owner = shared_lock.who(batch, root) or {}
        if run_report.batch_job(owner) not in live:
            reasons.append(f"{batch} held by pid {owner.get('pid')} ({owner.get('what')}) since {owner.get('since')}")
    if reasons:
        return "; ".join(reasons) + ". Pipeline code can't land while it runs: rebuildq.py pause, then finish again once it has ended"
    return None


def run_owns_packs():
    """Why a world run, light pass or freeze owns data/packs now, or None."""
    q = paths()
    locks = q.WORK / "world_run" / "locks"
    for p in sorted(locks.glob("batch-*.lock")) + sorted(locks.glob("gate-*.lock")) + [locks / "packs.lock"]:
        if p.exists() and shared_lock.is_held(p.stem, root=q.TW):
            w = shared_lock.who(p.stem, root=q.TW) or {}
            return f"{p.stem} is held (pid {w.get('pid')}: {w.get('what')})"
    return None


def task_view():
    tw = paths().TW
    root = tasks.Root(str(tw))
    try:
        text = (tw / "TASKS.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        text = None
    view = tasks.ends_of(root, queue_rows=[], heads=tasks.heads_of(text or ""))
    view["taking"] = {t for ids in root.taken_by(text or "").values() for t in ids}
    view["known"] = text is not None
    return view


def her_words(value):
    if not isinstance(value, dict) or set(value) != {"on", "words"}:
        return False
    try:
        return (datetime.date.fromisoformat(value["on"]).isoformat() == value["on"]
                and isinstance(value["words"], str) and bool(value["words"].strip()))
    except (TypeError, ValueError):
        return False


def hold_reason(hold, view, *, fresh=False):
    if isinstance(hold, dict):
        if set(hold) == {"her"} and her_words(hold["her"]):
            return f"her {hold['her']['on'][5:]}: {hold['her']['words']}"
        ids = hold.get("until")
        if (set(hold) == {"until", "why"} and isinstance(hold["why"], str)
                and isinstance(ids, list) and ids and all(isinstance(i, str) for i in ids)):
            pending = []
            for item in ids:
                kind, waits = tasks.wait_item(item, view)
                if kind == "phrase" or (fresh and not waits):
                    raise ValueError(f"{item!r}: expected {tasks.WAIT_FORMS}")
                if waits:
                    pending.append(item)
            why = ": " + hold["why"] if hold["why"] else ""
            if pending:
                return "until " + ", ".join(pending) + why
            return f"hold over, {', '.join(ids)} closed: lift or hold again{why}"
    raise ValueError("hold needs until and why, or her dated words")


def recorded_status(st, jid):
    rec = st["jobs"].get(jid) or {}
    status = rec.get("status")
    if status == "fit held":
        remaining = sorted(set(rec["fit_held"]) & fit_board.held(paths().TW).keys())
        return (status, run_report.fit_message(remaining)) if remaining else ("done", "")
    return status, rec.get("why", "")


def job_status(job, st, view=None):
    """A job a run fault stopped (status faulted) is ready again."""
    s, why = recorded_status(st, job["id"])
    if s == "running":
        return ("running", "") if pid_alive(st["jobs"][job["id"]].get("pid")) else ("failed", "its process died")
    if s in FINISHED:
        return s, why
    view = view or task_view()
    if view["known"] and job.get("task") and job["task"] not in view["heads"]:
        return "waits", f"its task {job['task']} is closed: drop it or set its task"
    if job.get("folded_into"):
        return "waits", f"folded into {job['folded_into']}"
    if "hold" in job:
        try:
            return "waits", hold_reason(job["hold"], view)
        except ValueError as e:
            return "waits", str(e)
    if job.get("task") in view["taking"]:
        return "blocked", f"{job['task']} is taking in TASKS.md: its code is not in yet"
    for a in job.get("after", []):
        if recorded_status(st, a)[0] != "done":
            return "blocked", f"after {a}"
    if job.get("not_before") and now() < datetime.datetime.fromisoformat(job["not_before"]):
        return "blocked", f"not before {job['not_before']}"
    return "ready", ""


def snapshot(data=None, st=None, view=None):
    """Jobs with their status, and what is running."""
    jobs = load_queue() if data is None else data.get("jobs", [])
    st = st or load_state()
    view = view or task_view()
    rows = [(j, *job_status(j, st, view)) for j in jobs]
    return rows, st


def pause_reason(q):
    try:
        return q.STOP.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None


def claim_name(jid):
    return f"rq-{jid}"


def blocked_but_for_cores(job, rows, world_cores=None):
    """The first rule that stops the job whatever its turn for cores, or None."""
    q = paths()
    if (reason := pause_reason(q)) is not None:
        return "STOP file: " + reason
    if shared_lock.lock_file_live(q.WORK / "landing.lock"):
        return "a landing is under way"
    free_gb = shutil.disk_usage(q.TW).free / 1e9
    keep = MIN_FREE_GB if writes_packs(job) else FLOOR_GB
    if free_gb - job.get("need_gb", 0) < keep:
        return f"{free_gb:.0f} GB of disk free; it needs {job.get('need_gb', 0):g} and {keep:g} stay free"
    for j, s, _ in rows:
        if s == "running" and overlaps(j, job):
            return f"{j['id']} is running and writes the same"
    if writes_packs(job):
        owner = run_owns_packs()
        if owner:
            return f"a run owns data/packs: {owner}"
        if shared_lock.lock_file_live(q.WORK / "snapbuild.lock"):
            return "8800 is building (snapbuild.lock)"
    _, need = job_cores(job, world_cores)
    if need is None:
        return f"{job['id']} has no cores and world_cores is not set"
    claims, _ = ledger.prune(ledger.load()[1])
    pool_cap, pool_held = ledger.POOLS[WORLD_POOL], ledger.claimed(claims, WORLD_POOL)
    if need > pool_cap - pool_held:
        return f"{WORLD_POOL} pool uses {pool_held} of {pool_cap}; it needs {need}"
    return None


def waits_for_cores(job, world_cores=None):
    """Why it isn't the job's turn for cores, or None."""
    name, waiting = claim_name(job["id"]), ledger.load_waiting()
    _, need = job_cores(job, world_cores)
    cap, claims = ledger.load()
    claims, _ = ledger.prune(claims)
    if job.get("gives_way"):
        if waiting:
            return "a claim is waiting: " + ", ".join(f"{w['name']} ({w['cores']})" for w in waiting)
        return ledger.refusal(cap, claims, need, ledger.reading())
    others = [c for c in claims if c["name"] != name]
    kept, kept_pools = ledger.ahead(claims, others, name, False)
    why = ledger.refusal(cap, others, need, ledger.reading(), kept)
    pool_cap, pool_held = ledger.POOLS[WORLD_POOL], ledger.claimed(others, WORLD_POOL)
    pool_kept = kept_pools.get(WORLD_POOL, 0)
    if why is None and need > pool_cap - pool_held - pool_kept:
        why = (f"waiting for {need} cores: {WORLD_POOL} pool uses {pool_held} of {pool_cap}, "
               f"{pool_kept} kept for claims waiting longer")
    if why and any(w["name"] == name for w in waiting):
        why = why.replace("waiting for", "in line for", 1)
    return why


def why_not(job, rows, world_cores=None):
    """None if the job may start now, else the first rule that stops it; the claim is the exec's."""
    return blocked_but_for_cores(job, rows, world_cores) or waits_for_cores(job, world_cores)


first_stood = {}        # claim name: when this process first stood in line for that job


def standing():
    """This process's rows in cores.py's line."""
    return [w for w in ledger.load_waiting() if w["pid"] == os.getpid()]


def stand_in_line(job):
    """Hold this process's one place in cores.py's line for `job`, or none. The row outlives the start until the next
    tick, so the exec's claim, which has the same name, has its place."""
    name = job and claim_name(job["id"])
    if not name and not standing():
        return
    with ledger.Locked():
        for w in standing():
            if w["name"] != name:
                ledger.set_waiting(w["name"], 0, False)
        if name:
            since = first_stood.setdefault(name, round(time.time(), 3))
            ledger.set_waiting(name, job_cores(job)[1], True, pool=WORLD_POOL, t=since)


def top_ready(rows):
    return next((j for j, s, _ in rows if s == "ready"), None)


def event_reason(rec):
    """Reason text for a job end: log_reason only for a failed job with a log (not a dead process); else rec['why']."""
    status = rec.get("status")
    why = rec.get("why") or ""
    if status == "failed" and why != "its process died" and rec.get("log"):
        return log_reason(rec["log"])
    return why


MSG_PREFIX = "[rebuildq, automatic]"
MSG_REASON_MAX = 300


def _clip_reason(text):
    """Single-line reason clipped to MSG_REASON_MAX chars so log output cannot inject multi-line text."""
    return " ".join(str(text or "").split())[:MSG_REASON_MAX]


def _task_of(jid):
    """Task id for `jid` from rebuildq.json, or '-' if the queue file is missing or mid-edit."""
    try:
        for j in load_queue():
            if j.get("id") == jid:
                return j.get("task") or "-"
    except (OSError, ValueError):
        pass
    return "-"


def _job_msg(jid, job, rec, extra=""):
    task = (job or {}).get("task") or "-"
    status = rec.get("status") or ""
    reason = _clip_reason(event_reason(rec))
    status_part = f'{status}: "{reason}"' if reason else status
    log_part = f" | log {rec['log']}" if rec.get("log") else ""
    tail = f" | {extra}" if extra else ""
    return f"{MSG_PREFIX} {jid} ({task}) {status_part}{log_part}{tail}"


def mark_dead(st):
    # read again under the lock: a job's process records its end under it before it exits, so a running record
    # whose process is gone here really died. Returns [(jid, rec)] for newly marked dead jobs.
    dead = []
    for jid, rec in st["jobs"].items():
        if rec.get("status") == "running" and not pid_alive(rec.get("pid")):
            rec.update(status="failed", why="its process died", ended=stamp())
            dead.append((jid, dict(rec)))
    return dead


def remove_done(data, st):
    if "jobs" in data:
        data["jobs"] = [j for j in data["jobs"] if st["jobs"].get(j["id"], {}).get("status") != "done"]


def release_fits(data, st):
    released = {jid for jid, rec in st["jobs"].items()
                if rec.get("status") == "fit held" and recorded_status(st, jid)[0] == "done"}
    if not released:
        return
    jobs = data.get("jobs", [])
    for jid in released:
        rec = st["jobs"][jid]
        rec.update(status="done", why="")
        del rec["fit_held"]
    for job in jobs:
        if job["id"] in released and has_backup(job) and not job.get("folded_into"):
            prune_backup(job, jobs, st)


def sweep_dead():
    """Reconcile ended jobs under the state lock before the next start or handoff."""
    def sweep(data, st):
        release_fits(data, st)
        remove_done(data, st)
        return mark_dead(st)
    dead = change(sweep)
    for jid, rec in dead:
        inbox.send(_job_msg(jid, {"task": _task_of(jid)}, rec))
    return dead


def reap_spawned(spawned):
    """Check exec Popen handles kept by `run`. A non-zero exit with no state record carrying its spawn token is a spawn
    fault: mark the job faulted (last stderr line), write STOP, and message the active orchestrator. Exit 0 is a quiet
    wait. Always deletes `exec-<id>.err` after reading it."""
    q = paths()
    for item in list(spawned):
        jid, proc, err_path, token = item
        rc = proc.poll()
        if rc is None:
            continue
        spawned.remove(item)
        last = f"exit {rc}"
        if rc != 0:
            try:
                lines = [l.strip() for l in Path(err_path).read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
                if lines:
                    last = lines[-1][:300]
            except OSError:
                pass
        try:
            Path(err_path).unlink(missing_ok=True)
        except OSError:
            pass
        if rc == 0:
            continue
        why = f"exec crashed before it started: {last}"

        def record_fault(st):
            rec = st["jobs"].get(jid) or {}
            if rec.get("spawn") == token:
                return None
            new_rec = {"status": "faulted", "rc": rc, "why": why, "ended": stamp(),
                       **({"again": rec["again"]} if rec.get("again") else {})}
            st["jobs"][jid] = new_rec
            return dict(new_rec)

        rec = change_state(record_fault)
        if rec is not None:
            q.STATE_DIR.mkdir(parents=True, exist_ok=True)
            q.STOP.write_text(f"{stamp()} {jid}: {why}", encoding="utf-8")
            inbox.send(_job_msg(jid, {"task": _task_of(jid)}, rec))


def tick(spawned=None):
    """Start the top ready job if it may start; returns what happened in a line."""
    if spawned is not None:
        reap_spawned(spawned)
    sweep_dead()
    rows, st = snapshot()
    ready = {claim_name(j["id"]) for j, s, _ in rows if s == "ready"}
    for name in first_stood.keys() - ready:
        del first_stood[name]
    job = top_ready(rows)
    in_line = job and not job.get("gives_way") and not blocked_but_for_cores(job, rows)
    stand_in_line(job if in_line else None)
    if job is None:
        return "nothing ready"
    why = why_not(job, rows)
    if why:
        return f"{job['id']} waits: {why}"
    bad = problems()
    if bad:
        stand_in_line(None)
        q = paths()
        q.STATE_DIR.mkdir(parents=True, exist_ok=True)
        first = _clip_reason(bad[0])
        q.STOP.write_text(f"{stamp()} queue check refused: {first}", encoding="utf-8")
        inbox.send(f'{MSG_PREFIX} queue check refused: "{first}"')
        return f"stopped: {first}"
    q = paths()
    q.STATE_DIR.mkdir(parents=True, exist_ok=True)
    err_path = q.STATE_DIR / f"exec-{job['id']}.err"
    token = uuid.uuid4().hex
    argv = [sys.executable, os.path.abspath(__file__), "exec", job["id"], "--spawn", token]
    with open(err_path, "wb") as errf:
        proc = subprocess.Popen(argv, cwd=str(q.MAPS), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=errf, creationflags=NO_WINDOW if os.name == "nt" else 0)
    if spawned is not None:
        spawned.append((job["id"], proc, err_path, token))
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
    verb, reason = "runner ended", None
    try:
        if q.STOP.exists() and not retry(why):
            verb, reason = "runner not started", "refused: STOP file present and unchanged fault without --why"
            return 1
        q.STOP.unlink(missing_ok=True)
        if shared_lock.is_held("rebuildq-runner", root=q.TW):
            print("live runner carries on")
            verb, reason = "live runner carries on", "no second runner needed"
            return 0
        with shared_lock.held("rebuildq-runner", "rebuildq run", root=q.TW):
            spawned = []
            while True:
                print(stamp(), tick(spawned=spawned), flush=True)
                rows, _ = snapshot()
                if (stop_text := pause_reason(q)) is not None:
                    if not any(s == "running" for _, s, _ in rows):
                        reason = f"stopped: {stop_text}" if stop_text else "stopped"
                        print(stamp(), "stopped")
                        return 0
                elif not leftover(rows):
                    reason = "nothing left to start"
                    print(stamp(), "nothing left to start")
                    return 0
                time.sleep(LINE_S if standing() else TICK_S)
    except BaseException as e:
        reason = f"raised: {type(e).__name__}: {e}"
        raise
    finally:
        if reason:
            inbox.send(f'{MSG_PREFIX} {verb}: "{_clip_reason(reason)}"')


def retry(why, forget=None):
    """'again' forgets one record, 'run' clears STOP over faulted jobs. Refused,
    saying so, while one failed unchanged and no why is given; a why is kept on the record. True when allowed."""
    def go(data, st):
        jobs = data.get("jobs", [])
        if forget is not None:
            jobs = [j for j in jobs if j["id"] == forget]
            if not jobs or st["jobs"].get(forget, {}).get("status") in ("running", "done"):
                print(f"{forget}: no retryable job in the queue")
                return False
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
    return change(go)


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
    shared_lock.publish_dir(tmp, dest)
    return dest, f"{n} files"


KEEP_BACKUPS = 2


def has_backup(job):
    return writes_packs(job) and job.get("backup", True)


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
        if j["id"] != job["id"] and j.get("folded_into") != job["id"] and (j.get("task") or j["id"]) == task and \
                (st["jobs"].get(j["id"]) or {}).get("status") not in ENDED:
            return f"{dest.name} kept: {j['id']} of the same task has not ended"
    newest = sorted((d for d in paths().WORK.glob("pre-*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)[:keep]
    if dest in newest:
        return f"{dest.name} kept: one of the newest {keep} backups"
    shutil.rmtree(dest, ignore_errors=True)
    return f"{dest.name} deleted"


def log_end(rec):
    with open(rec["log"], "a", encoding="utf-8") as out:
        out.write(f"{stamp()}{END}{json.dumps(rec, ensure_ascii=False)}\n")


def job_stop(log, pid):
    return Path(log).with_suffix(f".{pid}.stop")


def stop_job(jid, who, force):
    def request(st):
        rec = st["jobs"].get(jid, {})
        if rec.get("status") != "running" or not pid_alive(rec["pid"]):
            raise SystemExit(f"no live batch or job named {jid}")
        shared_lock.write_atomic(job_stop(rec["log"], rec["pid"]), who)
        if force:
            run_report.kill_tree(rec["pid"], rec["started"], jid)
            rec.update(status="stopped", why=run_report.stop_message(who), rc=run_report.STOPPED, ended=stamp())
            log_end(rec)
    change_state(request)
    print(f"{jid}: stop requested by {who}")


def exec_job(jid, spawn=None):
    job = next((j for j in load_queue() if j["id"] == jid), None)
    if job is None:
        return f"no job {jid}"
    want, low = job_cores(job)
    if want is None or low is None:
        return f"{jid}: no cores (world_cores is not set)"
    q = paths()
    q.LOGS.mkdir(parents=True, exist_ok=True)
    log = q.LOGS / f"{jid}-{now().strftime('%Y%m%d-%H%M%S')}.log"

    def begin(data, st):
        old = st["jobs"].get(jid) or {}
        if spawn and job not in data.get("jobs", []):
            return False
        if job_status(job, st)[0] in ("waits", "blocked") or (spawn and old.get("status") in FINISHED):
            return False
        if old.get("status") == "running" and pid_alive(old.get("pid")):
            return False
        st["jobs"][jid] = {"status": "running", "pid": os.getpid(), "started": stamp(), "log": str(log),
                           **({"spawn": spawn} if spawn else {}),
                           **({"again": old["again"]} if old.get("again") else {})}
        return True
    if not change(begin):
        return f"{jid} is already running or no longer ready"

    def unstart(st):
        st["jobs"].pop(jid, None)
    name = claim_name(jid)
    pool_env = {**os.environ, ledger.POOL_ENV: WORLD_POOL}
    r = subprocess.run([sys.executable, str(CORES), "claim", str(want), name, "--pid", str(os.getpid()),
                        "--min", str(low), "--timeout", "0", f"rebuildq {jid}: {job['what']}"[:120]],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=pool_env,
                       creationflags=NO_WINDOW if os.name == "nt" else 0)
    if r.returncode != 0:
        change_state(unstart)
        return f"{jid}: no cores ({r.stderr.strip()})"
    granted = int(r.stdout.strip().splitlines()[-1])
    rc, why, on, freeze_err, fit_held = None, "", None, None, []
    invalid = None
    request = job_stop(log, os.getpid())
    before = log.with_suffix(".fit-before.json")
    owned = writes_packs(job) and job.get("locks", "packs") == "packs"
    try:
        with open(log, "w", encoding="utf-8", errors="replace") as out, contextlib.ExitStack() as hold:
            out.write(f"{stamp()} rebuildq {jid} ({job.get('task', '')}): {job['what']}; {granted} cores\n")
            env = {**pool_env, "TW_CORES": str(granted), "REBUILDQ_JOB": jid, "PYTHONUNBUFFERED": "1",
                   "TW_JOB_STOP": str(request)}

            def say(s):
                out.write(f"{stamp()} {s.strip()}\n")

            # A landing can take the lock after tick but before begin records this job.
            shared_lock.wait_landing(q.TW, say=say)
            if not env.get("TW_SIM_DIR"):
                sim = hold.enter_context(simbin.frozen_sim(q.TW, say=say))
                if sim is not None:
                    env["TW_SIM_DIR"] = str(sim)
                    env["TW_CARGO_TARGET_DIR"] = str(sim.parent / "target")
                    out.write(f"{stamp()} sim/ frozen at {sim}\n")
            if owned:
                if shared_lock.is_held("packs", root=q.TW):
                    change_state(unstart)
                    return f"{jid}: the packs lock was taken meanwhile"
                hold.enter_context(shared_lock.held("packs", f"rebuildq {jid}", root=q.TW, say=lambda s: out.write(s + "\n")))
                owner = run_owns_packs_but_packs()
                if owner:       # a run started between the check and the lock
                    change_state(unstart)
                    return f"{jid}: {owner}"
                freeze.wait_gates(q.TW)
                data_step(out, env, "fit_board", "stamps", str(before))
            if has_backup(job):
                dest, what = backup(job)
                out.write(f"{stamp()} backup {dest}: {what}\n")
            cmd = [str(a).replace("{py}", str(q.PY)).replace("{cores}", str(granted)).replace("{maps}", str(q.MAPS))
                   for a in job["cmd"]]
            on = simbin.ran_on(q.TW, *job_entries(job, cmd))
            out.write(f"{stamp()} {subprocess.list2cmdline(cmd)}\n")
            out.flush()
            rc = run_logged(cmd, out, env)
            out.write(f"{stamp()} exit {rc}\n")
            if rc == 0 and job.get("writes") and job.get("kind") != "check":
                if owned:
                    freeze_err = finish_data(job, out, env, before)
                hold.close()  # Sync can wait on landing.lock, so it must run outside the packs lock.
                sync_data(job, out)
                if writes_packs(job):
                    out.flush()
                    fit_held = run_report.fit_countries(log)
            if rc == 0 and not (freeze_err or fit_held) and has_backup(job):
                what = prune_backup(job, load_queue(), load_state())
                if what:
                    out.write(f"{stamp()} backup: {what}\n")
    except InvalidPlaces as e:
        invalid = str(e)
    except subprocess.CalledProcessError as e:
        rc = e.returncode
    except Exception as e:  # noqa: BLE001 (the record must say why whatever went wrong)
        why = f"{type(e).__name__}: {e}"
    finally:
        subprocess.run([sys.executable, str(CORES), "release", name], capture_output=True,
                       creationflags=NO_WINDOW if os.name == "nt" else 0)

    who = run_report.stop_by(request)
    if who or rc == run_report.STOPPED:
        status, rc = "stopped", run_report.STOPPED
        why = run_report.stop_message(who or "STOP file")
    elif invalid:
        status, rc, why = "failed", 1, invalid
    elif why or (rc and (why := run_fault(log))):
        status = "faulted"
        q.STOP.write_text(f"{stamp()} {jid}: {why} (see {log})", encoding="utf-8")
    elif rc:
        status, why = "failed", log_reason(log)
    elif freeze_err:
        status, why = "not frozen", freeze_err
    elif fit_held:
        status, why = "fit held", run_report.fit_message(sorted(fit_held))
    else:
        status = "done"

    fields = dict(status=status, rc=rc, ended=stamp(), why=why)
    if status == "fit held":
        fields["fit_held"] = sorted(fit_held)
    elif status != "done" and on:
        fields["ran_on"] = on

    def end(data, st):
        if (st["jobs"].get(jid) or {}).get("pid") != os.getpid():
            return None
        st["jobs"][jid].update(fields)
        for other in data.get("jobs", []):
            if status not in ("done", "fit held") or other.get("folded_into") != jid:
                continue
            fid = other["id"]
            if (st["jobs"].get(fid) or {}).get("status") not in FINISHED:
                st["jobs"][fid] = {"status": status, "why": f"folded into {jid}", "ended": fields["ended"]}
                if status == "fit held":
                    st["jobs"][fid]["fit_held"] = fields["fit_held"]
        remove_done(data, st)
        log_end(st["jobs"][jid])
        return dict(st["jobs"][jid])
    rec = change(end)
    if rec is not None:
        extra = ""
        try:
            if not shared_lock.is_held("rebuildq-runner", root=q.TW):
                try:
                    ready = sum(1 for _, s, _ in snapshot()[0] if s == "ready")
                    extra = f"no runner is running; {ready} jobs ready"
                except (OSError, ValueError):
                    extra = "no runner is running"
        except OSError:
            pass
        inbox.send(_job_msg(jid, job, rec, extra))
    return f"{jid}: {status} {why or rc}"


def run_fault(log):
    """The log's first line saying the run itself broke (FAULT), or None."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return next((ln.strip()[:300] for ln in text.splitlines() if FAULT.search(ln)), None)


def run_logged(cmd, out, env):
    out.flush()
    if run_report.stop_by(env=env):
        return run_report.STOPPED
    rc = subprocess.run(cmd, cwd=str(paths().MAPS), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        env=env, creationflags=NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS if os.name == "nt" else 0).returncode
    return run_report.STOPPED if run_report.stop_by(env=env) else rc


def data_step(out, env, *args):
    q = paths()
    cmd = [str(q.PY), "-I", str(q.TW / "pipeline/world_run.py"), "step", *args]
    if rc := run_logged(cmd, out, env):
        if rc != run_report.STOPPED and args[0] == "fit_board":
            out.write(f"{stamp()} fit {args[1]} failed, exit {rc}\n")
        raise subprocess.CalledProcessError(rc, cmd)


def finish_data(job, out, env, before):
    """Settle and freeze under the same packs lock and code and sim leases as the writer."""
    data_step(out, env, "fit_board", "settle", "--before", str(before))
    try:
        if freeze.live_runs(paths().TW):
            return None
        start = out.tell()
        data_step(out, env, "freeze", "--locked", "--label", f"rebuildq {job['id']}")
        return None
    except subprocess.CalledProcessError as exc:
        if exc.returncode == run_report.STOPPED:
            raise
        # Keep the refusal itself in the job record, even when the writer logged an earlier error.
        with open(out.name, "rb") as log:
            log.seek(start)
            lines = log.read().decode("utf-8", errors="replace").strip().splitlines()
        why = lines[-1][:300] if lines else f"freeze exited {exc.returncode}"
    except Exception as exc:  # noqa: BLE001
        why = f"{type(exc).__name__}: {exc}"[:300]
    out.write(f"{stamp()} not frozen: {why}\n")
    return why


def sync_data(job, out):
    """Sync pipeline outputs even if the freeze was refused."""
    def say(s):
        out.write(f"{stamp()} {s.strip()}\n")
    what, problem = run_commit.commit(paths().TW, f"rebuildq {job['id']} ({job.get('task', '')})", say=say)
    say(f"run commit: {what}")
    if problem:
        say(f"PROBLEM: {problem}")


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


def status_data():
    """Read-only queue snapshot for status(as_json) and handoff.py status --world."""
    wc = load_world_cores()
    rows, st = snapshot()
    top = top_ready(rows)
    gate = why_not(top, rows, wc) if top else None
    out = []
    for j, s, why in rows:
        rec = st["jobs"].get(j["id"]) or {}
        if j is top:
            why = gate or "starts at the next tick"
        want, _ = job_cores(j, wc)
        out.append({"id": j["id"], "task": j.get("task"), "what": j["what"], "cores": want, "status": s,
                    "why": why, "started": rec.get("started"), "ended": rec.get("ended"), "log": rec.get("log")})
    ended = sorted((r for r in out if r["ended"]), key=lambda r: r["ended"])
    return {
        "world_cores": wc, "jobs": out, "running": [r for r in out if r["status"] == "running"],
        "queued": sum(r["status"] in ("ready", "blocked") for r in out),
        "waits": sum(r["status"] == "waits" for r in out),
        "last": ended[-1] if ended else None,
        "runner": shared_lock.is_held("rebuildq-runner", root=paths().TW),
    }


def status(as_json):
    data = status_data()
    if as_json:
        print(json.dumps(data, ensure_ascii=False))
        return
    out = data["jobs"]
    if not out:
        print(f"no jobs in {paths().QUEUE}")
    for r in out:
        when = f" {age(r['ended'])} ago" if r["ended"] else (f" for {age(r['started'])}" if r["status"] == "running" else "")
        cores = "?" if r["cores"] is None else r["cores"]
        print(f"{r['id']:22} {r['status']:8} {cores:>2}  {r['task'] or '':7} {r['what'][:60]}{when}"
              + (f"\n{'':24}{r['why']}" if r["why"] else ""))
    wc = data["world_cores"]
    wc_part = f", world_cores: {wc}" if wc is not None else ""
    print("runner: " + ("running" if data["runner"] else "not running") + wc_part)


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


def job_rows(job, zone_counts=None):
    """Only builds and kits with declared rows guarantee coverage for a folded job."""
    if not isinstance(job.get("cmd"), list):
        return set(), None, set(), False, []
    cmd = [str(a) for a in job["cmd"]]
    script, args = command(cmd)
    rows, task, fold_rows, errs = set(), None, set(), []
    jid = job.get("id", "?")
    unreadable = False
    if script == "world_run.py":
        try:
            opts, selected = named_job(args)
        except InvalidPlaces as e:
            errs.append(f"{jid}: {e}")
        else:
            if writes_packs(job) and job.get("locks") != "own":
                errs.append(f"{jid}: world_run takes its own locks, set locks to own")
            if zone_counts is not None:
                zone_counts[jid] = len(selected)
            rows.update(selected)
            task = opts["task"]
            if opts["kind"] != "solve":
                fold_rows.update(selected)
    else:
        unreadable = any(Path(a).name.lower() == "build_city.py" or Path(a).suffix.lower() in (".ps1", ".cmd")
                         for a in cmd if not a.startswith(("-", "{")))
    if isinstance(job.get("rows"), list):
        explicit = [r for r in job["rows"] if isinstance(r, str) and r]
        rows.update(explicit)
        if unreadable:
            fold_rows.update(explicit)
    return rows, task, fold_rows, unreadable, errs


def problems(zone_counts=None, *, data=None, st=None, view=None):
    """Every problem with the queue file and its unfinished jobs (format, commands, row overlaps, opt-outs)."""
    wc = load_world_cores() if data is None else data.get("world_cores")
    view = view or task_view()
    snap_rows, st = snapshot(data, st, view)
    done = {jid for jid, rec in st["jobs"].items() if rec.get("status") == "done"}
    jobs = [j for j, _, _ in snap_rows]
    bad, seen = [], set()
    world_cap = ledger.POOLS[WORLD_POOL]
    if wc is None:
        bad.append(f"world_cores: missing (set 1..{world_cap})")
    elif not _is_int(wc) or wc < 1 or wc > world_cap:
        bad.append(f"world_cores: {wc!r} is outside 1..{world_cap} ({WORLD_POOL} pool)")
    for j in jobs:
        jid = j.get("id", "?")
        if jid in seen:
            bad.append(f"{jid}: twice")
        seen.add(jid)
        if "id" not in j:
            bad.append(f"{jid}: no id")
        if not re.fullmatch(r"[a-z0-9-]+", str(jid)):
            bad.append(f"{jid}: an id is lowercase letters, digits and dashes")
    for j in jobs:
        if "hold" in j:
            try:
                hold_reason(j["hold"], view)
            except ValueError as e:
                bad.append(f"{j['id']}: {e}")
        if not isinstance(j.get("after", []), list):
            bad.append(f"{j['id']}: after must be a list of job ids")
            continue
        for a in j.get("after", []):
            if a not in seen and a not in done:
                bad.append(f"{j.get('id', '?')}: after {a}, which is not in the queue")

    by_id = {j["id"]: (j, s) for j, s, _ in snap_rows if "id" in j}
    unfinished = [(j, s) for j, s, _ in snap_rows if "id" in j and s not in FINISHED]

    def after_chain(jid):
        out, stack = set(), list((by_id.get(jid, ({}, ""))[0]).get("after", []))
        while stack:
            cur = stack.pop()
            if cur not in out:
                out.add(cur)
                if cur in by_id:
                    stack.extend(by_id[cur][0].get("after", []))
        return out

    info = {}
    for j, _ in unfinished:
        jid = j["id"]
        for k in ("what", "cmd"):
            if k not in j:
                bad.append(f"{jid}: no {k}")
        if "cores" not in j and not uses_cores(j):
            bad.append(f"{jid}: no cores")
        for k in set(j) - FIELDS:
            bad.append(f"{jid}: unknown field {k}")
        if j.get("kind", "rebuild") not in KINDS:
            bad.append(f"{jid}: kind {j.get('kind')}")
        if j.get("locks", "packs") not in ("packs", "own"):
            bad.append(f"{jid}: locks {j.get('locks')}")
        if not isinstance(j.get("cmd"), list) or not j["cmd"]:
            bad.append(f"{jid}: cmd is a list of arguments")
        else:
            bad.extend(check_command(jid, j["cmd"]))
        if j.get("gives_way", True) is not True:
            bad.append(f"{jid}: gives_way is true or absent")
        if "asked" in j and not her_words(j["asked"]):
            bad.append(f"{jid}: asked is {{\"on\": \"YYYY-MM-DD\", \"words\": \"her words\"}}")
        want, low = job_cores(j, wc)
        if "cores" in j and (not _is_int(j["cores"]) or j["cores"] < 1):
            bad.append(f"{jid}: cores {j['cores']!r}")
        elif _is_int(want) and want > ledger.MACHINE:
            bad.append(f"{jid}: {want} cores")
        if "min" in j and (not _is_int(j["min"]) or j["min"] < 1):
            bad.append(f"{jid}: min {j['min']!r}")
        if _is_int(low) and low > world_cap:
            bad.append(f"{jid}: min {low} is above the {WORLD_POOL} pool's {world_cap} cores (can never start)")
        if "folded_into" in j and not (isinstance(j["folded_into"], str) and j["folded_into"]):
            bad.append(f"{jid}: folded_into must be a job id")
        if "again_after" in j and not (isinstance(j["again_after"], str) and j["again_after"]):
            bad.append(f"{jid}: again_after must be a job id")
        if "folded_into" in j and "again_after" in j:
            bad.append(f"{jid}: cannot set both folded_into and again_after")
        if "rows" in j and not (isinstance(j["rows"], list) and all(isinstance(r, str) and r for r in j["rows"])):
            bad.append(f"{jid}: rows must be a list of row ids")
        rset, task, frows, unreadable, errs = job_rows(j, zone_counts)
        info[jid] = (rset, task, frows)
        bad.extend(errs)
        if unreadable and writes_packs(j) and "rows" not in j:
            bad.append(f"{jid}: unreadable packs writer needs a rows list")
        if not unreadable and "rows" in j:
            bad.append(f"{jid}: rows is only for unreadable commands (rows are read from cmd)")

    for j, _ in unfinished:
        jid = j["id"]
        target = j.get("folded_into")
        if isinstance(target, str) and target:
            if target == jid:
                bad.append(f"{jid}: folded_into itself")
            elif target not in by_id:
                bad.append(f"{jid}: folded_into {target}, which is not in the queue")
            else:
                tj, ts = by_id[target]
                if ts in FINISHED:
                    bad.append(f"{jid}: folded_into {target}, which is {ts} (not unfinished)")
                elif ts == "running":
                    bad.append(f"{jid}: folded_into {target}, which is already running (cannot fold into a started job)")
                if tj.get("folded_into"):
                    bad.append(f"{jid}: folded_into {target}, which is itself folded into {tj['folded_into']}")
                if target in info:
                    t_frows = info[target][2]
                    if not t_frows and info[jid][0]:
                        bad.append(f"{jid}: folded_into {target}, which is not a build, rebuild or kit with declared rows")
                    elif (missing := sorted(info[jid][0] - t_frows)):
                        bad.append(f"{jid}: folded_into {target}, which does not build {', '.join(missing)}")
                t_after = after_chain(target)
                for a in j.get("after", []):
                    if a != target and a not in done and by_id.get(a, (None, None))[1] != "done" and a not in t_after:
                        bad.append(f"{jid}: folded_into {target}, but after {a} is not done or in {target}'s after chain")
        again = j.get("again_after")
        if isinstance(again, str) and again:
            if again == jid:
                bad.append(f"{jid}: again_after itself")
            elif again in done and again not in by_id:
                continue
            elif again not in by_id:
                bad.append(f"{jid}: again_after {again}, which is not in the queue")
            else:
                if again not in after_chain(jid):
                    bad.append(f"{jid}: again_after {again}, which is not in {jid}'s after chain")
                previous_task = info[again][1] if again in info else job_rows(by_id[again][0])[1]
                if not info[jid][1]:
                    bad.append(f"{jid}: again_after {again} needs a task id")
                elif info[jid][1] == previous_task:
                    bad.append(f"{jid}: again_after {again} has the same task id (use a different task id)")

    for i, (ja, sa) in enumerate(unfinished):
        if sa == "running" or ja.get("folded_into"):
            continue
        aid = ja["id"]
        for jb, sb in unfinished[i + 1:]:
            if sb == "running" or jb.get("folded_into"):
                continue
            bid = jb["id"]
            if ja.get("again_after") == bid or jb.get("again_after") == aid:
                continue
            shared = sorted(info[aid][0] & info[bid][0])
            if shared:
                head = ", ".join(shared[:10]) + (f", ... ({len(shared)} total)" if len(shared) > 10 else f" ({len(shared)})")
                bad.append(f"{aid} and {bid} both build {head}; set folded_into on one or again_after with a different task id")
    return bad


def check():
    zone_counts = {}
    bad = problems(zone_counts)
    for jid, count in zone_counts.items():
        print(f"{jid}: {count} zones")
    print("\n".join(bad) or f"{len(load_queue())} jobs, all well formed")
    return 1 if bad else 0


def edit_queue(args, data, st, view):
    jobs = data.setdefault("jobs", [])
    by_id = {j["id"]: j for j in jobs}

    def require_open(job):
        task = job.get("task")
        if not isinstance(task, str) or task not in view["heads"]:
            raise ValueError(f"{job['id']}: expected an open task, got {task!r}")

    if args.cmd == "cores":
        data["world_cores"] = args.n
        return
    if args.cmd == "add":
        new = shared_lock.read_json(Path(args.file))
        batch = new if isinstance(new, list) else [new]
        for j in batch:
            if not isinstance(j, dict) or not isinstance(j.get("id"), str):
                raise ValueError("each job needs a string id")
            jid = j["id"]
            if jid in by_id or jid in st["jobs"]:
                raise ValueError(f"{jid}: id already used")
            require_open(j)
            if "hold" in j:
                hold_reason(j["hold"], view, fresh=True)
        pos = jobs.index(by_id[args.before]) if args.before else len(jobs)
        jobs[pos:pos] = batch
        return
    selected = [by_id[i] for i in args.ids]
    if args.cmd == "drop":
        for jid in args.ids:
            if st["jobs"].get(jid, {}).get("status") == "running":
                raise ValueError(f"{jid} is running")
        data["jobs"] = [j for j in jobs if j["id"] not in args.ids]
        return
    if args.cmd == "set":
        job, = selected
        value = json.loads(args.value)
        if value is None:
            job.pop(args.field, None)
        else:
            job[args.field] = value
        if args.field == "task":
            require_open(job)
        return
    if args.cmd == "hold":
        if args.until is not None:
            if args.on:
                raise ValueError("--on goes with --her")
            hold = dict(until=[i.strip() for i in args.until.split(",")], why=args.why or "")
        else:
            if args.why:
                raise ValueError("--why goes with --until")
            hold = dict(her=dict(on=args.on or now().date().isoformat(), words=args.her))
        hold_reason(hold, view, fresh=True)
        for job in selected:
            job["hold"] = hold
    elif args.cmd == "lift":
        for job in selected:
            job.pop("hold", None)


def edit_parser():
    parser = argparse.ArgumentParser(prog="rebuildq.py")
    sub = parser.add_subparsers(dest="cmd")
    add = sub.add_parser("add")
    add.add_argument("file")
    add.add_argument("--before")
    update = sub.add_parser("set")
    update.add_argument("ids", nargs=1)
    update.add_argument("field", choices=sorted(FIELDS - {"id", "hold"}))
    update.add_argument("value")
    hold = sub.add_parser("hold")
    for p in (hold, sub.add_parser("lift"), sub.add_parser("drop")):
        p.add_argument("ids", nargs="+")
    wait = hold.add_mutually_exclusive_group(required=True)
    wait.add_argument("--until")
    wait.add_argument("--her")
    hold.add_argument("--on")
    hold.add_argument("--why")
    sub.add_parser("cores").add_argument("n", type=int)
    return parser, sub.choices


def main(argv):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    cmd = argv[0] if argv else ""
    if cmd == "add" or (cmd == "status" and "--json" not in argv):
        inbox.refresh()
    parser, edits = edit_parser()
    if cmd in edits:
        args = parser.parse_args(argv)
        try:
            change(lambda *a: edit_queue(args, *a), edit=True)
        except (ValueError, OSError, TypeError, KeyError, AttributeError) as e:
            print(f"{cmd} refused: {e}")
            return 1
        return 0
    if cmd == "status":
        return status("--json" in argv)
    if cmd == "tables":
        for table in run_commit.OUTPUTS:
            print(table)
        return 0
    if cmd == "busy":
        if reason := busy(sys.stdin.read().splitlines()):
            print(reason)
            return 1
        return 0
    if cmd == "tick":
        print(tick())
        return 0
    if cmd == "run":
        return run(retry_why(argv))
    if cmd == "pause" and len(argv) == 1:
        q = paths()
        q.STATE_DIR.mkdir(parents=True, exist_ok=True)
        q.STOP.write_text(stamp(), encoding="utf-8")
        print("the runner starts nothing more; a job running finishes")
        return 0
    if cmd == "again" and (len(argv) == 2 or len(argv) == 4 and argv[2] == "--why"):
        return 0 if retry(retry_why(argv), forget=argv[1]) else 1
    if cmd == "check":
        return check()
    if cmd == "exec" and len(argv) >= 2:
        print(exec_job(argv[1], spawn=flag_value(argv, "--spawn")))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
