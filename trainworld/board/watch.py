"""The orchestrator's side of the board inbox (trainworld/notes/board-inbox.jsonl).

    python trainworld/board/watch.py --session <id> # keeps running; one line per batch that is ready
    python trainworld/board/watch.py pending      # her pending actions, one JSON line each
    python trainworld/board/watch.py idle         # the hourly idle line once, or "busy"
    python trainworld/board/watch.py shared       # the "missing:" lines since the last listing, and a new listing
    python trainworld/board/watch.py handled <id> [<id> ...] --by <orchestrator> [--note "..."]

An action is pending (unhandled) until a "handled" line names it; state() is the one copy of that rule, which
handoff.py status reads too. A batch is ready when something is pending and the watch has just started, or she
pressed Send now after the last batch was reported, or a pad-send (the scratch pad's Send for filing) or orch-reply
(a reply from the Orchestrator Messages feed) is new, or nothing new has come from her for --idle seconds (180), or
an action reported 15 minutes ago is still pending. The watch prints only then, listing every pending id,
for the Monitor tool. The line format and the action types (reorder, area, priority, move-task, answer,
ask-answer, text-ack, add, comment, ...) are in notes/T-3391.md.

It also prints a "disk:" line when free space on the drive falls under 30 GB, again under 10 GB, and once it is
back (checked every 5 minutes; tools/ops/disk.py), chiming for Anita with a Windows notification as it falls.
It also prints a "busy:" line when the core claims stay at 12 or more for over 20 minutes in a row (checked every
minute, at most once an hour; T-4213), so the orchestrator holds back new agents and benchmark runs.
It also prints a "quiet:" line once for each board agent whose tree files and run log have both stayed unchanged
for 45 minutes (tasks.py quiet_minutes, T-4665; checked every 5 minutes), and again only after it was active in between.
Beside it, a "spinning:" line when a board agent's current run has run one agent_cargo.py test filter 3 times in a row
without a pass (its tree's target/agent-cargo-runs.jsonl, tasks.py spinning), and again at the 6th (refused) or for another
filter.
A "clash:" line when two open trees, or a tree and the main tree's uncommitted work, change the same file (checks/overlap.mjs,
T-5761; checked every 5 minutes), once per file and set of owners.
A "land together:" line, once per set, when two or more trees' latest runner runs are done with unread reports (not
"Code written"), each tree holds work a landing takes (not only game json copies), and there is no landing.lock: one agent-tree.mjs finish --and round (land_lines; every 5 minutes and
on an agent's report).
A "missing:" line when a shared place (a folder in data/, notes/, TASKS.md) or entries directly in it totalling SHARED_MIN
vanished or kept under a tenth of their size since the last listing (shared_check, T-5728; every 15 minutes and after each
landing, notes/watch-shared.json), with the size and the biggest entries lost, so a deletion is measured in full at once.
Freezes gone by freeze.py's rotation don't count (rotated_away, T-5778).
The rebuild queue's failures and her stalled queue asks (tools/stalled.py) are world data's, so the watch prints neither.
Once an hour it runs `checks/agent-tree.mjs park` (a tree with no live agent and nothing written in its Rust build
folder for 6 hours loses it) and prints a line only when a tree was parked.
It also prints a line for each unread agent report (tools/reports.py, T-3668) that another session's agent
sent: the current orchestrator's own agents already reach it directly. --session registers this session for
the reports hook (ids already printed are kept per session in notes/watch-told-<session>.json, so the 30-minute
restarts don't reprint them), and the watch stops once notes/handoff.md names another orchestrator.
"""
import argparse
import datetime as dt
import fnmatch
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.path.abspath(__file__)).parents[1]
sys.path.insert(0, str(HOME / "tools"))
sys.path.insert(0, str(HOME / "tools" / "ops"))
sys.path.insert(0, str(HOME / "pipeline"))
import reports  # noqa: E402
import disk  # noqa: E402
import freeze  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402
import twpaths  # noqa: E402


def tw():
    """The trainworld folder the watch reads and writes its told files in: the main tree's, or a test's own."""
    return twpaths.main()

sys.stdout.reconfigure(encoding="utf-8")   # her text has CJK; Windows consoles default to cp1252


def rows(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue                 # a line still being written
                if isinstance(obj, dict):
                    out.append(obj)
    except FileNotFoundError:
        pass
    return out


def when(stamp):
    try:
        return dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def state(path):
    """(pending (unhandled) actions, time of her last line, time of her last Send now)"""
    rs = rows(path)
    handled = {str(r["handled"]) for r in rs if "handled" in r}
    pending, last, sent = [], None, None
    for r in rs:
        if "handled" in r and r.get("by") != "anita":
            continue                         # the orchestrator's marks are not her activity
        t = when(r.get("at"))
        if t:
            last = max(last or t, t)
        if r.get("type") == "send-now":
            sent = t
        elif "id" in r and str(r["id"]) not in handled:
            pending.append(r)
    return pending, last, sent


def told_file(session):
    return tw() / "notes" / f"watch-told-{(session or 'none')[:8]}.json"


def quiet_file(session, kind="quiet"):
    return tw() / "notes" / f"watch-told-{kind}-{(session or 'none')[:8]}.json"


def load_told_file(path):
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def load_told(session):
    return load_told_file(told_file(session))


def agent_reports(box, session, told):
    """Lines for unread agent reports not yet printed; None once another session orchestrates."""
    cur = box.current()
    if session and cur and not (cur.startswith(session) or session.startswith(cur)):
        return None
    out = []
    for r in box.unread():
        if r["id"] in told or (session and str(r.get("session", "")).startswith(session[:8])):
            continue
        told.add(r["id"])
        try:
            told_file(session).write_text(json.dumps(sorted(told)), encoding="utf-8")
        except OSError:
            pass
        out.append(f"agent report {reports.line(r)} (reports.py show {r['id']})")
    return out


HEAD =re.compile(r"^- (T-\d+) \[(P\d)\] (.*)$")
IDLE_EVERY = 3600
REPEAT_AFTER = 900   # a reported action still pending this long is reported again
QUIET_EVERY = 300
DISK_EVERY = 300
PARK_EVERY = 3600   # idle trees lose their Rust build folder, checked this often
BUSY_AT, BUSY_FOR, BUSY_EVERY, BUSY_POLL = 12, 1200, 3600, 60
FLOOR_EVERY = 300   # the idle line is looked at this often as well as hourly and on an agent's report


def idle_line():
    """The idle nudge while fewer than tasks.TARGET_AGENTS board agents run, else None. Reads files only when called."""
    r = tasks.Root(str(tw()))
    agents, upnext, others, _ = tasks.start_candidates(r)
    n = len(agents)
    if n >= tasks.TARGET_AGENTS:
        return None
    cap, free = tasks.free_cores(str(twpaths.maps()))
    head = f"idle: running {n} agents (target {tasks.TARGET_AGENTS})"
    cores = f", {free} of {cap} cores free" if free is not None else ""
    parts = refill_candidates(r, upnext, others)
    picked, launch = next_launch(r, upnext, parts[3], heads=parts[0])
    return f"{head}{cores}; {launch}{refill_line(r, upnext, others, skip={picked} if picked else (), parts=parts)}"


def next_launch(r, upnext, planned=(), heads=None, tries=3):
    """(picked_id_or_None, launch_line) for the top task in Up next + planned (chain_first) whose planned files no other
    owner holds (checks/overlap.mjs)."""
    heads = tasks.open_heads(r) if heads is None else heads
    counts = tasks.waiting_counts(heads)
    pool = tasks.chain_first(list(upnext) + list(planned), heads)
    in_upnext = set(upnext)
    for t in pool[:tries]:
        tree = "t" + t.split("-")[1]
        files = tasks.planned_paths(r, t)
        if not tasks.overlap_refusal(r, tree, files):
            notes = ([f"{counts[t]} wait on it"] if counts.get(t) else []) + (
                [f"not in Up next: tasks.py upnext add {t} first"] if t not in in_upnext else [])
            note = f" ({'; '.join(notes)})" if notes else ""
            return t, (f"start {t}{note}: tasks.py launch {tree} --task {t} --tree {tree}"
                       + (f" --files {','.join(files)}" if files else ""))
    if pool:
        return None, f"no free Up next task in the top {tries}: {', '.join(pool[:tries])} meet running trees' files"
    return None, "Up next is empty"


def refill_candidates(r, upnext, others):
    """(heads, mine, lead, planned) for refill_line and next_launch: ready non-world tasks outside Up next that belong in
    its first UPNEXT_MIN places, and the subset that already have a checked plan."""
    heads = tasks.open_heads(r)
    mine = [t for t in others if not tasks.world_task(heads[t])]
    lead = [t for t in tasks.chain_first(upnext + mine, heads)[:tasks.UPNEXT_MIN] if t not in upnext]
    planned = [t for t in lead if not tasks.plan_problem(r, t)]
    return heads, mine, lead, planned


def refill_line(r, upnext, others, skip=(), parts=None):
    """This orchestrator's ready tasks (no world-data line) that belong in Up next's first UPNEXT_MIN places and are not
    in it, to add when planned, and its top UPNEXT_MIN unplanned ready tasks to plan. A queued task goes ahead on a tie,
    so a full Up next names them only for a longer chain."""
    heads, mine, lead, planned = refill_candidates(r, upnext, others) if parts is None else parts
    if len(upnext) >= tasks.UPNEXT_MIN and not lead:
        return ""
    unplanned = list(itertools.islice((t for t in tasks.chain_first(mine + after_running(heads, upnext + mine), heads)
                                       if tasks.plan_problem(r, t)), tasks.UPNEXT_MIN))
    rest = [t for t in planned if t not in skip]
    if len(upnext) >= tasks.UPNEXT_MIN and not rest and not unplanned:
        return ""
    add = f"; add {', '.join(rest)} (tasks.py upnext add)" if rest else ""
    need = f"; plan needed: {', '.join(unplanned)}" if unplanned else ""
    return f"; Up next has {len(upnext)} startable (keep {tasks.UPNEXT_MIN}){add}{need}"


def after_running(heads, skip):
    """This orchestrator's tasks that wait only on tasks being worked now: the next chain stage, planned while the stage
    before it runs (her 12-08: the plan-needed hint names what blocks the most, T-5675 behind a running T-5674)."""
    taken = {t for t, h in heads.items() if "(taking" in h}
    out = []
    for t, h in heads.items():
        pr, _, tail = h.partition(" ")
        m = tasks.AFTER_TAG.search(tail)
        pending = [x for x in re.findall(r"T-\d+", m.group(1)) if x in heads] if m else []
        if (t not in skip and t not in taken and pr in ("P1", "P2", "P3") and not tasks.world_task(h)
                and "{waits:" not in tail and pending and all(x in taken for x in pending)):
            out.append(t)
    return out


def quiet_lines(told):
    """A "quiet:" line for each board agent that has just gone quiet; told (names already reported, kept on disk
    so a restart doesn't repeat them) is updated, and an agent that is active again or off the board leaves it."""
    r = tasks.Root(str(tw()))
    try:
        board = r.board()
    except (OSError, ValueError):
        return []
    quiet = {}
    for ag in board.get("agents") or []:
        m = tasks.quiet_minutes(r, ag)
        if m is not None and m > tasks.STALE_MIN:
            quiet[ag["name"]] = (ag.get("task"), int(m))
    out = [f"quiet: {n} ({t or 'no task'}) changed no file in its tree and wrote no log for {m} min; "
           f"stuck or finished? (tasks.py release {n} if finished)" for n, (t, m) in quiet.items() if n not in told]
    told.intersection_update(quiet)
    told.update(quiet)
    return out


def spinning_lines(told, root=None):
    """A "spinning:" line when a board agent reruns one agent_cargo.py test filter RERUN_SOFT times without a pass, and
    again when that reaches the RERUN_HARD refusal or another filter spins; told holds "name, filter, level" entries."""
    r = tasks.Root(str(root or tw()))
    try:
        board = r.board()
    except (OSError, ValueError):
        return []
    import agent_cargo
    now, out = set(), []
    for ag in board.get("agents") or []:
        for key, n in tasks.spinning(r, ag).items():
            hard = n >= agent_cargo.RERUN_HARD
            tag = "\t".join((ag["name"], key, "hard" if hard else "soft"))
            now.add(tag)
            if tag not in told:
                out.append(f"spinning: {ag['name']} ({ag.get('task') or 'no task'}) ran `agent_cargo.py test {key}` {n} times "
                           f"in a row without a pass{'; the cap now refuses it' if hard else ''}; diagnose (1-failure rule) "
                           "or stop it")
    told.intersection_update(now)
    told.update(now)
    return out


def overlap(args, root=None):
    """checks/overlap.mjs's JSON answer, or None when it cannot run."""
    maps = Path(root or tw()).parent
    try:
        out = subprocess.run(["node", str(HOME / "checks" / "overlap.mjs"), *args, "--maps", str(maps)], cwd=str(maps),
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return json.loads(out.stdout) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def clash_lines(told, root=None):
    """A "clash:" line for each file two owners changed (two open trees, or a tree and the main tree: checks/overlap.mjs),
    once per file and set of owners; told holds the lines printed, and a clash that is gone leaves it."""
    found = overlap(["--json"], root)
    if found is None:
        return []
    now = {f"clash: {c['file'].removeprefix('trainworld/')} changed by {' and '.join(c['owners'])}" for c in found}
    lines = [l + "; the second to land meets a conflict (a main-tree copy blocks the landing): settle who keeps it"
             for l in sorted(now - told)]
    told.intersection_update(now)
    told.update(now)
    return lines


def with_work(trees):
    """The trees a landing would take something from: one holding only the main tree's game json copies would stop a
    finish --and round with "nothing to land". All of them when the check cannot run, so the line still shows."""
    found = overlap(["work", *trees])
    return set(trees) if found is None else set(found)


def land_lines(told):
    """A "land together:" line for the trees that are finished and unread, sim/-free first as finish --and lands them;
    told holds the line printed. A tree counts only by its latest run, so one resumed or reused is not finished."""
    root = tw()
    if (root / "data" / "work" / "landing.lock").exists():
        return []
    unread = {r["id"]: r for r in reports.Box(str(root)).unread()}
    runs = sorted(run_history.runner_runs(str(root)), key=lambda s: run_history.latest_start(s) or 0)
    sim = {s.get("tree") for s in runs if any(f.startswith("trainworld/sim/") for f in s.get("changed") or [])}
    ready = [(t, s) for t, s in {s.get("tree"): s for s in runs}.items()
             if s.get("status") == "done" and s.get("report") in unread
             and not reports.first_line(unread[s["report"]]).lstrip("#* ").startswith("Code written")
             and (root.parent / ".tw-trees" / t).is_dir()]
    if len(ready) > 1:
        work = with_work([t for t, _ in ready])
        ready = [(t, s) for t, s in ready if t in work]
    parts = [f'{t} "<sentence>" --task {s.get("task") or "<ids>"} --outcome "<outcome>" --change <kind>'
             for t, s in sorted(ready, key=lambda x: (x[0] in sim, x[0]))]
    now = {"land together: node trainworld/checks/agent-tree.mjs finish " + " --and ".join(parts)} if len(parts) > 1 else set()
    new = list(now - told)
    told.clear()
    told.update(now)
    return new


def claims():
    """(claimed, cap) from cores.py list, or None"""
    maps = twpaths.maps()
    try:
        r = subprocess.run([sys.executable, str(maps / "cores.py"), "list"], cwd=str(maps), capture_output=True,
                           text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"claimed (\d+) of cap (\d+)", r.stdout)
    return (int(m.group(1)), int(m.group(2))) if m else None


def busy_line(state, now, read=claims):
    """The busy line once claims have been at BUSY_AT+ for BUSY_FOR s in a row, at most once per BUSY_EVERY. state: a dict kept by the caller."""
    c = read()
    if c is None:
        return None
    if c[0] < BUSY_AT:
        state["since"] = None
        return None
    state.setdefault("since", None)
    if state["since"] is None:
        state["since"] = now
    if now - state["since"] > BUSY_FOR and now - state.get("told", -BUSY_EVERY) >= BUSY_EVERY:
        state["told"] = now
        return f"busy: {c[0]} of {c[1]} cores claimed for {int((now - state['since']) // 60)} min"
    return None


def disk_check(dw):
    """The disk line, if free space crossed a level since the last check; chimes for Anita as it falls."""
    try:
        r = dw.check()
    except OSError:
        return None
    if not r:
        return None
    text, falling, free = r
    if falling:
        disk.notify(free, falling)
    return text


def park_check():
    """The line `agent-tree.mjs park` prints when it parked a tree (idle six hours, no live agent), else None."""
    try:
        out = subprocess.run(["node", str(HOME / "checks" / "agent-tree.mjs"), "park"], cwd=twpaths.maps(), capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=900, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [l for l in out.splitlines() if l.startswith(("parked ", "could not park"))]
    return os.linesep.join(lines) if any(l.startswith("parked ") and not l.startswith("parked 0 ") for l in lines) else None


SHARED_EVERY = 900
SHARED_MIN = 200 * 10**6
# Deleted on purpose: rebuildq's rollback backups in data/work (prune_backup) and place_index's .part and .old folders
SHARED_SKIP = ("pre-*", "*.part", "*.old")


def entries(path):
    try:
        with os.scandir(path) as it:
            return list(it)
    except OSError:
        return []       # gone while listing, or a file


def entry_size(e):
    """[bytes, files] in a scandir entry, links not followed; scandir's cached stats keep data/ (300k files) to seconds."""
    size = files = 0
    stack = [e]
    while stack:
        e = stack.pop()
        try:
            if e.is_dir(follow_symlinks=False):
                stack += entries(e.path)
            else:
                size, files = size + e.stat(follow_symlinks=False).st_size, files + 1
        except OSError:
            pass
    return [size, files]


def shared_listing(root):
    """{place: [bytes, files, {entry directly in it: [bytes, files]}]} for each folder in data/, notes/ and TASKS.md."""
    places = [("data/" + e.name, e) for e in entries(root / "data")] + \
        [(e.name, e) for e in entries(root) if e.name in ("notes", "TASKS.md")]
    out = {}
    for place, e in places:
        if not e.is_dir():
            out[place] = entry_size(e) + [{}]
            continue
        kids = {k.name: entry_size(k) for k in entries(e.path) if not any(fnmatch.fnmatch(k.name, s) for s in SHARED_SKIP)}
        out[place] = [sum(k[0] for k in kids.values()), sum(k[1] for k in kids.values()), kids]
    return out


def size_text(b):
    return f"{b / 1e9:.1f} GB" if b >= 1e8 else f"{b / 1e6:.1f} MB"


def publishable_there(path):
    try:
        return not freeze.publishable_at(path)
    except (OSError, ValueError, KeyError):
        return False        # a damaged freeze is nothing to publish


def rotated_away(root, names):
    """The listed freezes that are gone by freeze.py's rotation. freeze.rotated cannot judge a folder that is gone: with
    KEEP newer ones left it was removable unless it was the kept publishable one, whose loss leaves none publishable."""
    fs, base = freeze.freezes(root), freeze.frozen_dir(root)
    gone = {f"data/frozen/{n}" for n in names
            if not (base / n).exists() and sum(p.name > n for p in fs) >= freeze.KEEP}
    return gone if gone and any(map(publishable_there, fs)) else set()


def shared_lines(old, new, since, on_purpose=()):
    """A "missing:" line for each place in old that vanished, or whose entries that vanished total SHARED_MIN; an entry
    kept under a tenth of its size counts as vanished (a delete that skipped open files). Entries (place/name) in
    on_purpose don't count."""
    def lost(was, now):
        """[bytes, files] was lost, or None when now kept a tenth of it"""
        if now is not None and now[0] * 10 >= was[0]:
            return None
        now = now or [0, 0]
        return [was[0] - now[0], max(was[1] - now[1], 0)]

    out = []
    for place, (b, n, kids) in old.items():
        now = new.get(place)
        gone = {k: l for k, v in kids.items()
                if f"{place}/{k}" not in on_purpose and (l := lost(v, now and now[2].get(k)))}
        whole = lost([b, n], now) if now is None or not kids else None
        size, files = whole or [sum(v[i] for v in gone.values()) for i in (0, 1)]
        if not whole and size < SHARED_MIN:
            continue
        top = sorted(gone.items(), key=lambda kv: -kv[1][0])
        names = ", ".join(f"{k} {size_text(v[0])}" for k, v in top[:5]) + (f" and {len(top) - 5} more" if len(top) > 5 else "")
        out.append(f"missing: {place} lost {size_text(size)} in {files} files since {since}{f' ({names})' if names else ''}; "
                   "find what deleted it before anything writes there")
    return out


def shared_check():
    """The "missing:" lines against the last listing, then a new listing in its place."""
    path = tw() / "notes" / "watch-shared.json"
    try:
        last = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        last = None
    new = shared_listing(tw())
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps({"at": time.strftime("%m-%d %H:%M"), "places": new}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass            # the next check diffs against the older listing
    if not last:
        return []
    listed = last["places"].get("data/frozen", [0, 0, {}])[2]
    return shared_lines(last["places"], new, last["at"], rotated_away(tw(), listed))


def watch(inbox, idle, poll, box=None, session=None, dw=None):
    # Leftovers from before are reported at once: the session they were first reported to may be gone.
    # The orchestrator handling part of a batch is not news.
    reported, seen_sent, starting = {}, None, True   # reported: id -> when last printed
    told, next_reports = load_told(session), 0.0   # kept on disk so a restart doesn't reprint reports
    next_idle, last_idle, next_floor = time.time() + IDLE_EVERY, None, 0.0
    next_disk = next_busy = next_quiet = next_shared = 0.0
    next_park = time.time() + PARK_EVERY
    busy = {}
    agent_checks = [(quiet_lines, quiet_file(session)), (spinning_lines, quiet_file(session, "spinning")),
                    (clash_lines, quiet_file(session, "clash")), (land_lines, quiet_file(session, "land"))]
    agent_told = [load_told_file(f) for _, f in agent_checks]
    while True:
        nudge = False
        if time.time() >= next_busy:
            next_busy = time.time() + BUSY_POLL
            l = busy_line(busy, time.time())
            if l:
                print(l, flush=True)
        if dw is not None and time.time() >= next_disk:
            next_disk = time.time() + DISK_EVERY
            l = disk_check(dw)
            if l:
                print(l, flush=True)
        if time.time() >= next_park:
            next_park = time.time() + PARK_EVERY
            l = park_check()
            if l:
                print(l, flush=True)
        if box is not None and time.time() >= next_quiet:
            next_quiet = time.time() + QUIET_EVERY
            for (lines, told_path), told_set in zip(agent_checks, agent_told):
                before = set(told_set)
                for l in lines(told_set):
                    print(l, flush=True)
                if told_set != before:
                    try:
                        told_path.write_text(json.dumps(sorted(told_set)), encoding="utf-8")
                    except OSError:
                        pass
        if box is not None and time.time() >= next_shared:
            next_shared = time.time() + SHARED_EVERY
            for l in shared_check():
                print(l, flush=True)
        if box is not None and time.time() >= next_reports:
            next_reports = time.time() + 10
            lines = agent_reports(box, session, told)
            if lines is None:
                print(f"session {box.current()[:8]} orchestrates trainworld now; this watch stops", flush=True)
                return
            for l in lines:
                print(l, flush=True)
            nudge = bool(lines)
            if nudge:
                next_quiet = 0.0   # a tree that just finished is offered for landing now, not minutes later
        if box is not None and (nudge or time.time() >= next_idle or time.time() >= next_floor):
            if time.time() >= next_idle:
                last_idle = None
                next_idle = time.time() + IDLE_EVERY
            next_floor = time.time() + FLOOR_EVERY
            l = idle_line()
            if l and l != last_idle:
                print(l, flush=True)
                last_idle = l
        pending, last, sent = state(inbox)
        pushed = sent is not None and sent != seen_sent
        seen_sent = sent
        if pending:
            now = time.time()
            ids = [r["id"] for r in pending]
            new = set(ids) - set(reported)
            kinds = {r.get("type") for r in pending if r["id"] in new}
            quiet = last is not None and now - last >= idle
            why = ("watch start" if starting else
                   "send now" if pushed else
                   "orch reply" if "orch-reply" in kinds else
                   "scratch pad" if "pad-send" in kinds else
                   (f"idle {idle // 60} min" if idle >= 60 else f"idle {idle} s") if new and quiet else
                   f"still unhandled after {REPEAT_AFTER // 60} min" if any(now - reported.get(i, now) >= REPEAT_AFTER for i in ids) else
                   None)
            if why:
                print(f"batch ready ({why}): {len(ids)} pending: {', '.join(ids)}", flush=True)
                reported.update(dict.fromkeys(ids, now))
        starting = False
        time.sleep(poll)


def append(path, obj):
    obj["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="watch", choices=["watch", "pending", "handled", "idle", "shared"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--by", help="who handled them (the orchestrator's name)")
    ap.add_argument("--note", default="", help="what was done, a few words")
    ap.add_argument("--idle", type=int, default=180)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--inbox", default=str(tw() / "notes" / "board-inbox.jsonl"))
    ap.add_argument("--session", help="this orchestrator's session id: registers it for agent reports")
    ap.add_argument("--root", default=str(tw()), help="the trainworld/ whose agent reports to watch (for testing)")
    ap.add_argument("--disk-warn-gb", type=float, default=disk.WARN_GB, help="free space that prints the low line")
    ap.add_argument("--disk-urgent-gb", type=float, default=disk.URGENT_GB, help="free space that prints the urgent line")
    a = ap.parse_args()
    path = Path(a.inbox)
    if a.cmd == "watch":
        box = reports.Box(a.root)
        session = a.session or box.current()     # without --session, whoever orchestrates as it starts
        if a.session:
            box.register(a.session)
        try:
            watch(path, a.idle, a.poll, box, session, disk.Watch(a.disk_warn_gb, a.disk_urgent_gb))
        except KeyboardInterrupt:
            pass
    elif a.cmd == "idle":
        print(idle_line() or "busy")
    elif a.cmd == "shared":
        for l in shared_check():
            print(l)
    elif a.cmd == "pending":
        for r in state(path)[0]:
            print(json.dumps(r, ensure_ascii=False))
    else:
        if not a.ids or not a.by:
            sys.exit("handled needs ids and --by")
        known = {str(r["id"]) for r in state(path)[0]}
        unknown = [i for i in a.ids if i not in known]
        if unknown:
            sys.exit(f"not pending, nothing marked: {', '.join(unknown)}")
        for i in a.ids:
            append(path, {"handled": i, "by": a.by, "note": a.note})
        print(f"marked {len(a.ids)} handled")


if __name__ == "__main__":
    main()
