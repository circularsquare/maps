"""The orchestrator's side of the board inbox (trainworld/notes/board-inbox.jsonl) and the standing timed watch.

    python trainworld/board/watch.py tick         # one timed pass; serve.py runs this every minute
    python trainworld/board/watch.py pending      # her pending actions, one JSON line each
    python trainworld/board/watch.py idle         # the hourly idle line once, or "busy"
    python trainworld/board/watch.py upnext       # the hourly Up next line once, or "ok"
    python trainworld/board/watch.py shared       # the "missing:" lines since the last listing, and a new listing
    python trainworld/board/watch.py handled <id> [<id> ...] --by <orchestrator> [--note "..."]

Her board actions come as [board, automatic] messages from serve.py (board/actions.py); pending and handled here
read and close the same inbox file (action types in notes/T-3391.md).

serve.py runs `watch.py tick` every minute. Each tick reads and atomically writes `notes/watch-state.json` (when each
look is next due, told sets, busy/disk memory, last idle and Up next ids, and when the tick started), runs each due look, and sends
each new line as `[watch, automatic] <line>` through `tools/inbox.py` to its owner:
- task lines (quiet, clash, land together): that task's role first, the other as fallback (`actions.task_roles`), with backlog;
- machine lines (disk, missing, busy): trainworld first, world-data as fallback (disk and missing with backlog; busy without);
- trainworld's own (idle, upnext, park, prune, trees): trainworld only, without backlog.

Looks and cadences:
- disk: free space under 30 GB / 10 GB / back to fine (every 5 minutes; tools/ops/disk.py), chiming for Anita as it falls;
- busy: core claims at 12+ for over 20 minutes (every minute, at most once an hour; T-4213);
- quiet: board agent whose run log stayed unchanged for 45 minutes (every 5 minutes; T-4665);
- clash: two open trees, or a tree and the main tree's uncommitted work, changed the same file (every 5 minutes; T-5761);
- land together: 2+ ready trees and no landing.lock, once per new unread report (every 5 minutes);
- missing: a shared place (data/ folder, notes/, TASKS.md) lost SHARED_MIN or vanished since the last listing (every 15 minutes
  and after each landing, notes/watch-shared.json; T-5728; freeze rotation skipped, T-5778);
- idle: work to start, add or plan below tasks.TARGET_AGENTS (every 5 minutes for changed ids, repeat hourly);
- upnext: work to add or plan below tasks.UPNEXT_MIN at any agent count (every 5 minutes for changed ids, repeat hourly);
- park: `checks/agent-tree.mjs park` hourly, messaging on parking, removal or repeated failure.
- trees: unowned `.tw-trees/` folders untouched over 12 hours (tools/ops/worktrees.py, skipping `Keep trees:` / `Trees kept:` in notes/handoff.md), checked hourly, alerting at most every 12 hours; never removes a tree.
- standing: hourly look for the nightly master checks, which send their own filing summary.
- prune: the daily cleanup (tools/ops/disk.py; what goes: docs/orchestrator/traps.md), messaging only after removals.
"""
import argparse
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
sys.path.insert(0, str(HOME / "board"))
sys.path.insert(0, str(HOME / "tools"))
sys.path.insert(0, str(HOME / "tools" / "ops"))
sys.path.insert(0, str(HOME / "pipeline"))
import actions  # noqa: E402
import disk  # noqa: E402
import freeze  # noqa: E402
import inbox  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import shared_lock  # noqa: E402
import tasks  # noqa: E402
import twpaths  # noqa: E402
import worktrees  # noqa: E402


def tw():
    """The trainworld folder the watch reads and writes its state in: the main tree's, or a test's own."""
    return twpaths.main()

sys.stdout.reconfigure(encoding="utf-8")   # her text has CJK; Windows consoles default to cp1252


def state_path():
    return tw() / "notes" / "watch-state.json"


def _task_ids(raw):
    return [t.strip() for t in str(raw or "").split(",") if t.strip()]


HEAD =re.compile(r"^- (T-\d+) \[(P\d)\] (.*)$")
IDLE_EVERY = 3600
UPNEXT_EVERY = 3600
QUIET_EVERY = 300
DISK_EVERY = 300
PARK_EVERY = 3600   # idle trees lose their Rust build folder, checked this often
TREES_EVERY = 3600
TREES_HOURS = 12
TREES_REPEAT = TREES_HOURS * 3600
STANDING_EVERY = 3600
PRUNE_EVERY = 86400
BUSY_AT, BUSY_FOR, BUSY_EVERY, BUSY_POLL = 12, 1200, 3600, 60
FLOOR_EVERY = 300   # idle and upnext are looked at this often as well as hourly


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
    split = tasks.startable_upnext(r, upnext)
    parts = refill_candidates(r, split[0], upnext, others)
    picked, launch = next_launch(r, upnext, parts[3], heads=parts[0])
    refill = refill_line(r, upnext, others, skip={picked} if picked else (), parts=parts, split=split)
    work = (f"; {launch}" if launch else "") + refill
    return f"{head}{cores}{work}" if work else None


def upnext_line():
    """The Up next nudge while fewer than tasks.UPNEXT_MIN ready tasks are queued, at any agent count, else None."""
    r = tasks.Root(str(tw()))
    _, upnext, others, _ = tasks.start_candidates(r)
    split = tasks.startable_upnext(r, upnext)
    if len(split[0]) >= tasks.UPNEXT_MIN:
        return None
    return refill_line(r, upnext, others, split=split).removeprefix("; ") or None


def next_launch(r, upnext, planned=(), heads=None):
    """First launchable task in chain order, including one that only needs its plan committed."""
    heads = tasks.open_heads(r) if heads is None else heads
    counts = tasks.waiting_counts(heads)
    pool = tasks.chain_first(list(upnext) + list(planned), heads)
    found = tasks.startability(r, pool)
    for t in pool:
        problems, command = found[t]
        hint = ""
        if problems:
            if len(problems) != 1 or problems[0][0] != "commit":
                continue
            # A git status failure also blocks launch, but gives no paths to commit.
            paths = problems[0][1].partition(": commit ")[2].removesuffix(" first")
            if not paths:
                continue
            hint = f"commit {paths}, then: "
        notes = ([f"{counts[t]} wait on it"] if counts.get(t) else []) + (
            [f"not in Up next: tasks.py upnext add {t} first"] if t not in upnext else [])
        detail = f" ({'; '.join(notes)})" if notes else ""
        return t, f"start {t}{detail}: {hint}{command}"
    return None, None


def refill_candidates(r, startable, upnext, others):
    """(heads, mine, lead, planned) for refill_line and next_launch: ready non-world tasks outside Up next that belong in
    its first UPNEXT_MIN places (a queued task that can't start holds none), and the subset that have a checked plan."""
    heads = tasks.open_heads(r)
    mine = [t for t in others if not tasks.world_task(heads[t])]
    lead = [t for t in tasks.chain_first(startable + mine, heads)[:tasks.UPNEXT_MIN] if t not in upnext]
    planned = [t for t in lead if not tasks.plan_problem(r, t)]
    return heads, mine, lead, planned


def refill_line(r, upnext, others, skip=(), parts=None, split=None):
    """This orchestrator's ready tasks (no world-data line) that belong in Up next's first UPNEXT_MIN places and are not
    in it, to add when planned, its top UPNEXT_MIN unplanned ready tasks to plan, and why queued ones can't start. A
    queued task goes ahead on a tie, so a full Up next names them only for a longer chain."""
    startable, waits = tasks.startable_upnext(r, upnext) if split is None else split
    heads, mine, lead, planned = refill_candidates(r, startable, upnext, others) if parts is None else parts
    if len(startable) >= tasks.UPNEXT_MIN and not lead:
        return ""
    unplanned = list(itertools.islice((t for t in tasks.chain_first(mine + after_running(heads, upnext + mine), heads)
                                       if tasks.plan_problem(r, t)), tasks.UPNEXT_MIN))
    rest = [t for t in planned if t not in skip]
    if not rest and not unplanned and not waits:
        return ""
    add = f"; add {', '.join(rest)} (tasks.py upnext add)" if rest else ""
    need = f"; plan needed: {', '.join(unplanned)}" if unplanned else ""
    blocked = "".join(f"; {t} {why}" for t, why in waits.items())
    return f"; Up next has {len(startable)} startable (keep {tasks.UPNEXT_MIN}){add}{need}{blocked}"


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
    """(line, task_ids) for each board agent that has just gone quiet; told (names already reported, kept in
    watch-state.json so ticks don't repeat them) is updated, and an agent that is active again or off the board leaves it."""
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
    out = [(f"quiet: {n} ({t or 'no task'}) wrote nothing to its run log for {m} min; "
            f"stuck or finished? (tasks.py release {n} if finished)", _task_ids(t))
           for n, (t, m) in quiet.items() if n not in told]
    told.intersection_update(quiet)
    told.update(quiet)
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


def tree_tasks(root=None):
    """Map lowercased board tree and agent names to their task ids."""
    by_tree = {}
    try:
        board = tasks.Root(str(root or tw())).board()
    except (OSError, ValueError):
        board = {}
    for ag in (board or {}).get("agents") or []:
        tids = _task_ids(ag.get("task"))
        if not tids:
            continue
        for k in (ag.get("tree"), ag.get("name")):
            if k:
                by_tree.setdefault(k.lower(), []).extend(tids)
    return by_tree


def clash_lines(told, root=None):
    """(line, task_ids) for each file two owners changed (two open trees, or a tree and the main tree: checks/overlap.mjs),
    once per file and set of owners; told holds the keys reported, and a clash that is gone leaves it."""
    found = overlap(["--json"], root)
    if found is None:
        return []
    by_tree = tree_tasks(root)
    now = {}
    for c in found:
        fns = f" ({', '.join(c['fns'])})" if c.get("fns") else ""
        key = f"clash: {c['file'].removeprefix('trainworld/')}{fns} changed by {' and '.join(c['owners'])}"
        now[key] = list(dict.fromkeys(t for o in c["owners"] for t in by_tree.get(o.lower(), ())))
    out = [(k + "; the second to land meets a conflict (a main-tree copy blocks the landing): settle who keeps it", now[k])
           for k in sorted(set(now) - told)]
    told.intersection_update(now)
    told.update(now)
    return out


def with_work(trees):
    """The trees a landing would take something from: one holding only the main tree's game json copies would stop a
    finish --and round with "nothing to land". None when the check cannot run."""
    found = overlap(["work", *trees])
    return None if found is None else set(found)


def land_lines(told):
    """Offer a ready round only for a new tree:report pair. Temporary holds don't retire a report."""
    root = tw()
    if (root / "data" / "work" / "landing.lock").exists():
        return []
    r = tasks.Root(str(root))
    trees = root.parent / ".tw-trees"
    unread = {rec["id"]: rec for rec in reports.Box(r.root).unread()}
    busy = run_history.busy_trees(r.root)
    ends = tasks.ends_of(r, [])
    runs = sorted(run_history.runner_runs(str(root)), key=lambda s: run_history.latest_start(s) or 0)
    sim = {s.get("tree") for s in runs if any(f.startswith("trainworld/sim/") for f in s.get("changed") or [])}
    ready = {}
    for t, s in {s.get("tree"): s for s in runs}.items():
        rec = unread.get(s.get("report"))
        if not t or t.lower() in busy or s.get("status") != "done" or not rec or not (trees / t).is_dir():
            continue
        if tasks.is_code_written(rec):
            continue
        ids = _task_ids(s.get("task"))
        if not ids or any(tid not in ends["heads"] or tasks.blocker(tid, ends["heads"][tid], ends)
                          or tasks.open_work(r, tid, tree=trees / t) for tid in ids):
            continue
        if reports.unfiled_refusal(r.root, [u for u in unread.values() if u is rec or u.get("task") in ids]):
            continue
        ready[t] = s
    if len(ready) < 2:
        return []
    work = with_work(list(ready))
    if work is None:
        return []
    ordered = sorted(((t, s) for t, s in ready.items() if t in work), key=lambda x: (x[0] in sim, x[0]))
    pairs = {f'{t}:{s["report"]}' for t, s in ordered}
    if len(pairs) < 2 or pairs <= told:
        return []
    told.intersection_update({p for p in told if (trees / p.partition(":")[0]).is_dir()})
    told.update(pairs)
    parts = [f'{t} "<sentence>" --task {s["task"]} --outcome "<outcome>" --change <kind>'
             for t, s in ordered]
    tids = list(dict.fromkeys(tid for _, s in ordered for tid in _task_ids(s.get("task"))))
    return [("land together: node trainworld/checks/agent-tree.mjs finish " + " --and ".join(parts), tids)]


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


def prune_check():
    removed, freed, skipped = disk.prune_all()
    if removed or freed:
        return "prune: " + disk.prune_summary(removed, freed, skipped)


def standing_check():
    if shared_lock.app_busy(tw()):
        return
    try:
        subprocess.run(["node", str(tw() / "checks" / "standing.mjs"), "due"], cwd=twpaths.maps(),
                       capture_output=True, check=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"standing: {exc}", file=sys.stderr)


def park_check(state):
    """Report removals and parked targets, or one warning per streak of failed passes."""
    try:
        out = subprocess.run(["node", str(HOME / "checks" / "agent-tree.mjs"), "park"], cwd=twpaths.maps(), capture_output=True,
                             check=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        state["park_failures"] = count = state.get("park_failures", 0) + 1
        if count == 3:
            detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
            reason = ((detail or "").strip() or str(exc)).splitlines()[-1]
            return f"Parking failed {count} times in a row. {reason}"
        return None
    state.pop("park_failures", None)
    lines = [line for line in out.splitlines() if line.startswith(("parked ", "removed ", "could not park", "could not remove"))]
    if any(line.startswith(("parked ", "removed ")) and not line.startswith("parked 0 ") for line in lines):
        return os.linesep.join(lines)


def trees_check(state, now=None):
    """The trees line for unowned .tw-trees folders untouched over TREES_HOURS, at most once per TREES_REPEAT."""
    now = time.time() if now is None else float(now)
    if now - state.get("told", -TREES_REPEAT) < TREES_REPEAT:
        return None
    stale = worktrees.scan(str(tw().parent), now=now, stale_hours=TREES_HOURS)["stale"]
    if not stale:
        return None
    names = [s["name"] for s in stale]
    state["told"] = now
    return (f"trees: {len(names)} old work trees nobody works in: {', '.join(names)}; "
            "start an agent to sweep them (docs/orchestrator/handover.md, Worker trees are cleaned up)")


SHARED_EVERY = 900
SHARED_MIN = 200 * 10**6
# Deleted on purpose: rebuildq's rollback backups in data/work (prune_backup), place_index's .part and .old folders,
# and joint solves' staged working copies in data/built/solve (solve_stage.py)
SHARED_SKIP = ("pre-*", "*.part", "*.old", "data/built/solve")


def _skip_entry(place, name):
    return any(fnmatch.fnmatch(f"{place}/{name}" if "/" in s else name, s) for s in SHARED_SKIP)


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
        kids = {k.name: entry_size(k) for k in entries(e.path) if not _skip_entry(place, k.name)}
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
                if f"{place}/{k}" not in on_purpose and not _skip_entry(place, k) and (l := lost(v, now and now[2].get(k)))}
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


def _load_state(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    shared_lock.write_atomic(path, json.dumps(state, indent=1, ensure_ascii=False) + "\n")


def named(line):
    return sorted(set(re.findall(r"\b(?:T-\d+|[0-9a-f]{7,40})\b", line)))


def tick(now=None):
    """One timed pass: run each due look, message its owner via inbox.send, and atomically save watch-state.json."""
    root = tw()
    path = state_path()
    now = time.time() if now is None else float(now)
    state = _load_state(path)
    state["at"] = now
    due = state.setdefault("due", {})
    told = state.setdefault("told", {})
    busy = state.setdefault("busy", {})
    trees = state.setdefault("trees", {})

    def send(line, roles, backlog=True):
        return inbox.send(f"[watch, automatic] {line}", tw=root, roles=roles, backlog=backlog)

    if now >= due.get("busy", 0.0):
        due["busy"] = now + BUSY_POLL
        prev_told = busy.get("told")
        l = busy_line(busy, now)
        if l and not send(l, ("main", "world"), backlog=False):
            if prev_told is None:
                busy.pop("told", None)
            else:
                busy["told"] = prev_told

    if now >= due.get("disk", 0.0):
        due["disk"] = now + DISK_EVERY
        dw = disk.Watch()
        dw.last = int(state.get("disk_last", 0))
        l = disk_check(dw)
        state["disk_last"] = dw.last
        if l:
            send(l, ("main", "world"))

    if now >= due.setdefault("park", now + PARK_EVERY):
        due["park"] = now + PARK_EVERY
        l = park_check(state)
        if l and not send(l, ("main",), backlog=False) and state.get("park_failures"):
            state["park_failures"] -= 1

    for key, every, check in (("prune", PRUNE_EVERY, prune_check), ("standing", STANDING_EVERY, standing_check)):
        if now >= due.setdefault(key, now + every):
            due[key] = now + every
            l = check()
            if l:
                send(l, ("main",), backlog=False)

    if now >= due.setdefault("trees", now + TREES_EVERY):
        due["trees"] = now + TREES_EVERY
        prev = dict(trees)
        l = trees_check(trees, now)
        if l and not send(l, ("main",), backlog=False):
            trees.clear()
            trees.update(prev)

    if now >= due.get("quiet", 0.0):
        due["quiet"] = now + QUIET_EVERY
        for key, fn in (("quiet", quiet_lines), ("clash", clash_lines), ("land", land_lines)):
            seen = set(told.get(key) or ())
            for l, tids in fn(seen):
                send(l, actions.task_roles(root, ",".join(tids)))
            told[key] = sorted(seen)

    if now >= due.get("shared", 0.0):
        due["shared"] = now + SHARED_EVERY
        for l in shared_check():
            send(l, ("main", "world"))

    for key, poll_key, last_key, every, fn in (
        ("idle", "floor", "last_idle", IDLE_EVERY, idle_line),
        ("upnext", "upnext_poll", "last_upnext", UPNEXT_EVERY, upnext_line),
    ):
        if now >= due.setdefault(key, now + every) or now >= due.get(poll_key, 0.0):
            if now >= due[key]:
                state[last_key] = None
                due[key] = now + every
            l = fn()
            names = named(l) if l else None
            # Only store last_* and advance the poll when delivered (or nothing to say), so a new session gets it on its first tick.
            if not l or names == state.get(last_key) or send(l, ("main",), backlog=False):
                due[poll_key] = now + FLOOR_EVERY
                state[last_key] = names

    _save_state(path, state)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="tick", choices=["tick", "pending", "handled", "idle", "upnext", "shared"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--by", help="who handled them (the orchestrator's name)")
    ap.add_argument("--note", default="", help="what was done, a few words")
    ap.add_argument("--inbox", default=str(tw() / "notes" / "board-inbox.jsonl"))
    ap.add_argument("--root", default=str(tw()), help="the trainworld/ to read (for testing)")
    a = ap.parse_args()
    path = Path(a.inbox)
    if a.cmd == "tick":
        tick()
    elif a.cmd == "idle":
        print(idle_line() or "busy")
    elif a.cmd == "upnext":
        print(upnext_line() or "ok")
    elif a.cmd == "shared":
        for l in shared_check():
            print(l)
    elif a.cmd == "pending":
        ctx = actions.owner_context(a.root)
        for r in actions.state(path)[0]:
            print(json.dumps({**r, "owner": actions.owner(r, *ctx)}, ensure_ascii=False))
    else:
        if not a.ids or not a.by:
            sys.exit("handled needs ids and --by")
        known = {str(r["id"]) for r in actions.state(path)[0]}
        unknown = [i for i in a.ids if i not in known]
        if unknown:
            sys.exit(f"not pending, nothing marked: {', '.join(unknown)}")
        for i in a.ids:
            actions.append(path, {"handled": i, "by": a.by, "note": a.note})
        print(f"marked {len(a.ids)} handled")


if __name__ == "__main__":
    main()
