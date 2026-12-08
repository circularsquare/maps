"""The orchestrator's side of the board inbox (trainworld/notes/board-inbox.jsonl).

    python trainworld/board/watch.py --session <id> # keeps running; one line per batch that is ready
    python trainworld/board/watch.py pending      # her pending actions, one JSON line each
    python trainworld/board/watch.py idle         # the hourly idle line once, or "busy"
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
It also prints a "quiet:" line once for each board agent whose tree files and transcript have both stayed unchanged
for 45 minutes (tasks.py quiet_minutes, T-4665; checked every 5 minutes), and again only after it was active in between.
Beside it, a "spinning:" line when a board agent's current run has run one agent_cargo.py test filter 3 times in a row
without a pass (its tree's target/agent-cargo-runs.jsonl, tasks.py spinning), and again at the 6th (refused) or for another
filter.
A "stalled:" line when something Anita asked for (a rebuild-queue job linked to her words) first fails or waits over a
day (tools/stalled.py, T-5709; checked every 5 minutes), so the orchestrator puts it to her in her words.
A "clash:" line when two open trees, or a tree and the main tree's uncommitted work, change the same file (checks/overlap.mjs,
T-5761; checked every 5 minutes), once per file and set of owners.
A "queue:" line, once each, when a queue job ends failed or faulted (its description and the log's reason), when the
last 3 jobs failed alike, when jobs are ready with no runner, and when a STOP file is over 2 hours old (stalled.py
queue_lines, T-5708); the orchestrator tells her.
Once an hour it runs `checks/agent-tree.mjs park` (a tree with no live agent and nothing written in its Rust build
folder for 6 hours loses it) and prints a line only when a tree was parked.
It also prints a line for each unread agent report (tools/reports.py, T-3668) that another session's agent
sent: the current orchestrator's own agents already reach it directly. --session registers this session for
the reports hook (ids already printed are kept per session in notes/watch-told-<session>.json, so the 30-minute
restarts don't reprint them), and the watch stops once notes/handoff.md names another orchestrator.
"""
import argparse
import datetime as dt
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
import reports  # noqa: E402
import disk  # noqa: E402
import stalled  # noqa: E402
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
    """The idle nudge, or None when tasks.wants_start says no (it honours a standing allow-fewer reason).
    Reads files only when called."""
    r = tasks.Root(str(tw()))
    agents, upnext, others, _ = tasks.start_candidates(r)
    n = len(agents)
    cap, free = (None, None) if n < tasks.MIN_AGENTS else tasks.free_cores(str(twpaths.maps()))
    if not tasks.wants_start(n, free, bool(tasks.active_allow_fewer(r=r))):
        return None
    start = (upnext + others)[:5]
    head = f"idle: only {n} agents run (minimum {tasks.MIN_AGENTS}, aim 3-10 by cores)" if n < tasks.MIN_AGENTS else f"idle: running {n} agents"
    cores = f", {free} of {cap} cores free" if free is not None else ""
    refill = f"; Up next has {len(upnext)} startable (keep {tasks.UPNEXT_MIN}): unblock or refill it (tasks.py upnext add <ids>)" \
        if len(upnext) < tasks.UPNEXT_MIN else ""
    return f"{head}{cores}, startable: {', '.join(start) or 'none found'}{refill}"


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
        m = tasks.quiet_minutes(r, ag, board)
        if m is not None and m > tasks.STALE_MIN:
            quiet[ag["name"]] = (ag.get("task"), int(m))
    out = [f"quiet: {n} ({t or 'no task'}) changed no file in its tree and wrote no transcript for {m} min; "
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


def clash_lines(told, root=None):
    """A "clash:" line for each file two owners changed (two open trees, or a tree and the main tree: checks/overlap.mjs),
    once per file and set of owners; told holds the lines printed, and a clash that is gone leaves it."""
    maps = Path(root or tw()).parent
    try:
        out = subprocess.run(["node", str(HOME / "checks" / "overlap.mjs"), "--json", "--maps", str(maps)], cwd=str(maps),
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        found = json.loads(out.stdout) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        found = None
    if found is None:
        return []
    now = {f"clash: {c['file'].removeprefix('trainworld/')} changed by {' and '.join(c['owners'])}" for c in found}
    lines = [l + "; the second to land meets a conflict (a main-tree copy blocks the landing): settle who keeps it"
             for l in sorted(now - told)]
    told.intersection_update(now)
    told.update(now)
    return lines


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


def watch(inbox, idle, poll, box=None, session=None, dw=None):
    # Leftovers from before are reported at once: the session they were first reported to may be gone.
    # The orchestrator handling part of a batch is not news.
    reported, seen_sent, starting = {}, None, True   # reported: id -> when last printed
    told, next_reports = load_told(session), 0.0   # kept on disk so a restart doesn't reprint reports
    next_idle, last_idle, next_floor = time.time() + IDLE_EVERY, None, 0.0
    next_disk = next_busy = next_quiet = 0.0
    next_park = time.time() + PARK_EVERY
    busy = {}
    agent_checks = [(quiet_lines, quiet_file(session)), (spinning_lines, quiet_file(session, "spinning")),
                    (stalled.watch_lines, quiet_file(session, "stalled")), (stalled.queue_lines, quiet_file(session, "queue")),
                    (clash_lines, quiet_file(session, "clash"))]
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
        if box is not None and time.time() >= next_reports:
            next_reports = time.time() + 10
            lines = agent_reports(box, session, told)
            if lines is None:
                print(f"session {box.current()[:8]} orchestrates trainworld now; this watch stops", flush=True)
                return
            for l in lines:
                print(l, flush=True)
            nudge = bool(lines)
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
    ap.add_argument("cmd", nargs="?", default="watch", choices=["watch", "pending", "handled", "idle"])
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
