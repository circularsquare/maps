"""The orchestrator's live state, read from where it already lives (T-3667). Run from the maps root:
  venv\Scripts\python.exe trainworld/tools/handoff.py status [--wake | --world]
Prints: master and origin, 8800's build and whether it answers HTTP, worktrees under .tw-trees (branch, commits ahead,
dirty files, last change, a process holding it), agents on the board with start times, agent runs (gemini_agent.py and
claude_agent.py runners with their pids, audits from the process list), her unhandled board actions with their age
(both modes; board/watch.py's rule), landing.lock and owed WASM rebuilds,
uncommitted trainworld paths in the main tree, open asks, unread agent reports (tools/reports.py), core claims, a running
world run, the unpublished changelog count. notes/handoff.md keeps only the plan, her words and judgement; this prints
the rest. Both modes print each tree's health (T-5502): runs and agent hours on it (tools/run_history.py), trainworld files
changed, commits behind master, and a RETRY LIMIT mark once tasks.py launch would need --diagnosis for it. How long Rust
test builds took and waited for cores (T-8079) is one line, in --wake only when they are slow (SLOW BUILDS). Her stalled
rebuild-queue asks are world data's (tools/stalled.py), shown in --world.
--wake prints about 10 lines plus one per tree for a routine wakeup (T-5500): what changed since the last status, the board
count, agent runs, landing, tree health, unread reports and asks. Both modes write only that snapshot (artifacts/trainworld/orchestrator/).
--world prints at most about 25 lines of live world state for the world-data orchestrator (T-6435): queue, STOP files,
live run locks, last world run, stalled asks, fit board holds, newest freeze and nightly backup; calls inbox.record() as
plain status does, writes no snapshot or state.
A check that can't tell says unknown, never none or down: a sandboxed shell can't list processes or reach localhost.
--root <dir> reads another copy of trainworld/ (for testing)."""
import argparse
import collections
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
RELEASE_DIR = os.path.join(HERE, "release")
if RELEASE_DIR not in sys.path:
    sys.path.insert(0, RELEASE_DIR)
import builds as builds_table  # noqa: E402
import inbox  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402
import twpaths  # noqa: E402


def run(cmd, cwd=None, timeout=8):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return p.stdout.rstrip() if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git(cwd, *args):
    return run(["git", "-C", cwd, *args])


def jload(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def parse_t(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def ago(secs):
    secs = int(secs)
    if secs < 90:
        return f"{secs}s"
    if secs < 5400:
        return f"{secs // 60} min"
    if secs < 172800:
        return f"{secs / 3600:.1f} h"
    return f"{secs // 86400} d"


def since(ts):
    d = ts if isinstance(ts, datetime) else parse_t(ts)
    if d is None:
        return "?"
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return ago((datetime.now(timezone.utc) - d).total_seconds())


def process_lines():
    """Lower-cased "<pid> <command line>" of every process, one PowerShell call; None when it is slow or fails, so a
    caller says unknown rather than none."""
    out = run(["powershell", "-NoProfile", "-Command",
               "Get-CimInstance Win32_Process | ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.CommandLine }"], timeout=6)
    if not out:
        return None
    return [l.lower().replace("\\", "/") for l in out.split("\n") if l.strip()]


def _gemini_agent():
    import gemini_agent
    return gemini_agent


def pids_running(procs, needle):
    """Pids whose command line holds needle (lower case). The venv's python.exe is a redirector, so one script shows as
    two processes, the launcher and the interpreter, with the same command line."""
    out = []
    for p in procs or []:
        pid, _, cmd = p.partition(" ")
        if needle in cmd and "handoff.py" not in cmd and pid.isdigit():
            out.append(int(pid))
    return out


def agent_runs(now_t):
    """(kind, row) for each runner run whose state.json says running, oldest first; a row whose
    runner died has state "dead?" (gemini_agent.run_rows)."""
    ga = _gemini_agent()
    art = twpaths.maps() / "artifacts" / "trainworld"
    rows = []
    for kind, sub in run_history.RUNNER_DIRS:
        rows += [(kind, r) for r in ga.run_rows(art / kind / sub, now_t=now_t)[0] if r.get("status") == "running"]
    return sorted(rows, key=lambda kr: kr[1]["t"])


AUDITS = (
    ("claude_audit.py", "Claude review"),
    ("gemini_audit.py", "Gemini review"),
    ("codex_audit.py", "Astra review"),
)


def worker_lines(rows, procs, now_t, cap=8):
    """One line per agent run with its runner pid and launcher twin, then audit scripts (AUDITS), which keep no
    state file, from the process list."""
    out = []
    for kind, r in rows[:cap]:
        name = r.get("name") or "?"
        twins = [p for p in pids_running(procs, f"{kind}_agent.py run {name.lower()} ") if p != r.get("pid")]
        pid = f"pid {r.get('pid')}" + "".join(f"/{p}" for p in twins)
        state = pid if r["state"] == "running" else f"{pid} gone, state.json still says running"
        age = ago(now_t - r["t"]) if r["t"] else "?"
        out.append(f"  {kind} {name} {r.get('task') or 'no task'} (tree {r.get('tree')}) {age}, {state}")
    if len(rows) > cap:
        lists = ", ".join(f"{k}_agent.py list" for k, _ in run_history.RUNNER_DIRS)
        out.append(f"  {len(rows) - cap} more: {lists}")
    if procs is None:
        out.append("  audits: unknown (no process list; a sandboxed shell can't read it)")
    else:
        for script, _ in AUDITS:
            groups = {}
            for p in procs:
                pid, _, cmd = p.partition(" ")
                if script in cmd and pid.isdigit():   # launcher and interpreter differ only before the script
                    groups.setdefault(cmd[cmd.index(script):], []).append(pid)
            if groups:
                out.append(f"  {script}: {len(groups)} running (pids {', '.join('/'.join(g) for g in groups.values())})")
    return out or ["  none running"]


def landing_line(work):
    """landing.lock's holder and the owed WASM rebuild markers (data/work/wasm-rebuild/<pid>.json), with whether each owner
    lives. The lock's full rules (45-minute staleness, waits) stay in checks/agent-tree.mjs; this only names who holds."""
    alive = run_history.lock_owner_alive
    path = os.path.join(work, "landing.lock")
    if not os.path.exists(path):
        lock = "landing.lock free"
    else:
        j = jload(path)
        if not isinstance(j, dict):
            lock = "landing.lock being written or unreadable"
        elif j.get("until"):
            lock = f"merge window for {j.get('tree')} until {str(j['until'])[11:16]} UTC ({j.get('why', '')})"
        elif alive(path, j.get("pid")):
            lock = f"landing.lock held by pid {j['pid']} since {j.get('since', '?')}"
        else:
            lock = (f"landing.lock left by pid {j.get('pid')} (gone) since {j.get('since', '?')}: "
                    "agent-tree.mjs release clears it")
    owed = []
    for p in sorted(glob.glob(os.path.join(work, "wasm-rebuild", "*.json"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.isdigit():
            owed.append(f"pid {stem}" + ("" if alive(p, stem) else " (gone)"))
    return f"landing: {lock}; " + (f"WASM rebuild owed by {', '.join(owed)}" if owed else "no WASM rebuild owed")


URL_8800 = "http://127.0.0.1:8800/"


def http_8800(url=URL_8800, timeout=5.0):
    """'up', 'down' or 'unknown': only a refused connection is down. Antigravity's sandbox blocks localhost, and that
    must not read as down, or an orchestrator repairs a healthy server. Windows retries a refused localhost connect for
    about 2 s before saying so, hence the timeout."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return f"up (HTTP {r.status})"
    except urllib.error.HTTPError as e:
        return f"up (HTTP {e.code})"
    except urllib.error.URLError as e:
        why = e.reason
    except OSError as e:
        why = e
    if isinstance(why, ConnectionRefusedError):
        return "down (connection refused)"
    return f"unknown ({type(why).__name__}: {str(why)[:60]}; a sandboxed shell can't reach localhost)"


def section_git(main, out):
    head = git(main, "rev-parse", "--short", "HEAD")
    branch = git(main, "rev-parse", "--abbrev-ref", "HEAD")
    ahead = git(main, "rev-list", "--count", "origin/master..master")
    behind = git(main, "rev-list", "--count", "master..origin/master")
    note = ""
    if ahead is not None:
        note = "pushed" if ahead == "0" and behind == "0" else f"{ahead} ahead of origin, {behind} behind (as of the last fetch)"
    out.append(f"master {head} ({branch}); {note or 'origin unknown'}")
    return head


def section_builds(board, head, out, live_ver=None):
    b = (board or {}).get("builds") or {}
    live = b.get("8800")
    if not live:
        out.append(f"8800: no build recorded on the board{f'; live {live_ver}' if live_ver else ''}")
        return
    n = git(os.path.dirname(HERE), "rev-list", "--count", f"{live}..master") if live != head else "0"
    state = "= master" if live == head else (f"{n} commits behind master" if n not in (None, "") else "not an ancestor of master?")
    live_note = f", live {live_ver}" if live_ver else ""
    out.append(f"8800 = {live} ({state}); board says master {b.get('master')}{live_note}")


def _worktrees_mod():
    ops_dir = os.path.join(HERE, "ops")
    if ops_dir not in sys.path:
        sys.path.insert(0, ops_dir)
    import worktrees
    return worktrees


def tree_paths(main):
    return [t["worktree"] for t in _worktrees_mod().parse_porcelain(git(main, "worktree", "list", "--porcelain") or "")
            if "prunable" not in t and "/.tw-trees/" in t["worktree"].replace("\\", "/")]


def master_counts(path):
    """Commits unique to the worker and to master, from the same pair of tips."""
    counts = (git(path, "rev-list", "--count", "--left-right", "HEAD...master") or "").split()
    if len(counts) != 2 or not all(n.isdecimal() for n in counts):
        return "?", "?"
    return int(counts[0]), int(counts[1])


def tree_health(root, path, board, now=None, src=None):
    """T-5502: one tree's cumulative cost, so a task on its third pass shows: runs and agent hours on the tree or its board
    tasks (run_history), trainworld files changed against master, commits behind master."""
    name = os.path.basename(path.rstrip("/\\"))
    ids = [t.strip() for a in (board or {}).get("agents") or [] if (a.get("tree") or a.get("name") or "").lower() == name.lower()
           for t in (a.get("task") or "").split(",") if t.strip()]
    h = run_history.history(root, ids, name, now=now, src=src)
    base = git(path, "merge-base", "master", "HEAD")
    files = set((git(path, "diff", "--name-only", base, "--", "trainworld") or "").split("\n")) if base else set()
    files |= set((git(path, "ls-files", "--others", "--exclude-standard", "--", "trainworld") or "").split("\n"))
    files.discard("")
    _, behind = master_counts(path)
    loud = " [RETRY LIMIT: launch needs --diagnosis]" if h["runs"] >= tasks.RETRY_RUNS else ""
    return f"{name}: runs {h['runs']}, {h['hours']:.1f} h, {len(files) if base else '?'} files changed, {behind} behind{loud}"


def section_health(root, main, board, out, now=None):
    paths = tree_paths(main)
    src = run_history.sources(root) if paths else None
    out += [f"  {tree_health(root, p, board, now, src)}" for p in paths] or ["  no trees"]


BUILDS_HOURS = 6
BUILT_S = 5              # a test run compiling for less built nothing
SLOW_LATER_S = 4 * 60    # later builds with a median over this, from at least SLOW_LATER_N, are flagged
SLOW_LATER_N = 5


def builds_line(logs, now):
    """(line, slow): the median times of the test builds in `logs` (agent_cargo.py's run logs, one a tree) that ended in
    the BUILDS_HOURS before `now`. A build is its tree's first, one after a rebase (`base` moved since the build before
    it), or a later one, which it also counts as when either of the two has no `base`."""
    kinds, waits, blind = {"first": [], "after a rebase": [], "later": []}, [], 0
    for log in logs:
        before = None
        for run in log:
            t, took, wait = (run.get(k) for k in ("t", "compile_s", "wait_s"))
            if not isinstance(t, (int, float)) or not isinstance(took, (int, float)) or took < BUILT_S:
                continue
            prev, before = before, run
            if t < now - BUILDS_HOURS * 3600:
                continue
            known = prev is None or (prev.get("base") and run.get("base"))
            blind += not known
            kinds["first" if prev is None else "after a rebase" if known and prev["base"] != run["base"] else "later"].append(took)
            if isinstance(wait, (int, float)):
                waits.append(wait)
    minutes = lambda secs: f"{statistics.median(secs) / 60:.1f} min"
    head, later = f"builds, last {BUILDS_HOURS} hours: ", kinds["later"]
    if not any(kinds.values()):
        return head + "none", False
    slow = len(later) >= SLOW_LATER_N and statistics.median(later) > SLOW_LATER_S
    return (("SLOW BUILDS: " if slow else "") + head + ", ".join(f"{k} {minutes(v)} ({len(v)})" for k, v in kinds.items() if v)
            + (f"; wait for cores {minutes(waits)}" if waits else "") + (f" ({blind} without a base)" if blind else "")), slow


def section_build_times(main, out, now, slow_only=False):
    import agent_cargo
    line, slow = builds_line([agent_cargo.read_runs(agent_cargo.runs_log(os.path.join(p, "trainworld", "sim")))
                              for p in (main, *tree_paths(main))], now)
    if slow or not slow_only:
        out.append(line)


def section_trees(main, board, out, procs, *, now=None):
    wt = _worktrees_mod()
    entries = wt.parse_porcelain(git(main, "worktree", "list", "--porcelain") or "")
    report = wt.scan(main, board=board, now=now, worktree_entries=entries)
    trees = [t for t in entries if "prunable" not in t and "/.tw-trees/" in t["worktree"].replace("\\", "/")]
    unreg_stale = [s for s in report["stale"] if not s["registered"]]
    prunable = report["prunable"]
    if not trees and not unreg_stale and not prunable:
        out.append("no worktrees under .tw-trees")
        return
    agents_by_tree = wt.board_agents_by_tree(board)
    stale_by_name = {s["name"].lower(): s for s in report["stale"]}
    now_t = time.time() if now is None else now
    for t in trees:
        path = t["worktree"]
        name = os.path.basename(path.rstrip("/\\"))
        branch = t.get("branch", "(detached)").replace("refs/heads/", "")
        ahead, behind = master_counts(path)
        dirty = (git(path, "status", "--porcelain", "-uno") or "").split("\n")
        dirty = [d for d in dirty if d.strip()]
        newest = float(git(path, "log", "-1", "--format=%ct") or 0)
        for d in dirty:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(path, d[3:].split(" -> ")[-1].strip('"'))))
            except OSError:
                pass
        stale_info = stale_by_name.get(name.lower())
        if stale_info and stale_info["last_touched"] > newest:
            newest = stale_info["last_touched"]
        key = path.replace("\\", "/").lower()
        n = len(pids_running(procs, key))
        held = ", processes unknown" if procs is None else (f", {n} process(es)" if n else "")
        who = ",".join(agents_by_tree.get(name.lower(), [])) or "no agent on the board"
        tag = " [STALE]" if stale_info else ""
        out.append(f"  {name} [{branch}] +{ahead}/-{behind} vs master, {len(dirty)} dirty, changed {ago(now_t - newest) if newest else '?'} ago"
                   f"{held}; {who}{tag}")
    for s in unreg_stale:
        out.append(f"  {s['name']} (not a git worktree), changed {ago(s['age_s'])} ago; no agent on the board [STALE]")
    if prunable:
        names = ", ".join(p["name"] for p in prunable)
        out.append(f"  STALE prunable ghost git worktree entries ({len(prunable)}): {names} (`git worktree prune`)")


def section_agents(board, out):
    ags = (board or {}).get("agents") or []
    if not ags:
        out.append("  none")
    for a in ags:
        label = a.get("task") or a.get("no_task") or "no task"
        out.append(f"  {a['name']} ({a.get('model', '?')}) {label}; started {since(a.get('started'))} ago")
    runs = (board or {}).get("runs") or []
    if runs:
        out.append(f"  runs on the board: {json.dumps(runs, ensure_ascii=False)[:200]}")
    q = (board or {}).get("upnext") or []
    if q:
        out.append("  up next: " + ", ".join(q))


def section_uncommitted(main, out):
    st = git(main, "status", "--porcelain", "--", "trainworld", "serve.py") or ""
    groups = {}
    for l in st.split("\n"):
        if not l.strip():
            continue
        code, p = l[:2].strip() or "M", l[3:].strip('"')
        parts = p.split("/")
        if parts[0] == "trainworld" and len(parts) > 2:
            g = "/".join(parts[:2]) + ("/" if len(parts) > 2 else "")
        else:
            g = p
        groups.setdefault(g, []).append(code)
    if not groups:
        out.append("  clean")
        return
    items = []
    for g, codes in sorted(groups.items()):
        n = len(codes)
        items.append(g if n == 1 else f"{g} x{n}")
        if codes.count("??") == n and n == 1:
            items[-1] += " (new)"
    line = "  "
    for it in items:
        if len(line) + len(it) > 110:
            out.append(line.rstrip(", "))
            line = "  "
        line += it + ", "
    out.append(line.rstrip(", "))


def section_asks(root, out):
    asks = jload(os.path.join(root, "notes", "asks.json"))
    if not asks:
        out.append("  none")
        return
    for a in asks:
        try:
            age = f"{(date.today() - date.fromisoformat(a.get('since', ''))).days}d"
        except ValueError:
            age = "?"
        out.append(f"  {a.get('id')} ({age}, {a.get('by', '')}) {a.get('title') or a.get('text', '')[:70]}")


def section_actions(root, out):
    board_dir = os.path.join(os.path.dirname(HERE), "board")
    if board_dir not in sys.path:
        sys.path.insert(0, board_dir)
    import actions
    pending = actions.state(os.path.join(root, "notes", "board-inbox.jsonl"))[0]
    if not pending:
        out.append("unhandled board actions: none")
        return
    ctx = actions.owner_context(root)
    out.append(f"unhandled board actions ({len(pending)}; `watch.py pending`, then `watch.py handled <ids> --by <you>`):")
    for r in pending:
        what = " ".join(f"{r.get('ask', '')} {r.get('text', '')}".split())[:70]
        tag = " (world data)" if actions.owner(r, *ctx) == "world" else ""
        out.append(f"  {r['id']} {r.get('type', '?')}{tag}, {since(r.get('at'))} old" + (f": {what}" if what else ""))


def section_reports(root, out):
    sys.path.insert(0, HERE)
    import reports
    box = reports.Box(root)
    cur = box.current()
    rs = box.unread()
    theirs = [r for r in rs if not (cur and str(r.get("session", "")).startswith(cur[:8]))]
    for r in theirs:
        out.append("  " + reports.line(r, 116))
    mine = len(rs) - len(theirs)
    if mine:
        out.append(f"  {mine} more from the current orchestrator's own agents (`reports.py list`)")
    if not rs:
        out.append("  none")
    elif theirs:
        out.append("  `reports.py show <id>` to read; `reports.py read <id> --by <you>` once acted on")


def section_cores(main, out):
    r = run([sys.executable, os.path.join(main, "cores.py"), "list"], cwd=main)
    lines = [l for l in (r or "cores.py list failed").split("\n") if l.strip()]
    for l in lines:
        out.append("  " + l)


def section_world_run(main, out):
    wr = os.path.join(main, "trainworld", "pipeline", "world_run.py")
    # status prints a line per shipped row; a failing exit is fine, we read what came
    try:
        p = subprocess.run([sys.executable, "-I", wr, "status"], cwd=main, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=10)
        text = p.stdout or ""
    except (OSError, subprocess.SubprocessError):
        text = ""
    keep = []
    for l in text.split("\n"):
        if l.startswith(("STOP file", "{", "lock ")) or "claimed by run" in l:
            keep.append(l)
    if not keep:
        out.append("  world_run status gave nothing")
        return
    stop = keep[0]
    locks = [l for l in keep if l.startswith(("lock ", "  ")) and ("claimed by" in l or l.startswith("lock "))]
    counts = next((l for l in keep if l.startswith("{")), "")
    out.append(f"  rows {counts}; " + ("STOP file present" if "(present" in stop else "no STOP file"))
    if locks:
        for l in locks[:6]:
            out.append("  " + l.strip())
    else:
        out.append("  no run holds a lock or claims a row")


def section_changelog(root, out):
    d = jload(os.path.join(root, "changelog", "next.json")) or {}
    items = d.get("items") or []
    hidden = sum(1 for i in items if i.get("hidden"))
    out.append(f"  {len(items) - hidden} unpublished items ({hidden} hidden); `changelog.py list` shows them")


def board_line(board, target=None, waiting=0):
    ags = (board or {}).get("agents") or []
    q = (board or {}).get("upnext") or []
    t = tasks.TARGET_AGENTS if target is None else target
    why = f", {waiting} wait to land" if waiting > tasks.BACKLOG_AT else ""
    return (f"board: {len(ags)} agents (target {t}{why})"
            + (f"; up next {', '.join(q[:4])}" + (f" +{len(q) - 4}" if len(q) > 4 else "") if q else "; up next empty"))


def snapshot_path(main_tree):
    return os.path.join(main_tree, "artifacts", "trainworld", "orchestrator", "handoff-wake.json")


def changes_line(prev, cur):
    """What moved between the last status's snapshot and this one: master, agent runs ended or begun, new unread
    reports, the landing line."""
    if not prev:
        return "changes: no earlier status to compare with"
    bits = []
    if prev.get("head") != cur["head"]:
        bits.append(f"master {prev.get('head')} -> {cur['head']}")
    before, now_runs = set(prev.get("runs") or []), set(cur["runs"])
    if before - now_runs:
        bits.append("runs ended: " + ", ".join(sorted(before - now_runs)))
    if now_runs - before:
        bits.append("runs begun: " + ", ".join(sorted(now_runs - before)))
    fresh = len(set(cur["unread"]) - set(prev.get("unread") or []))
    if fresh:
        bits.append(f"{fresh} new unread report(s)")
    if prev.get("landing") != cur["landing"]:
        bits.append("landing changed")
    return f"changes since the status {ago(cur['at'] - prev.get('at', cur['at']))} ago: " + ("; ".join(bits) or "none")


def save_snapshot(path, snap):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(snap, f)
    except OSError:
        pass   # a sandboxed shell may not write there; the next status then compares with an older snapshot


WATCH_STALE_S = 20 * 60


def section_watch(root, out, now=None, stale_only=False):
    """Standing watch freshness from notes/watch-state.json (serve.py runs board/watch.py tick every minute)."""
    st = jload(os.path.join(root, "notes", "watch-state.json"))
    at = st.get("at") if isinstance(st, dict) else None
    if isinstance(at, (int, float)):
        age = max(0.0, (time.time() if now is None else now) - at)
        mins = int(age // 60)
        if age <= WATCH_STALE_S:
            if not stale_only:
                out.append(f"watch: last look {mins} min ago")
            return
        out.append(f"watch: no look for {mins} min; serve.py runs it, restart 8800 with tools/ops/restart_serve.py")
        return
    out.append("watch: no look yet (no watch-state.json); serve.py runs it, restart 8800 with tools/ops/restart_serve.py")


def section_backup(out, dest=None, now=None, wake=False):
    """Nightly world-data backup status from status.json (tools/ops/nightly_backup.py)."""
    try:
        ops = os.path.join(HERE, "ops")
        if ops not in sys.path:
            sys.path.insert(0, ops)
        import nightly_backup
        line = nightly_backup.status_line(dest, wake=wake, now=now)
        if line:
            out.append(line)
    except Exception:  # noqa: BLE001 (sandboxed shell or unreadable status must never crash handoff.py status)
        out.append("backup: status unreadable")


def _record_inbox(live_root):
    try:
        return inbox.record(live_root)
    except Exception:  # noqa: BLE001 (bad UTF-8 or sandboxed shell must never crash handoff.py status)
        return []


def _register_session(live_root):
    try:
        sid = os.environ.get("CLAUDE_CODE_SESSION_ID") or ""
        if sid and "main" in inbox.session_roles(live_root):
            import reports
            reports.Box(live_root).register(sid)
    except Exception:  # noqa: BLE001 (sandboxed shell must never crash handoff.py status)
        pass


WORLD_QUEUE_CAP = 8
URGENT_QUEUE_STATUSES = ("running", "failed", "stopped", "not frozen")


def _run_world_section(out, name, fn):
    """Run one --world section; any failure prints `<name>: unknown (<error>)` so other sections still show."""
    try:
        lines = fn()
    except Exception as e:  # noqa: BLE001 (one unreadable or broken source must never hide the other sections)
        out.append(f"{name}: unknown ({type(e).__name__}: {e})")
    else:
        if lines:
            out.extend(lines)


def world_status(live_root, main_tree, *, backup_dest=None, now=None):
    """Read-only live world state (at most ~25 lines) for the world-data orchestrator (T-6435)."""
    pipeline = os.path.join(os.path.dirname(HERE), "pipeline")
    if pipeline not in sys.path:
        sys.path.insert(0, pipeline)
    now_t = time.time() if now is None else now
    tw = Path(live_root)
    out = [f"world status {datetime.fromtimestamp(now_t).strftime('%Y-%m-%d %H:%M')} local"]

    def _queue():
        import rebuildq
        qdata = rebuildq.status_data()
        runner = "running" if qdata["runner"] else "NOT running"
        wc = f", world_cores {qdata['world_cores']}" if qdata["world_cores"] is not None else ""
        jobs = qdata["jobs"]
        if not jobs:
            return [f"queue: empty (runner {runner}{wc})"]
        urgent = [r for r in jobs if r["status"] in URGENT_QUEUE_STATUSES]
        other = [r for r in jobs if r["status"] not in URGENT_QUEUE_STATUSES]
        rest_cap = max(0, WORLD_QUEUE_CAP - len(urgent))
        shown_ids = {r["id"] for r in urgent} | {r["id"] for r in other[:rest_cap]}
        lines = [f"queue (runner {runner}{wc}):"]
        for r in jobs:
            if r["id"] not in shown_ids:
                continue
            when = (f" ({rebuildq.age(r['ended'])} ago)" if r.get("ended")
                    else f" ({rebuildq.age(r['started'])})" if r["status"] == "running" and r.get("started")
                    else "")
            why = f" -- {r['why'][:90]}" if r.get("why") else ""
            lines.append(f"  {r['id']} [{r['status']}] {r['what'][:44]}{when}{why}")
        hidden = other[rest_cap:]
        if hidden:
            counts = ", ".join(f"{n} {s}" for s, n in collections.Counter(r["status"] for r in hidden).items())
            lines.append(f"  +{len(hidden)} more ({counts}; rebuildq.py status)")
        return lines

    def _stop():
        import rebuildq
        import run_report
        lines = []
        rq_stop = rebuildq.pause_reason(rebuildq.paths())
        if rq_stop is not None:
            lines.append(f"STOP (rebuildq): {rq_stop or 'present'}")
        wr_stop = run_report.stop_by(tw / "data/work/world_run/STOP", env={})
        if wr_stop:
            lines.append(f"STOP (world_run): {wr_stop}")
        return lines

    def _locks():
        import shared_lock
        lines = []
        for name, w in shared_lock.live_locks(tw):
            who = f" ({w['what']})" if w.get("what") else ""
            since_part = f" since {w['since']}" if w.get("since") else ""
            lines.append(f"lock {name}: pid {w.get('pid', '?')}{who}{since_part}")
        return lines

    def _last_run():
        import run_report
        last_run = run_report.last_run_line(Path(main_tree) / "artifacts" / "trainworld" / "world_run", root=tw)
        return [f"last world run: {last_run}"] if last_run else []

    def _stalled():
        import stalled
        found = stalled.items()
        return ["stalled asks:", *stalled.format_lines(found, cap=3, jobs_cap=3)] if found else []

    def _fit():
        import fit_board
        holds = fit_board.held_words(fit_board.records(tw))
        if not holds:
            return []
        parts = [f"{cc} ({', '.join(why)})" for cc, why in sorted(holds.items())]
        return ["fit board holds: " + "; ".join(parts)]

    def _freeze():
        import freeze
        newest = freeze.newest_summary(tw)
        return [f"newest freeze: {newest}"] if newest else []

    def _backup():
        ops = os.path.join(HERE, "ops")
        if ops not in sys.path:
            sys.path.insert(0, ops)
        import nightly_backup
        line = nightly_backup.status_line(backup_dest, wake=False, now=now_t)
        return [line] if line else []

    for name, fn in (("queue", _queue), ("STOP", _stop), ("locks", _locks), ("last world run", _last_run),
                     ("stalled asks", _stalled), ("fit board holds", _fit), ("newest freeze", _freeze), ("backup", _backup)):
        _run_world_section(out, name, fn)
    return out


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status")
    st.add_argument("--wake", action="store_true", help="about 10 lines for a routine wakeup")
    st.add_argument("--world", action="store_true", help="about 25 lines of live world state for the world-data orchestrator")
    a = ap.parse_args(argv)
    main_tree, live_root = str(twpaths.maps()), str(twpaths.main())
    if a.world:
        unsent_inbox = _record_inbox(live_root)
        out = world_status(live_root, main_tree)
        if unsent_inbox:
            out.append("unsent messages:")
            out += [f"  {ln}" for ln in unsent_inbox]
        print("\n".join(out))
        return
    unsent_inbox = _record_inbox(live_root)
    _register_session(live_root)
    try:
        import rebuildq
        rebuildq.sweep_dead()
    except Exception:  # noqa: BLE001 (sandboxed status must never fail on queue state)
        pass
    board = jload(os.path.join(live_root, "notes", "board-live.json"))
    root_obj = tasks.Root(live_root)
    if board:
        board["upnext"] = tasks.chain_first(board.get("upnext") or [], tasks.open_heads(root_obj))
    try:
        import startlist
        target, waiting = startlist.agent_target(root_obj)
    except (OSError, ValueError):
        target, waiting = tasks.TARGET_AGENTS, 0
    t0 = time.time()
    out = [f"handoff status {datetime.now().strftime('%Y-%m-%d %H:%M')} local (orchestrator on the board: {(board or {}).get('orchestrator', '?')})"]
    head = section_git(main_tree, out)
    section_builds(board, head, out, live_ver=builds_table.live(os.path.join(live_root, "tools", "feedback-inbox", "builds.json")))
    out.append(f"8800 http: {http_8800()}")
    section_watch(live_root, out, now=t0, stale_only=a.wake)
    section_backup(out, now=t0, wake=a.wake)
    procs = process_lines()
    rows = agent_runs(t0)
    landing = landing_line(os.path.join(live_root, "data", "work"))
    import reports
    unread = [r.get("id") for r in reports.Box(live_root).unread()]
    snap = {"at": t0, "head": head, "landing": landing, "unread": unread,
            "runs": sorted(f"{k} {r.get('name')}" for k, r in rows if r["state"] == "running")}
    prev = jload(snapshot_path(main_tree))
    save_snapshot(snapshot_path(main_tree), snap)
    if a.wake:
        out.insert(1, changes_line(prev, snap))
        if unsent_inbox:
            out.append("unsent messages:")
            out += [f"  {ln}" for ln in unsent_inbox]
        section_actions(live_root, out)
        out.append(board_line(board, target=target, waiting=waiting))
        out.append("agent runs:")
        out += worker_lines(rows, procs, t0, cap=6)
        out.append(landing)
        out.append("tree health (runs, agent hours, files changed, commits behind):")
        section_health(live_root, main_tree, board, out)
        section_build_times(main_tree, out, t0, slow_only=True)
        out.append(f"{len(unread)} unread report(s) (reports.py list); {len(jload(os.path.join(live_root, 'notes', 'asks.json')) or [])} open ask(s)")
        print("\n".join(out))
        return
    out.append(changes_line(prev, snap))
    if unsent_inbox:
        out.append("unsent messages:")
        out += [f"  {ln}" for ln in unsent_inbox]
    section_actions(live_root, out)
    out.append("trees (.tw-trees):")
    section_trees(main_tree, board, out, procs)
    out.append("tree health (runs, agent hours, files changed, commits behind):")
    section_health(live_root, main_tree, board, out)
    section_build_times(main_tree, out, t0)
    why = f", {waiting} wait to land" if waiting > tasks.BACKLOG_AT else ""
    out.append(f"agents on the board (target {target}{why}):")
    section_agents(board, out)
    out.append("agent runs (gemini_agent.py / claude_agent.py list; audits from the process list):")
    out += worker_lines(rows, procs, t0)
    out.append(landing)
    out.append("uncommitted in the main tree (trainworld, serve.py):")
    section_uncommitted(main_tree, out)
    out.append("open asks:")
    section_asks(live_root, out)
    out.append("unread agent reports (from sessions other than the current orchestrator):")
    section_reports(live_root, out)
    out.append("core claims:")
    section_cores(main_tree, out)
    out.append("world run:")
    section_world_run(main_tree, out)
    out.append("changelog:")
    section_changelog(live_root, out)
    out.append(f"({time.time() - t0:.1f} s)")
    print("\n".join(out))


if __name__ == "__main__":
    main()
