"""Recurring checks, filed as tasks when due (T-5746). The one list of periodic orchestrator jobs is JOBS below.

    venv\\Scripts\\python.exe trainworld/tools/recurring.py [--file] [--now YYYY-MM-DD[THH:MM]] [--root DIR]
    recurring.py file --key KEY --line LINE --title TITLE --context CONTEXT --goal GOAL

Lists each job, when it was last filed and whether it is due; --file files the due ones (the hourly orchestrator
watchdog, tools/ops/orch_watchdog.py, does that on every run). A job is due when the task it last filed is no longer
open in TASKS.md and `every` days have passed since that filing (before its first filing: since `since`). Filing goes
through tasks.py add under the tasks lock, with the next unused id and the job's priority (default P3), into the "Code
health" section. notes/recurring.json records the filing date, including local time for intervals under a day.
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
import shared_lock  # noqa: E402
import tasks  # noqa: E402
import twpaths  # noqa: E402

SECTION = "Code health"
TID = re.compile(r"\bT-(\d+)\b")
JOBS = [
    {"name": "tree-review", "every": 0.5, "since": "2026-12-30", "line": "workflow", "priority": "P1",
     "title": "Review every worktree",
     "context": "The orchestrator follows notes/tree-review.md twice a day, including joint trees and shared builds.",
     "goal": "Give a reason and end point for every tree kept. Save unlanded work before removal and report both counts."},
    {"name": "zone-pieces", "every": 30, "since": "2026-12-29", "line": "region-redraws",
     "title": "Check small pieces on zone borders",
     "context": "Run checks/split_zones.py --waiting across shipped borders, one core.",
     "goal": "File pieces still misplaced after both zones were rebuilt."},
    {"name": "code-health", "every": 14, "since": "2026-11-28", "line": "code-health", "title": "Fortnightly code health review",
     "context": "The read-only review of whether the code is getting harder to change, procedure in docs/code-health.md "
                "(Anita 11-28: every two weeks).",
     "goal": "notes/code-health-<date>.md and its area files; findings worth doing filed on line code-health."},
    {"name": "player-sweep", "every": 1, "since": "2026-12-28", "line": "checks", "priority": "P2",
     "title": "Read what players wrote since the last sweep",
     "context": "Daily (Anita 12-28: a subagent, a standardized process). One Opus agent follows notes/player-sweep.md: Discord and "
                "the in-game reports. Twitter has no reader; Anita pastes those.",
     "goal": "notes/player-sweep-<date>.md written, its message with Anita, its tasks filed."},
]


def state_path(r):
    return os.path.join(r.root, "notes", "recurring.json")


def load_state(r):
    try:
        with open(state_path(r), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(r, state):
    for gone in ("settings-matrix", "rules-prune"):
        state.pop(gone, None)
    shared_lock.write_atomic(state_path(r), (json.dumps(state, indent=2) + "\n").encode("utf-8"))


def next_id(r):
    """One past the highest task id in TASKS.md, the archives and the notes' T-<n>.md files (ids given out early have notes)."""
    texts = [tasks.read(p)[0] for p in [r.tasks, r.archive] + glob.glob(os.path.join(r.root, "ARCHIVE-to-*.md"))
             if os.path.exists(p)]
    texts.append(" ".join(os.path.basename(p) for p in glob.glob(os.path.join(r.root, "notes", "T-*.md"))))
    top = max([0] + [int(n) for t in texts for n in TID.findall(t)])
    return f"T-{top + 1}"


def open_id(last, lines):
    if last and tasks.find_head(lines, last["id"]):
        return last["id"]


def filing_time(key, now):
    if any(j["name"] == key and j["every"] < 1 for j in JOBS):
        return now.isoformat()
    return now.date().isoformat()


def due(job, last, open_lines, now):
    """(due, why) for one job given its last filing ({"id", "filed"} or None), TASKS.md's lines and the local time."""
    if open_id(last, open_lines):
        return False, f"{last['id']} still open"
    start = datetime.fromisoformat(last["filed"] if last else job["since"])
    when = start + timedelta(days=job["every"])
    key = job["name"]
    return when <= now, f"{'filed' if last else 'since'} {filing_time(key, start)}, due {filing_time(key, when)}"


def file_one(r, key, line, title, context, goal, priority="P3", now=None):
    with r.locked():
        state = load_state(r)
        existing = open_id(state.get(key), tasks.read(r.tasks)[0].splitlines())
        if existing:
            return f"open {existing}"
        tid = next_id(r)
        a = SimpleNamespace(id=tid, line=line, title=title, context=context, goal=goal,
                            priority=priority, need=None, after=None, other=None, section=SECTION, dry_run=False)
        if tasks.cmd_add(r, a):
            return None
        state[key] = {"id": tid, "filed": filing_time(key, now or datetime.now())}
        save_state(r, state)
    tasks.refresh_board(r.root)
    return f"filed {tid}"


def run(r, now, file=False):
    """One line per job; with file, files the due ones. now: a date (its midnight) or a datetime (an aware one is taken
    to local time). Returns the lines."""
    if not os.path.exists(r.tasks):
        return ["no TASKS.md"]
    if not isinstance(now, datetime):
        now = datetime(now.year, now.month, now.day)
    elif now.tzinfo:
        now = now.astimezone().replace(tzinfo=None)
    out = []
    for job in JOBS:
        key = job["name"]
        is_due, why = due(job, load_state(r).get(key), tasks.read(r.tasks)[0].splitlines(), now)
        result = 'due' if is_due else 'not due'
        if is_due and file:
            result = file_one(r, key, job["line"], job["title"], job["context"], job["goal"],
                              job.get("priority", "P3"), now) or "due, but tasks.py add refused it"
        out.append(f"{key}: {result} ({why})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", action="store_true", help="file the due jobs as tasks")
    ap.add_argument("--now", help="local YYYY-MM-DD[THH:MM] to act as (default: now)")
    ap.add_argument("--root", help="another copy of trainworld/ (default: the main tree's)")
    single = ap.add_subparsers(dest="command").add_parser("file")
    for field in ("key", "line", "title", "context", "goal"):
        single.add_argument("--" + field, required=True)
    single.add_argument("--priority", default="P3")
    a = ap.parse_args(argv)
    r = tasks.Root(a.root or str(twpaths.main()))
    if a.command == "file":
        result = file_one(r, a.key, a.line, a.title, a.context, a.goal, a.priority)
        if not result:
            return 1
        print(result)
        return 0
    for ln in run(r, datetime.fromisoformat(a.now) if a.now else datetime.now(), a.file):
        print(ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
