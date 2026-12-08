"""Recurring checks, filed as tasks when due (T-5746). The one list of periodic orchestrator jobs is JOBS below.

    venv\\Scripts\\python.exe trainworld/tools/recurring.py [--file] [--now YYYY-MM-DD[THH:MM]] [--root DIR]

Lists each job, when it was last filed and whether it is due; --file files the due ones (the hourly orchestrator
watchdog, tools/ops/orch_watchdog.py, does that on every run). A job is due when the task it last filed is no longer
open in TASKS.md and its period has passed since that filing (before its first filing: since `since`): `landings`
(that many rows in notes/landings.jsonl since) when the job has it, else `every` days. Filing goes through tasks.py add under the tasks lock, with the next unused id and
the job's priority (default P3), into the "Code health" section; notes/recurring.json keeps each job's last filing as
{"id": ..., "filed": "YYYY-MM-DD"}, local time "YYYY-MM-DDTHH:MM" for a `landings` job.
"""
import argparse
import contextlib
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
import tasks  # noqa: E402
import twpaths  # noqa: E402

SECTION = "Code health"
TID = re.compile(r"\bT-(\d+)\b")
JOBS = [
    {"name": "rules-prune", "every": 7, "since": "2026-12-07", "line": "checks", "title": "Weekly rule-file prune",
     "context": "Read trainworld/CLAUDE.md, docs/orchestrator.md, docs/orchestrator-ref.md and the takeover and handoff "
                "skills paragraph by paragraph: keep the judgement calls, delete what a tool already enforces, fix "
                "contradictions, list rules a check could enforce. The first: "
                "artifacts/trainworld/review/rules-prune-2026-12-07.md.",
     "goal": "A read-only delete list in artifacts/trainworld/review/rules-prune-<date>.md for Anita's yes, and tasks "
             "for the rules that become checks."},
    {"name": "code-health", "every": 14, "since": "2026-11-28", "line": "code-health", "title": "Fortnightly code health review",
     "context": "The read-only review of whether the code is getting harder to change, procedure in docs/code-health.md "
                "(Anita 11-28: every two weeks).",
     "goal": "notes/code-health-<date>.md and its area files; findings worth doing filed on line code-health."},
    {"name": "settings-matrix", "every": 7, "since": "2026-12-06", "line": "checks", "title": "Weekly non-default settings check",
     "context": "node trainworld/checks/settings-matrix.mjs (T-4426; about 5 minutes, 3 cores, its own Vite; --last says "
                "when it last ran). It runs the game under the settings the standing checks never use.",
     "goal": "A passing run in notes/settings-check-ledger.jsonl, or a task for each failing scenario."},
    # T-5839; Anita 12-08 ~17:06: every 10 landings (was every 6 hours); the 17:00 audit covered everything before
    {"name": "close-audit", "landings": 10, "since": "2026-12-08T17:05", "line": "checks", "title": "Close audit", "priority": "P2",
     "context": "Read-only, by Neon (gemini_audit.py), outside the Claude orchestrator: for every ARCHIVE.md line dated "
                "since the previous close-audit filing (notes/recurring.json), compare its outcome with the task's newest "
                "worker report and notes/T-x.md, and check one claim per task against master by grep. First run: "
                "artifacts/trainworld/review/audit-2026-12-08/pass1-summary.md covers everything before.",
     "goal": "artifacts/trainworld/review/close-audit-<date>.md: one line per mismatch, or \"no mismatches\". Mismatches go "
             "to Anita in the orchestrator's next message; each gets a fix task or an archive rewording."},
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
    tmp = state_path(r) + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
    os.replace(tmp, state_path(r))


def next_id(r):
    """One past the highest task id in TASKS.md, the archives and the notes' T-<n>.md files (ids given out early have notes)."""
    texts = [tasks.read(p)[0] for p in [r.tasks, r.archive] + glob.glob(os.path.join(r.root, "ARCHIVE-to-*.md"))
             if os.path.exists(p)]
    texts.append(" ".join(os.path.basename(p) for p in glob.glob(os.path.join(r.root, "notes", "T-*.md"))))
    top = max([0] + [int(n) for t in texts for n in TID.findall(t)])
    return f"T-{top + 1}"


def stamp(job, t):
    return t.date().isoformat() if "every" in job else t.isoformat(timespec="minutes")


def landings_since(r, start):
    """Rows of notes/landings.jsonl landed after the local time start."""
    n = 0
    try:
        with open(os.path.join(r.root, "notes", "landings.jsonl"), encoding="utf-8") as f:
            for ln in f:
                try:
                    t = datetime.fromisoformat(json.loads(ln)["t"].replace("Z", "+00:00"))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                n += t.astimezone().replace(tzinfo=None) > start
    except OSError:
        pass
    return n


def due(job, last, open_lines, now, landed=lambda start: 0):
    """(due, why) for one job given its last filing ({"id", "filed"} or None), TASKS.md's lines and the local time."""
    if last and tasks.find_head(open_lines, last["id"]):
        return False, f"{last['id']} still open"
    start = datetime.fromisoformat(last["filed"] if last else job["since"])
    if "landings" in job:
        k = landed(start)
        return k >= job["landings"], f"{'filed' if last else 'since'} {stamp(job, start)}, {k} of {job['landings']} landings"
    when = start + timedelta(days=job["every"])
    return when <= now, f"{'filed' if last else 'since'} {stamp(job, start)}, due {stamp(job, when)}"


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
    state = load_state(r)
    filed = False
    with r.locked() if file else contextlib.nullcontext():
        for job in JOBS:
            lines = tasks.read(r.tasks)[0].split("\n")
            is_due, why = due(job, state.get(job["name"]), lines, now, lambda s: landings_since(r, s))
            if not (is_due and file):
                out.append(f"{job['name']}: {'due' if is_due else 'not due'} ({why})")
                continue
            tid = next_id(r)
            a = SimpleNamespace(id=tid, line=job["line"], title=job["title"], context=job["context"], goal=job["goal"],
                                priority=job.get("priority", "P3"), need=None, after=None, other=None, section=SECTION,
                                dry_run=False)
            if tasks.cmd_add(r, a):
                out.append(f"{job['name']}: due, but tasks.py add refused it (printed above)")
                continue
            state[job["name"]] = {"id": tid, "filed": stamp(job, now)}
            save_state(r, state)
            filed = True
            out.append(f"{job['name']}: filed {tid} ({why})")
    if filed:
        tasks.refresh_board(r.root)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", action="store_true", help="file the due jobs as tasks")
    ap.add_argument("--now", help="local YYYY-MM-DD[THH:MM] to act as (default: now)")
    ap.add_argument("--root", help="another copy of trainworld/ (default: the main tree's)")
    a = ap.parse_args(argv)
    r = tasks.Root(a.root or str(twpaths.main()))
    for ln in run(r, datetime.fromisoformat(a.now) if a.now else datetime.now(), a.file):
        print(ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
