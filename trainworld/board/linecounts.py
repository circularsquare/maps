"""Source line counts per section, for the board's complexity graph (T-5468).

  python trainworld/board/linecounts.py record     add a row if master has a commit not yet counted; rewrites
                                                    board/line-counts.json (history.py record runs this hourly)
  python trainworld/board/linecounts.py backfill-branches   add dec/cases to rows that lack them (T-5488)
  python trainworld/board/linecounts.py backfill [--days 30]   one row per day (the day's last master commit) plus
                                                    v0.4.7.1, for the days before the first recorded row

notes/line-counts.jsonl: one row per line {t, c, sec{section: lines}, test, dec{section: decisions},
cases{section: case comments}} (dec/cases are absent on rows from before T-5488). Same files as checks/line-limit.mjs counts:
non-test .rs .ts .tsx .py .mjs .js .css under trainworld/. `test` is the exempt test code (tests.rs, *_tests.rs, *.test.ts,
test_*.py, checks/t<N>*, demand/t720.rs, intercity/t<N>.rs), kept off the stacked sections. Generated, scratch and vendored
files (wasm/, public/, notes/, checks/old/, *.min.js) count nowhere.
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TW = HERE.parent
REPO = TW.parent
ROWS = TW / "notes" / "line-counts.jsonl"
OVERRIDES = TW / "notes" / "branch-overrides.jsonl"
OUT = HERE / "line-counts.json"
BRANCH = "master"
MILESTONES = [("6692949a3", "v0.4.7.1")]

SECTIONS = [("sim/track", "Sim: track"), ("sim/demand", "Sim: demand and rest"), ("app/map", "App: map"), ("app/ui", "App: ui"),
            ("app/game", "App: game, workers, rest"), ("tools", "Pipeline, tools, checks")]
SOURCE = re.compile(r"\.(rs|ts|tsx|py|mjs|js|css)$")
TEST = [re.compile(p) for p in (r"_tests\.rs$", r"(^|/)tests(\.rs$|/)", r"\.test\.tsx?$", r"(^|/)test_[^/]*\.py$",
                                r"^trainworld/checks/t\d+[^/]*\.(mjs|py)$", r"^trainworld/sim/src/demand/(?:t720|intercity/t\d+)\.rs$")]
SKIP = [re.compile(p) for p in (r"^trainworld/checks/old/", r"^trainworld/notes/", r"\.min\.js$", r"^trainworld/app/public/",
                                r"^trainworld/app/src/wasm/")]
PREFIX = [("trainworld/sim/src/track/", "sim/track"), ("trainworld/sim/", "sim/demand"), ("trainworld/app/src/map/", "app/map"),
          ("trainworld/app/src/ui/", "app/ui"), ("trainworld/app/", "app/game"), ("trainworld/pipeline/", "tools"),
          ("trainworld/tools/", "tools"), ("trainworld/checks/", "tools")]


def section(path):
    """-> section slug, "test", or None for a file nothing counts."""
    if not path.startswith("trainworld/") or not SOURCE.search(path) or any(r.search(path) for r in SKIP):
        return None
    if any(r.search(path) for r in TEST):
        return "test"
    return next((s for p, s in PREFIX if path.startswith(p)), None)


def git(*args):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.stdout


def count(commit):
    """Lines per section at a commit. git grep -c '' is one process for the whole tree."""
    out = git("grep", "-c", "", commit, "--", "trainworld/*.rs", "trainworld/*.ts", "trainworld/*.tsx", "trainworld/*.py",
              "trainworld/*.mjs", "trainworld/*.js", "trainworld/*.css")
    sec, test = {s: 0 for s, _ in SECTIONS}, 0
    prefix = len(commit) + 1
    for line in out.splitlines():
        path, _, n = line[prefix:].rpartition(":")
        s = section(path)
        if s == "test":
            test += int(n)
        elif s:
            sec[s] += int(n)
    return {"sec": sec, "test": test}


def read_rows():
    if not ROWS.exists():
        return []
    return [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_overrides():
    """notes/branch-overrides.jsonl (agent-tree.mjs finish --branches-why) -> entries, newest first; [] before the first one."""
    if not OVERRIDES.exists():
        return []
    out = []
    for l in OVERRIDES.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out[::-1]


def write_rows(rows):
    tmp = ROWS.with_name(ROWS.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    os.replace(tmp, ROWS)
    out = {"sections": [{"slug": s, "name": n} for s, n in SECTIONS], "milestones": dict((c, n) for c, n in MILESTONES), "rows": rows,
           "overrides": read_overrides()}
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, OUT)


def branch_totals(commit):
    """-> {"dec": {section: decisions}, "cases": {section: case comments}} from checks/branch-delta.mjs --totals."""
    r = subprocess.run(["node", str(TW / "checks" / "branch-delta.mjs"), "--totals", commit], cwd=REPO, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    sec = json.loads(r.stdout)["sec"]
    return {"dec": {s: v["decisions"] for s, v in sec.items()}, "cases": {s: v["cases"] for s, v in sec.items()}}


def row_at(commit):
    t = git("log", "-1", "--format=%cI", commit).strip()
    when = dt.datetime.fromisoformat(t).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    return {"t": when, "c": commit[:9], **count(commit), **branch_totals(commit)}


def record():
    rows = read_rows()
    head = git("rev-parse", BRANCH).strip()
    if not head or (rows and head.startswith(rows[-1]["c"])):
        if rows and not OUT.exists():
            write_rows(rows)
        return None
    row = row_at(head)
    rows.append(row)
    write_rows(rows)
    return row


def backfill(days=30):
    rows = read_rows()
    stop = rows[0]["t"] if rows else "9"
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).strftime("%Y-%m-%d")
    lines = git("log", BRANCH, f"--since={since}", "--format=%H %cI").splitlines()   # newest first
    by_day = {}
    for l in lines:
        h, t = l.split()
        by_day.setdefault(dt.datetime.fromisoformat(t).astimezone(dt.timezone.utc).strftime("%Y-%m-%d"), h)   # a day's last commit
    picks = {h for h in by_day.values()} | {git("rev-parse", c).strip() for c, _ in MILESTONES}
    new = [r for r in (row_at(h) for h in picks) if r["t"] < stop]
    new.sort(key=lambda r: r["t"])
    write_rows(new + rows)
    return len(new)


def backfill_branches():
    """Fill dec/cases on rows that lack them."""
    rows = read_rows()
    n = 0
    for r in rows:
        if "dec" not in r or "cases" not in r:
            r.update(branch_totals(r["c"]))
            n += 1
    if n:
        write_rows(rows)
    return n


def main():
    a = sys.argv[1:]
    if a[:1] == ["record"]:
        r = record()
        print(json.dumps(r) if r else "master is already counted")
    elif a[:1] == ["backfill"]:
        print(f"{backfill(int(a[a.index('--days') + 1]) if '--days' in a else 30)} rows")
    elif a[:1] == ["backfill-branches"]:
        print(f"{backfill_branches()} rows")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
