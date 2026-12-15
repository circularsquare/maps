"""Read Anita's goals, the tasks serving them and her recorded confirmations."""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import twpaths

OPEN = ("P1", "P2", "P3")


class Goal(NamedTuple):
    section: str
    sentence: str


def read_goals(tw):
    path = Path(tw) / "GOALS.md"
    result = {}
    if not path.exists():
        return result
    initials = set()
    section = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            initial = section[:1].upper()
            if not initial or initial in initials:
                raise ValueError(f"GOALS.md: each section needs a distinct initial ({section})")
            initials.add(initial)
        elif section and (item := re.fullmatch(r"(\d+)\.\s+(.+)", line)):
            gid = initial + item[1]
            if gid in result:
                raise ValueError(f"GOALS.md: duplicate goal {gid}")
            result[gid] = Goal(section, item[2].strip())
    return result


def split_ids(value):
    return [part.strip() for part in value.split(",")]


def validate(catalog, ids):
    for gid in ids:
        if gid not in catalog:
            raise ValueError(f"unknown goal '{gid}' (see GOALS.md)")


def goal_ids(rest):
    import tasks
    return [gid for kind, value in tasks.TAG_RE.findall(rest) if kind == "goal" for gid in split_ids(value)]


def sentences(catalog, head):
    return {gid: catalog[gid].sentence if gid in catalog else "Unknown goal in GOALS.md." for gid in goal_ids(head)}


def achieved(tw, catalog=None):
    import asks
    if catalog is None:
        catalog = read_goals(tw)
    result = {}
    for event in asks.Store(tw).logged():
        if event.get("event") != "answer" or not event.get("note", "").strip():
            continue
        for approved in event.get("goals_true", []):
            gid = approved["id"]
            if gid in catalog and catalog[gid].sentence == approved["sentence"]:
                result[gid] = event
    return result


def serving(tw):
    import tasks
    holders = defaultdict(list)
    path = Path(tw) / "TASKS.md"
    if path.exists():
        for tid, head in tasks.heads_of(path.read_text(encoding="utf-8")).items():
            if head.partition(" ")[0] in OPEN:
                for gid in goal_ids(head):
                    holders[gid].append(tid)
    return holders


def list_goals(tw, gaps_only=False, catalog=None):
    if catalog is None:
        catalog = read_goals(tw)
    if not catalog:
        return
    done = achieved(tw, catalog)
    holders = serving(tw)
    for gid, goal in catalog.items():
        if gaps_only and (gid in done or holders.get(gid)):
            continue
        if gid in done:
            status = f"achieved ({done[gid]['id']})"
        else:
            status = ", ".join(holders[gid]) or "served by no open task"
        print(f"{gid}: {goal.sentence} — {status}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list"])
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    try:
        list_goals(args.root or twpaths.main())
    except ValueError as exc:
        sys.exit(str(exc))
