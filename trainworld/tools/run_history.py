"""Agent runs per task and tree (T-5502), for tasks.py launch's retry circuit-breaker and handoff.py status's tree health.

Sources, all read-only here:
  ../artifacts/trainworld/{claude,gemini}/agents/*/state.json   claude_agent.py / gemini_agent.py runs (task, tree,
                                                                  started, ended; a running one counts to now)
  notes/agent-tokens.jsonl   in-session agents once finished (task, name "<agent>: <what>", minutes)
  notes/launches.jsonl       tasks.py launch's own rows ({t, name, tasks, tree, diagnosis}), so a launch counts before its
                             agent finishes
  notes/landings.jsonl       agent-tree.mjs finish's rows ({t, tree, task, tasks, change, commit, ...}): a landing ends
                             the count for its tasks and tree
Review runs ("review": true on a row, tasks.py launch --review) are read-only and never count.
A run matches when its task is one asked for, or its tree (or agent name, which is the tree by convention) is the tree
asked for. runs = the larger of the launches and the finished-or-running runs; hours sum the runs' durations."""
import glob
import json
import os
import time
from datetime import datetime, timezone

LAUNCHES = os.path.join("notes", "launches.jsonl")
LANDINGS = os.path.join("notes", "landings.jsonl")


def jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    if line.strip():
                        out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def local_epoch(s):
    """state.json times are local, with no zone (gemini_agent.now)."""
    try:
        return time.mktime(time.strptime(s or "", "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None


def iso_epoch(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        return None


def runner_runs(root):
    maps = os.path.dirname(os.path.abspath(root))
    out = []
    for kind in ("claude", "gemini"):
        for p in glob.glob(os.path.join(maps, "artifacts", "trainworld", kind, "agents", "*", "state.json")):
            try:
                with open(p, encoding="utf-8") as f:
                    out.append(json.load(f))
            except (OSError, ValueError):
                continue
    return out


def _landing_tasks(row):
    """Task ids from a landings.jsonl row (handles `tasks` list/string and `task` string/list)."""
    out = set()
    for key in ("tasks", "task"):
        v = row.get(key)
        if isinstance(v, list):
            out.update(str(t).strip() for t in v if str(t).strip())
        elif isinstance(v, str):
            out.update(t.strip() for t in v.split(",") if t.strip())
    return out


def history(root, tasks=(), tree=None, now=None):
    """{"runs", "hours", "launches"} for the given task ids and/or tree."""
    now = time.time() if now is None else now
    tasks = {t for t in tasks if t}
    tree = (tree or "").lower()

    land = jsonl(os.path.join(root, LANDINGS))
    task_cut = max([iso_epoch(x.get("t") or x.get("at")) or 0 for x in land if tasks & _landing_tasks(x)], default=-1)
    tree_cut = max([iso_epoch(x.get("t") or x.get("at")) or 0 for x in land if tree and tree == str(x.get("tree") or "").lower()], default=-1)

    def hit(row, task_ids, names, at):
        """A counted run: not a review, and not at or before the landing of its task (task match) or tree (tree match)."""
        if row.get("review"):
            return False
        by_task = bool(tasks & set(task_ids)) and (at or 0) > task_cut
        by_tree = bool(tree and tree in {(n or "").lower() for n in names}) and (at or 0) > tree_cut
        return by_task or by_tree

    secs, done = 0.0, 0
    for r in runner_runs(root):
        t0 = local_epoch(r.get("started"))
        if not hit(r, [r.get("task")], [r.get("tree"), r.get("name")], t0):
            continue
        t1 = local_epoch(r.get("ended")) or (now if r.get("status") == "running" else t0)
        done += 1
        secs += max(0.0, (t1 or 0) - (t0 or 0)) if t0 else 0.0
    for r in jsonl(os.path.join(root, "notes", "agent-tokens.jsonl")):
        if not hit(r, [r.get("task")], [str(r.get("name") or "").split(":")[0].strip()], iso_epoch(r.get("start") or r.get("at"))):
            continue
        done += 1
        secs += (r.get("minutes") or 0) * 60
    launches = [r for r in jsonl(os.path.join(root, LAUNCHES))
                if hit(r, r.get("tasks") or [], [r.get("tree"), r.get("name")], iso_epoch(r.get("t")))]
    return {"runs": max(done, len(launches)), "hours": round(secs / 3600, 2), "launches": len(launches)}


def append(path, row):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_launch(root, name, tasks, tree, diagnosis=None, review=False):
    row = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "name": name, "tasks": list(tasks), "tree": tree or name}
    if diagnosis:
        row["diagnosis"] = diagnosis
    if review:
        row["review"] = True
    append(os.path.join(root, LAUNCHES), row)
