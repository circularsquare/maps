"""Agent runs per task and tree (T-5502), for tasks.py launch's retry circuit-breaker and handoff.py status's tree health.

Sources, all read-only here:
  ../artifacts/trainworld/{claude,gemini}/agents/*/state.json   claude_agent.py / gemini_agent.py runs (task, tree,
                                                                  started, ended; a running one counts to now)
  notes/agent-tokens.jsonl   in-session agents once finished (task, name "<agent>: <what>", minutes)
  notes/launches.jsonl       tasks.py launch's own rows ({t, name, tasks, tree, diagnosis}), so a launch counts before its
                             agent finishes
A run matches when its task is one asked for, or its tree (or agent name, which is the tree by convention) is the tree
asked for. runs = the larger of the launches and the finished-or-running runs; hours sum the runs' durations."""
import glob
import json
import os
import time
from datetime import datetime, timezone

LAUNCHES = os.path.join("notes", "launches.jsonl")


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


def history(root, tasks=(), tree=None, now=None):
    """{"runs", "hours", "launches"} for the given task ids and/or tree."""
    now = time.time() if now is None else now
    tasks = {t for t in tasks if t}
    tree = (tree or "").lower()

    def hit(task_ids, names):
        return bool(tasks & set(task_ids)) or bool(tree and tree in {(n or "").lower() for n in names})

    secs, done = 0.0, 0
    for r in runner_runs(root):
        if not hit([r.get("task")], [r.get("tree"), r.get("name")]):
            continue
        t0 = local_epoch(r.get("started"))
        t1 = local_epoch(r.get("ended")) or (now if r.get("status") == "running" else t0)
        done += 1
        secs += max(0.0, (t1 or 0) - (t0 or 0)) if t0 else 0.0
    for r in jsonl(os.path.join(root, "notes", "agent-tokens.jsonl")):
        if not hit([r.get("task")], [str(r.get("name") or "").split(":")[0].strip()]):
            continue
        done += 1
        secs += (r.get("minutes") or 0) * 60
    launches = [r for r in jsonl(os.path.join(root, LAUNCHES)) if hit(r.get("tasks") or [], [r.get("tree"), r.get("name")])]
    return {"runs": max(done, len(launches)), "hours": round(secs / 3600, 2), "launches": len(launches)}


def record_launch(root, name, tasks, tree, diagnosis=None):
    row = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "name": name, "tasks": list(tasks), "tree": tree or name}
    if diagnosis:
        row["diagnosis"] = diagnosis
    with open(os.path.join(root, LAUNCHES), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
