"""Agent runs per task and tree (T-5502), for tasks.py launch's retry circuit-breaker, handoff.py status's tree health
and the board's task rows (board/build.py).

Sources, all read-only here:
  ../artifacts/trainworld/{claude,gemini}/agents/*/state.json   claude_agent.py / gemini_agent.py runs (task, tree,
                                                                  started, ended; a running one counts to now)
  notes/agent-tokens.jsonl   in-session agents once finished (task, name "<agent>: <what>", minutes)
  notes/launches.jsonl       tasks.py launch's own rows ({t, name, tasks, tree, diagnosis}), so a launch counts before its
                             agent finishes
  notes/landings.jsonl       agent-tree.mjs finish's rows ({t, tree, task, tasks, left, change, commit, ...}): a landing ends
                             the count for the tasks it closed (`tasks`, never `left`: a --left task stays open, so its
                             runs and hours keep adding up) and for its tree. Rows before `left` existed listed --left
                             tasks in `tasks` and still reset them
Review runs ("review": true on a row, tasks.py launch --review) are read-only and never count.
A task's "Folds in T-a, T-b" line in TASKS.md (read once, in sources()) adds those ids' runs and hours to its own, so a fold
can't reset a count.
A run matches when its task is one asked for, or its tree (or agent name, which is the tree by convention) is the tree
asked for. runs = the larger of the launches and the finished-or-running runs (excluding "stopped" runs); hours sum the runs' durations."""
import glob
import json
import os
import sys
import re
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


def _all_runner_runs(root):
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


def _launch_run_dist(launch, r):
    """Seconds between launch and state.json run r when they match (name, tree, tasks, time window), else None."""
    tl = iso_epoch(launch.get("t"))
    t0 = local_epoch(r.get("started"))
    if tl is None or t0 is None:
        return None
    t1 = local_epoch(r.get("ended"))
    if not (t0 - 3600 <= tl <= max(t1 if t1 is not None else t0 + 5, t0 + 5)):
        return None
    if (launch.get("name") or "").lower() != (r.get("name") or "").lower():
        return None
    tree, l_tree = (r.get("tree") or "").lower(), (launch.get("tree") or "").lower()
    if tree and l_tree and l_tree != tree:
        return None
    r_tasks = {t.strip() for t in str(r.get("task") or "").split(",") if t.strip()}
    l_tasks = {str(t).strip() for t in (launch.get("tasks") or []) if str(t).strip()}
    if r_tasks and l_tasks and not (r_tasks & l_tasks):
        return None
    return abs(tl - t0)


def runner_runs(root):
    runs = _all_runner_runs(root)
    reviews = [l for l in jsonl(os.path.join(root, LAUNCHES)) if l.get("review")]
    if not runs or not reviews:
        return runs
    excluded = set()
    for launch in reviews:
        best = min(
            ((d, i) for i, r in enumerate(runs) if i not in excluded and (d := _launch_run_dist(launch, r)) is not None),
            default=None,
        )
        if best is not None:
            excluded.add(best[1])
    return [r for i, r in enumerate(runs) if i not in excluded]


def _pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    maps = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if maps not in sys.path:
        sys.path.append(maps)
    import cores
    return cores.alive(pid)


def stale_runner_agents(root, agents, alive_fn=None):
    """Board agent names whose matching runner state.json is non-'running' or whose PID is dead.
    Agents with no matching runner state.json (e.g. Claude subagents or freshly-launched rows) are never stale."""
    if not agents:
        return set()
    by_name = {}
    for r in _all_runner_runs(root):
        name = r.get("name")
        if name:
            by_name.setdefault(name, []).append(r)
    if not by_name:
        return set()
    check_alive = alive_fn or _pid_alive
    stale = set()
    for a in agents:
        name = a.get("name")
        recs = by_name.get(name)
        if not recs:
            continue
        board_t = iso_epoch(a.get("started")) if a.get("started") else None
        matched = [r for r in recs if board_t is None or (t := local_epoch(r.get("started"))) is None or t >= board_t - 300]
        if not matched:
            continue
        latest = max(matched, key=lambda r: local_epoch(r.get("started")) or 0)
        if latest.get("status") != "running" or not check_alive(latest.get("pid")):
            stale.add(name)
    return stale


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


def _drop_stopped_launches(launches, stopped):
    """Exclude launches.jsonl entries whose corresponding state.json run ended 'stopped'."""
    if not stopped or not launches:
        return launches
    used = set()
    for r, _ in stopped:
        best = min(
            ((d, i) for i, l in enumerate(launches) if i not in used and (d := _launch_run_dist(l, r)) is not None),
            default=None,
        )
        if best is not None:
            used.add(best[1])
    return [launch for i, launch in enumerate(launches) if i not in used]


def folded_ids(root):
    """{open task id: [ids its TASKS.md "Folds in" line lists]}."""
    out, head = {}, None
    try:
        with open(os.path.join(root, "TASKS.md"), encoding="utf-8") as f:
            for line in f:
                m = re.match(r"- (T-\d+) ", line)
                head = m.group(1) if m else head
                m = re.search(r"Folds in ((?:T-\d+[, ]*(?:and )?)+)", line)
                if m and head:
                    out.setdefault(head, []).extend(re.findall(r"T-\d+", m.group(1)))
    except OSError:
        pass
    return out


def sources(root):
    """The files history() counts from, read once for a caller that asks about many tasks."""
    return {"landings": jsonl(os.path.join(root, LANDINGS)), "runners": runner_runs(root),
            "tokens": jsonl(os.path.join(root, "notes", "agent-tokens.jsonl")),
            "launches": jsonl(os.path.join(root, LAUNCHES)), "folds": folded_ids(root)}


def partial_landing_count(root, task):
    """Landings that did part of the task and left it open."""
    return sum(task in (row.get("left") or []) for row in jsonl(os.path.join(root, LANDINGS)))


def history(root, tasks=(), tree=None, now=None, src=None):
    """{"runs", "hours", "launches"} for the given task ids and/or tree."""
    src = sources(root) if src is None else src
    now = time.time() if now is None else now
    tasks = {t for t in tasks if t}
    tasks |= {f for t in list(tasks) for f in src["folds"].get(t, ())}
    tree = (tree or "").lower()

    land = src["landings"]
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
    stopped = []
    for r in src["runners"]:
        t0 = local_epoch(r.get("started"))
        if not hit(r, [r.get("task")], [r.get("tree"), r.get("name")], t0):
            continue
        if r.get("status") == "stopped":
            stopped.append((r, t0))
            continue
        t1 = local_epoch(r.get("ended")) or (now if r.get("status") == "running" else t0)
        done += 1
        secs += max(0.0, (t1 or 0) - (t0 or 0)) if t0 else 0.0
    for r in src["tokens"]:
        if not hit(r, [r.get("task")], [str(r.get("name") or "").split(":")[0].strip()], iso_epoch(r.get("start") or r.get("at"))):
            continue
        done += 1
        secs += (r.get("minutes") or 0) * 60
    launches = [r for r in src["launches"]
                if hit(r, r.get("tasks") or [], [r.get("tree"), r.get("name")], iso_epoch(r.get("t")))]
    launches = _drop_stopped_launches(launches, stopped)
    return {"runs": max(done, len(launches)), "hours": round(secs / 3600, 2), "launches": len(launches)}


def append(path, row):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_launch(root, name, tasks, tree, diagnosis=None, review=False, anita_ok=None, no_task=None):
    row = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "name": name, "tasks": list(tasks), "tree": tree or name}
    if diagnosis:
        row["diagnosis"] = diagnosis
    if review:
        row["review"] = True
    if (anita_ok or "").strip():
        row["anita_ok"] = anita_ok.strip()
    if (no_task or "").strip():
        row["no_task"] = no_task.strip()
    append(os.path.join(root, LAUNCHES), row)
