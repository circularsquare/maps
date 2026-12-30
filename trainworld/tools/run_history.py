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
                             tasks in `tasks` and still reset them. The retry gate additionally excludes each run whose
                             own tree landed, even on a partial landing.
Only a run that changed source files is a try (is_source), however small the change. A runner's state.json and an
in-session record carry "changed": the source files that run changed; one that is still running, or that
agent_tokens.py backfill found no evidence for, says nothing and counts. A resumed session (claude_agent.py / gemini_agent.py resume) keeps
its one record, so it is the same try; "idle_s", the waits between its sessions, is no agent time.
Read-only rounds never count. The launch row records the kind ("readonly": "design" | "review" | "bench") for itself and the one runner
or in-session run paired with it, whatever that run is called. A launch paired with a run that is no try doesn't count.
A task's "Folds in T-a, T-b" line in TASKS.md (read once, in sources()) adds those ids' runs and hours to its own, so a fold
can't reset a count.
A run matches when its task is one asked for, or its tree (or agent name, which is the tree by convention) is the tree
asked for and its task matches or is unset. runs = the larger of the launches and the tries (excluding "stopped" runs); hours sum the tries' durations."""
import glob
import hashlib
import json
import os
import subprocess
import sys
import re
import time
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [p for p in (HERE, os.path.join(HERE, "ops")) if p not in sys.path]
import claude_audit  # noqa: E402
import tree_guard  # noqa: E402

LAUNCHES = os.path.join("notes", "launches.jsonl")
LANDINGS = os.path.join("notes", "landings.jsonl")
NAMED_LEAD = 3600
SPAWN_GAP = 300          # seconds from tasks.py launch to its agent starting, for a run not named as its launch is


def is_source(rel):
    """Whether a change to this repo path is work on the code, not notes, check output or the shared bookkeeping docs."""
    parts = rel.replace("\\", "/").split("/")
    return not ("notes" in parts[:-1] or parts[0] == "artifacts" or parts[-1] in tree_guard.DOCS)


def edited_sources(root, paths):
    """The source files among the absolute paths an agent wrote, named from their tree. Only the projects folder holds
    code, so scratch and memory files elsewhere never count."""
    maps = os.path.dirname(os.path.abspath(root))
    projects = os.path.dirname(maps).replace("\\", "/").rstrip("/") + "/"
    in_tree = r"^(?:%s/)?(?:\.tw-trees/[^/]+/)?" % re.escape(os.path.basename(maps))
    out = set()
    for p in paths:
        p = os.path.normpath(p).replace("\\", "/")
        if p.lower().startswith(projects.lower()):
            rel = re.sub(in_tree, "", p[len(projects):], flags=re.I)
            if is_source(rel):
                out.add(rel)
    return sorted(out)


def tree_snapshot(tree):
    """{path: content hash, None if deleted} of the tree's uncommitted source files, or None when git can't say. Game
    JSON copied in with the tree and not edited is nobody's change."""
    try:
        r = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "-z", "--no-renames", "-uall"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                           creationflags=claude_audit.CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode:
        return None
    copied = set(claude_audit.copied_unedited_game_json(Path(tree)))
    out = {}
    for rel in (e[3:] for e in r.stdout.split("\0") if e):
        if rel in copied or not is_source(rel):
            continue
        try:
            with open(os.path.join(tree, rel), "rb") as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            out[rel] = None
    return out


def changed_since(tree, before):
    """The source files that differ from a tree_snapshot, or None when either side is unknown."""
    after = None if before is None else tree_snapshot(tree)
    if after is None:
        return None
    return sorted(p for p in before.keys() | after.keys() if before.get(p, "") != after.get(p, ""))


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


def latest_start(run):
    """When a runner record's current session began: its last resume, else its start."""
    return local_epoch(run.get("resumed") or run.get("started"))


def iso_epoch(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        return None


RUNNER_DIRS = (("claude", "agents"), ("gemini", "agents"), ("codex", "agents"))
ALL_RUN_DIRS = (*RUNNER_DIRS, ("claude", "builders"))


def runner_runs(root, where=RUNNER_DIRS, names=None):
    """Every run's state.json; names: only the run folders called "<name>-...", the rest are never opened."""
    maps = os.path.dirname(os.path.abspath(root))
    out = []
    for parts in where:
        folder = os.path.join(maps, "artifacts", "trainworld", *parts)
        if names is None:
            paths = glob.glob(os.path.join(folder, "*", "state.json"))
        else:
            prefixes = tuple(f"{n}-" for n in names)
            entries = os.listdir(folder) if os.path.isdir(folder) else []
            paths = [os.path.join(folder, e, "state.json") for e in entries if e.startswith(prefixes)]
        for p in paths:
            try:
                with open(p, encoding="utf-8") as f:
                    out.append({**json.load(f), "run": os.path.basename(os.path.dirname(p)), "dir": os.path.dirname(p)})
            except (OSError, ValueError):
                continue
    return out


def readonly_kind(row):
    """The read-only launch kind, else None. Rows from before `readonly` say "review": true."""
    return row.get("readonly") or ("review" if row.get("review") else None)


def _span(name, tree, task, t0, t1):
    return {"name": (name or "").lower(), "tree": (tree or "").lower(),
            "tasks": {t.strip() for t in str(task or "").split(",") if t.strip()}, "t0": t0, "t1": t1}


def _runner_span(r):
    return _span(r.get("name"), r.get("tree"), r.get("task"), local_epoch(r.get("started")), local_epoch(r.get("ended")))


def _token_name(r):
    return str(r.get("name") or "").split(":")[0].strip()


def _token_span(r):
    return _span(_token_name(r), None, r.get("task"), iso_epoch(r.get("start")), iso_epoch(r.get("at")))


def _launch_run_dist(launch, run, tl, named_until):
    """(not named alike, seconds apart) when the launch could be this run's, lower being likelier, else None. An
    in-session run's name is often its description, so one under another name matches if it started with the launch."""
    l_tasks = {str(t).strip() for t in (launch.get("tasks") or []) if str(t).strip()}
    if run["tasks"] and l_tasks and not (run["tasks"] & l_tasks):
        return None
    gap = abs(tl - run["t0"])
    l_tree = (launch.get("tree") or "").lower()
    if ((launch.get("name") or "").lower() == run["name"] and not (run["tree"] and l_tree and l_tree != run["tree"])
            and run["t0"] - NAMED_LEAD <= tl <= named_until):
        return False, gap
    return (True, gap) if gap <= SPAWN_GAP else None


def _pair(launches, spans, named_only=False):
    """{span index: launch index}, one to one, likeliest pairs first: a run belongs to its own launch, so a design or
    review launch can't excuse a build run that has one."""
    timed = sorted((t, j) for j, launch in enumerate(launches) if (t := iso_epoch(launch.get("t"))) is not None)
    pairs = []
    for i, s in enumerate(spans):
        t0 = s["t0"]
        if t0 is None:
            continue
        end = max(s["t1"] if s["t1"] is not None else t0, t0 + 5)
        lo = bisect_left(timed, (t0 - max(NAMED_LEAD, SPAWN_GAP),))
        hi = bisect_right(timed, (max(end, t0 + SPAWN_GAP), len(launches)))
        for t, j in timed[lo:hi]:
            d = _launch_run_dist(launches[j], s, t, end)
            if d is not None and not (named_only and d[0]):
                pairs.append((d, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def _marked(runners, tokens, launches):
    """(runners, tokens), each run carrying its launch's index ("launch") and that row's `readonly`: neither a runner nor
    an in-session agent records its own. Paired together, as a launch starts only one of them."""
    spans = [_runner_span(r) for r in runners] + [_token_span(r) for r in tokens]
    pairs = _pair(launches, spans)
    out = []
    for i, r in enumerate(runners + tokens):
        j = pairs.get(i)
        if j is not None:
            kind = readonly_kind(launches[j])
            r = {**r, "launch": j, **({"readonly": kind} if kind else {})}
        out.append(r)
    return out[:len(runners)], out[len(runners):]


def _is_try(run):
    return not readonly_kind(run) and run.get("changed") != []


def _cores():
    maps = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if maps not in sys.path:
        sys.path.append(maps)
    import cores
    return cores


def _parse_pid(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def born(pid):
    pid = _parse_pid(pid)
    return _cores().born(pid) if pid else None


def same_process(pid, born=None, since=None):
    pid = _parse_pid(pid)
    if not pid or (born is None and since is None):
        return False
    return _cores().alive(pid, born=born, since=since)


def lock_owner_alive(path, pid):
    """Whether process `pid`, named by lock file `path`, wrote it and still runs. For display: shared_lock.lock_file_live
    also has the age limits."""
    try:
        return same_process(pid, since=os.path.getmtime(path))
    except OSError:
        return False


def run_alive(r, pid_alive=None):
    if r.get("kind") == "builder":
        if not r.get("dir"):
            return False
        import builder
        return builder.session_open(r["dir"], r)
    if r.get("status") != "running" or not r.get("pid"):
        return False
    if pid_alive is not None:
        return bool(pid_alive(r["pid"]))
    return same_process(r["pid"], r.get("born"), latest_start(r))


def _tree_key(r):
    raw = str(r.get("tree") or r.get("name") or "").rstrip("/\\")
    return re.split(r"[/\\]", raw)[-1].lower() if raw else ""


COMMAND_TREE = re.compile(r"""(?:--tree(?:\s+|=)["']?(?=[\w.-]+(?:["'\s]|$))|\.tw-trees[/\\]+)([\w.-]+)""")


def process_holds(trees, exclude):
    import agent_cargo
    import handoff
    cores = _cores()
    # cores.load() treats unreadable data as an empty ledger. Removal must stop instead.
    claims = json.loads(cores.ledger_path().read_text(encoding="utf-8"))["claims"]
    held, _ = cores.prune(claims)
    names = {c["name"].lower() for c in held}
    lines = handoff.process_lines()
    if not lines:
        raise RuntimeError("cannot list processes for removal")
    skip = {str(pid) for pid in exclude}
    processes = {tree for line in lines if line.partition(" ")[0] not in skip for tree in COMMAND_TREE.findall(line)}
    return {tree: "running process" if tree in processes else "core claim" for tree in trees
            if tree in processes or tree in names or agent_cargo.rust_claim(tree) in names}


def busy_trees(root, since=None, *, processes=False, exclude_processes=(), exclude_pid=None, runs=None):
    """{lower-cased tree basename: "<run> (<kind>, pid N | session open | resumed <time>)"} for trees whose worker is
    alive now, or showed life at/after `since` (epoch seconds). Includes live full Rust tests."""
    import agent_cargo
    trees = list((Path(root).parent / ".tw-trees").glob("*"))
    out = process_holds((path.name.lower() for path in trees), exclude_processes) if processes else {}
    for path in trees:
        if run := agent_cargo.full_run(path):
            out[path.name.lower()] = run
    for r in (runner_runs(root, ALL_RUN_DIRS) if runs is None else runs):
        tree = _tree_key(r)
        if not tree or (exclude_pid is not None and r.get("pid") == exclude_pid):
            continue
        is_builder = r.get("kind") == "builder"
        kind = "builder" if is_builder else Path(r["dir"]).parents[1].name
        if run_alive(r):
            detail = "session open" if is_builder else f"pid {r.get('pid')}"
            out[tree] = f"{r['run']} ({kind}, {detail})"
            continue
        if since is not None:
            if is_builder:
                import builder
                life = builder.last_life(r["dir"], r)
                stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(life)) if life is not None else None
            else:
                life = latest_start(r)
                stamp = r.get("resumed") or r.get("started")
            if life is not None and life >= since:
                out.setdefault(tree, f"{r['run']} ({kind}, resumed {stamp})")
    return out


def _latest_runner(agent, runs):
    """The runner run behind a board row: the latest of its name that started no earlier than the row (5 min of slack),
    or None (an in-session agent, or a runner that has not written its state yet)."""
    board_t = iso_epoch(agent.get("started")) if agent.get("started") else None
    matched = [r for r in runs if r.get("name") and r.get("name") == agent.get("name")
               and (board_t is None or (t := latest_start(r)) is None or t >= board_t - 300)]
    return max(matched, key=lambda r: latest_start(r) or 0, default=None)


def run_folder(root, agent):
    """The name of the run folder behind a board row, which the runner or builder hands its worker as TW_WORKER_RUN; "" for none."""
    return (_latest_runner(agent, runner_runs(root, ALL_RUN_DIRS)) or {}).get("run", "")


def stale_runner_agents(root, agents, alive_fn=None, runs=None):
    """Board agent names whose matching runner state.json is non-'running' or whose runner process is gone.
    Agents with no matching runner state.json (e.g. Claude subagents or freshly-launched rows) are never stale."""
    if not agents:
        return set()
    if runs is None:
        runs = runner_runs(root)
    stale = set()
    for a in agents:
        latest = _latest_runner(a, runs)
        if latest and not run_alive(latest, pid_alive=alive_fn):
            stale.add(a.get("name"))
    return stale


def landing_tasks(row):
    """Task ids from a landings.jsonl row (handles `tasks` list/string and `task` string/list)."""
    out = set()
    for key in ("tasks", "task"):
        v = row.get(key)
        if isinstance(v, list):
            out.update(str(t).strip() for t in v if str(t).strip())
        elif isinstance(v, str):
            out.update(t.strip() for t in v.split(",") if t.strip())
    return out


def _stopped_launches(launches, stopped):
    """Indexes of the launches whose state.json run ended 'stopped'. By name only: a stopped runner must not take
    another agent's launch with it."""
    return set(_pair(launches, [_runner_span(r) for r in stopped], named_only=True).values())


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


def may_reach(root, trees, runs):
    """The tasks of trees ({task id: its tree}) whose history() could count `runs` runs, judged from the two logs and the
    run folders' names, so a caller reads every run's state only when one could."""
    rows = [(set(r.get("tasks") or []), _tree_key(r)) for r in jsonl(os.path.join(root, LAUNCHES))]
    rows += [({r.get("task")}, _token_name(r).lower()) for r in jsonl(os.path.join(root, "notes", "agent-tokens.jsonl"))]
    maps = os.path.dirname(os.path.abspath(root))
    folders = []
    for parts in RUNNER_DIRS:
        folder = os.path.join(maps, "artifacts", "trainworld", *parts)
        folders += [e.lower() for e in os.listdir(folder)] if os.path.isdir(folder) else []
    folds = folded_ids(root)
    out = set()
    for task, tree in trees.items():
        ids = {task, *folds.get(task, ())}
        seen = sum(bool(ids & named) or own == tree for named, own in rows)
        if seen + sum(e.startswith(f"{tree}-") for e in folders) >= runs:
            out.add(task)
    return out


def sources(root):
    """The files history() counts from, read once for a caller that asks about many tasks."""
    launches = jsonl(os.path.join(root, LAUNCHES))
    runners, tokens = _marked(runner_runs(root), jsonl(os.path.join(root, "notes", "agent-tokens.jsonl")), launches)
    rows = {"landings": jsonl(os.path.join(root, LANDINGS)), "runners": runners, "tokens": tokens, "launches": launches}
    by_task = {}
    for kind, records in rows.items():
        index = by_task[kind] = {}
        for i, row in enumerate(records):
            for task in _task_ids(kind, row):
                index.setdefault(task, []).append(i)
    # Backfill can change a run's "changed" after sources() returns.
    paired = {r["launch"]: r for r in runners + tokens if "launch" in r}
    return {**rows, "by_task": by_task, "paired": paired, "folds": folded_ids(root)}


def _task_ids(kind, row):
    if kind == "landings":
        return landing_tasks(row)
    if kind == "launches":
        return row.get("tasks") or []
    return [row.get("task")]


def partial_landing_count(root, task):
    """Landings that did part of the task and left it open."""
    return sum(task in (row.get("left") or []) for row in jsonl(os.path.join(root, LANDINGS)))


def history(root, tasks=(), tree=None, now=None, src=None, *, unlanded=False):
    """{"runs", "hours", "launches", "all_launches", "first_launch", "readonly"} for the given task ids and/or tree;
    "readonly" is {kind: launches}, "all_launches" counts all non-readonly launches (stopped and no-try included),
    and "first_launch" is the earliest ISO timestamp among them."""
    src = sources(root) if src is None else src
    now = time.time() if now is None else now
    tasks = {t for t in tasks if t}
    tasks |= {f for t in list(tasks) for f in src["folds"].get(t, ())}
    tree = (tree or "").lower()

    def records(kind):
        # Tree queries also match unassigned rows. Preserve file order for ties and count folded rows once.
        if tree:
            return enumerate(src[kind])
        index = src["by_task"][kind]
        return ((i, src[kind][i]) for i in sorted({i for task in tasks for i in index.get(task, ())}))

    land = [row for _, row in records("landings")]
    task_cut = max([iso_epoch(x.get("t") or x.get("at")) or 0 for x in land if tasks & landing_tasks(x)], default=-1)
    landed = {}
    for row in src["landings"] if unlanded else land:
        if key := _tree_key(row):
            landed[key] = max(landed.get(key, -1), iso_epoch(row.get("t") or row.get("at")) or 0)
    tree_cut = landed.get(tree, -1)

    def hit(kind, row, names, at):
        """A run of these tasks, or on this tree for these tasks (or with no task), since their last landing."""
        if unlanded:
            # A builder's session can predate the launch on a reused tree. Count both records on the launch side of the landing.
            origin = src["launches"][row["launch"]] if "launch" in row else row
            own = _tree_key(origin) if origin.get("tree") else _token_name(origin).lower()
            started = at if origin is row else iso_epoch(origin["t"])
            if (started or 0) <= landed.get(own, -1):
                return False
        row_tasks = {t for t in _task_ids(kind, row) if t}
        by_task = bool(tasks & row_tasks) and (at or 0) > task_cut
        by_tree = (bool(tree and tree in {(n or "").lower() for n in names}) and (at or 0) > tree_cut
                   and (not tasks or not row_tasks or bool(tasks & row_tasks)))
        return by_task or by_tree

    secs, done = 0.0, 0
    stopped = []
    for _, r in records("runners"):
        t0 = local_epoch(r.get("started"))
        if not _is_try(r) or not hit("runners", r, [r.get("tree"), r.get("name")], t0):
            continue
        if r.get("status") == "stopped":
            stopped.append(r)
            continue
        t1 = local_epoch(r.get("ended")) or (now if r.get("status") == "running" else t0)
        done += 1
        secs += max(0.0, (t1 or 0) - (t0 or 0) - r.get("idle_s", 0)) if t0 else 0.0
    for _, r in records("tokens"):
        if not _is_try(r) or not hit("tokens", r, [_token_name(r)], iso_epoch(r.get("start") or r.get("at"))):
            continue
        done += 1
        secs += (r.get("minutes") or 0) * 60
    launches, readonly = {}, {}
    all_launches, first_launch, first_epoch = 0, None, None
    for j, r in records("launches"):
        at = iso_epoch(r.get("t"))
        if not hit("launches", r, [r.get("tree"), r.get("name")], at):
            continue
        kind = readonly_kind(r)
        if kind:
            readonly[kind] = readonly.get(kind, 0) + 1
        else:
            all_launches += 1
            if at is not None and (first_epoch is None or at < first_epoch):
                first_epoch, first_launch = at, r.get("t")
            if j not in src["paired"] or _is_try(src["paired"][j]):
                launches[j] = r
    keys = list(launches)
    for k in _stopped_launches(list(launches.values()), stopped):
        del launches[keys[k]]
    return {
        "runs": max(done, len(launches)),
        "hours": round(secs / 3600, 2),
        "launches": len(launches),
        "all_launches": all_launches,
        "first_launch": first_launch,
        "readonly": readonly,
    }


def append(path, row):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_launch(root, name, tasks, tree, diagnosis=None, readonly=None, anita_ok=None, no_task=None, trivial=None, bench_only=None):
    row = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "name": name, "tasks": list(tasks), "tree": tree or name}
    if diagnosis:
        row["diagnosis"] = diagnosis
    if readonly:
        row["readonly"] = readonly
    if (anita_ok or "").strip():
        row["anita_ok"] = anita_ok.strip()
    if (no_task or "").strip():
        row["no_task"] = no_task.strip()
    if (trivial or "").strip():
        row["trivial"] = trivial.strip()
    if bench_only:
        row["bench_only"] = bench_only
    append(os.path.join(root, LAUNCHES), row)
