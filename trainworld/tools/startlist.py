"""What can start now, for the board watch's idle and Up next lines: the tasks to launch into free agent slots, and the
tasks whose plan is to write or check."""
import itertools
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "ops") not in sys.path:
    sys.path.insert(0, str(HERE / "ops"))

import close_check  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402
import worktrees  # noqa: E402

REPORT_SLACK = 60  # seconds a run may still write its log after its report, without counting as working again
RESUMED_WINDOW = 600  # seconds a released builder's guard.log change counts it as still working
BUILDER_DIR = ("claude", "builders")
BUILDER_RUN = re.compile(r"^(.+)-\d{8}-\d{4,6}$")
REVIEW_PREFIXES = ("trainworld/sim/", "trainworld/app/", "trainworld/pipeline/", "sim/", "app/", "pipeline/")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def fresh_builders(root, now=None):
    """(folder names, agent names) in claude/builders whose guard.log changed within RESUMED_WINDOW."""
    folder = os.path.join(os.path.dirname(os.path.abspath(root)), "artifacts", "trainworld", *BUILDER_DIR)
    try:
        entries = os.listdir(folder)
    except OSError:
        return set(), set()
    now = time.time() if now is None else now
    fresh, names = set(), set()
    for e in entries:
        try:
            mtime = os.path.getmtime(os.path.join(folder, e, "guard.log"))
        except OSError:
            continue
        if now - mtime <= RESUMED_WINDOW:
            fresh.add(e)
            if m := BUILDER_RUN.match(e):
                names.add(m.group(1))
    return fresh, names


def working_agents(r, agents, runs=None):
    """The board rows still working: not one whose run has ended, nor one that has reported its code written or done and
    logged nothing since."""
    if runs is None:
        runs = run_history.runner_runs(r.root, run_history.ALL_RUN_DIRS, names={a.get("name") for a in agents})
    stale = run_history.stale_runner_agents(r.root, agents, runs=runs)
    said = reports.Box(r.root).latest_by_name(agents)

    def finished(a):
        rec = said.get(a.get("name"))
        return (bool(rec) and (tasks.is_code_written(rec) or tasks.fate_done(str(rec.get("text", ""))))
                and (tasks.run_log_mtime(r, a) or 0) <= run_history.iso_epoch(rec["at"]) + REPORT_SLACK)

    return [a for a in agents if a.get("name") not in stale and not finished(a)]


def resumed_builder_runs(runs, agents, fresh):
    """Newest active off-board Claude builder run dict per tree whose folder is in `fresh` and session is open."""
    if not fresh:
        return []
    on_board = {k for a in agents if (k := run_history._tree_key(a))}
    newest = {}
    for run in runs:
        if run.get("kind") != "builder" or not run.get("dir"):
            continue
        tree = run_history._tree_key(run)
        if not tree or tree in on_board:
            continue
        key = (run_history.latest_start(run) or 0, run.get("run") or "")
        prev = newest.get(tree)
        if prev is None or key > prev[0]:
            newest[tree] = (key, run)
    return [run for _, (_, run) in sorted(newest.items()) if run.get("run") in fresh and run_history.run_alive(run)]


def resumed_builders(runs, agents, fresh):
    """Trees with an active Claude builder run not on the board: newest builder folder per tree whose folder is in
    `fresh` (guard.log changed within RESUMED_WINDOW) and whose session is still open (so a recent handback doesn't
    count)."""
    return [run_history._tree_key(run) for run in resumed_builder_runs(runs, agents, fresh)]


def after_running(heads, skip):
    """This orchestrator's tasks that wait only on tasks being worked now: the next chain stage, planned while the stage
    before it runs (her 12-08: the plan-needed hint names what blocks the most, T-5675 behind a running T-5674)."""
    taken = {t for t, h in heads.items() if "(taking" in h}
    out = []
    for t, h in heads.items():
        pr, _, tail = h.partition(" ")
        m = tasks.AFTER_TAG.search(tail)
        pending = [x for x in re.findall(r"T-\d+", m.group(1)) if x in heads] if m else []
        if (t not in skip and t not in taken and pr in ("P1", "P2", "P3") and not tasks.world_task(h)
                and not tasks.WAITS_TAG.search(tail) and pending and all(x in taken for x in pending)):
            out.append(t)
    return out


def unplanned_tasks(r, heads, upnext, mine):
    """The tasks whose plan is to write or check, longest chain first. Lazy: each one looked at reads TASKS.md."""
    pool = tasks.chain_first(mine + after_running(heads, upnext + mine), heads)
    return (t for t in pool if tasks.plan_problem(r, t))


def _open_git_trees(maps):
    """{lower: name} of open git worktrees under maps; falls back to .tw-trees/ folders in non-git temp test dirs."""
    if (maps / ".git").exists():
        entries = worktrees.list_worktrees(str(maps))
        return {Path(e["worktree"]).name.lower(): Path(e["worktree"]).name
                for e in entries[1:] if Path(e["worktree"]).is_dir()}
    folder = maps / ".tw-trees"
    if not folder.is_dir():
        return {}
    return {p.name.lower(): p.name for p in folder.iterdir() if p.is_dir() and p.name != "_build"}


def _needs_review(tree_path, tree_runs):
    """True when the tree changed files under sim/, app/, or pipeline/ (work outside them needs no review)."""
    recorded = [str(p).replace("\\", "/") for run in tree_runs for p in (run.get("changed") or [])]
    if recorded:
        return any(p.startswith(REVIEW_PREFIXES) for p in recorded)
    if (tree_path / ".git").exists():
        try:
            p = subprocess.run(["git", "-C", str(tree_path), "diff", "--name-only", "master", "--",
                                "trainworld/sim", "trainworld/app", "trainworld/pipeline"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=8, creationflags=_NO_WINDOW)
            if p.returncode == 0 and p.stdout.strip():
                return True
            u = subprocess.run(["git", "-C", str(tree_path), "ls-files", "--others", "--exclude-standard", "--",
                                "trainworld/sim", "trainworld/app", "trainworld/pipeline"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=8, creationflags=_NO_WINDOW)
            if u.returncode == 0 and u.stdout.strip():
                return True
        except (OSError, subprocess.SubprocessError):
            pass
    return False


def _review_hold(art, tree, tid, since, report_at, tree_path, tree_runs):
    """Reason a finished task is held on review, or None when reviewed or no review is due.
    A FIX verdict blocks only until a Fate: done report newer than that review exists; PLAN CHANGE stays blocked until
    a new review."""
    verdict, plan_change, review_at = close_check.latest_review_verdict(art, tree, tid, since)
    if verdict:
        if plan_change:
            return "review: PLAN CHANGE"
        if verdict.upper().startswith("PASS"):
            return None
        if verdict.upper().startswith("FIX"):
            return None if report_at > review_at else "review: FIX"
        return f"review: {verdict}"
    return "needs review" if _needs_review(tree_path, tree_runs) else None


def built_unlanded(r, ends=None, *, open_trees=None, launches=None, runs=None, busy=None, can_land_only=False):
    """Single source for unlanded built work and whether each task can land now: newest report with a Fate/Code written
    marker is Fate: done, open git tree, nothing running in the tree, not landed since, no open hold, and reviewed where
    a review is due (FIX is not reviewed; work outside sim, app and pipeline needs none)."""
    if ends is None:
        ends = tasks.ends_of(r)
    heads = ends["heads"]
    if launches is None:
        launches = run_history.jsonl(Path(r.root) / run_history.LAUNCHES)
    if not launches:
        return {}
    last = {}
    for row in launches:
        if tasks.builder_launch(row):
            for tid in row.get("tasks") or []:
                if tid in heads:
                    last[tid] = row
    if not last:
        return {}
    blockers = {}
    if can_land_only:
        last = {tid: row for tid, row in last.items()
                if not tasks.blocker(tid, heads[tid].partition(" ")[2], ends)}
        if not last:
            return {}
    maps = Path(r.root).parent
    if open_trees is None:
        open_trees = _open_git_trees(maps)
    open_ = {}
    for tid, row in last.items():
        tree = str(row.get("tree") or tasks.task_tree(tid))
        at = run_history.iso_epoch(row.get("t"))
        if at is not None and tree.lower() in open_trees:
            open_[tid] = (row, tree, at)
    if not open_:
        return {}
    if runs is None:
        want = {tree for _, tree, _ in open_.values()} | {launch.get("name") for launch, _, _ in open_.values() if launch.get("name")}
        runs = run_history.runner_runs(r.root, run_history.ALL_RUN_DIRS, names=want)
    busy_set = {k.lower() for k in run_history.busy_trees(r.root, runs=runs)} | {k.lower() for k in (busy or ())}
    if can_land_only:
        open_ = {tid: v for tid, v in open_.items() if v[1].lower() not in busy_set}
        if not open_:
            return {}
    land_at, land_tree = {}, {}
    for row in run_history.jsonl(Path(r.root) / run_history.LANDINGS):
        t = run_history.iso_epoch(row.get("t") or row.get("at"))
        if t is None:
            continue
        for tid in run_history.landing_tasks(row) | {str(x).strip() for x in row.get("left") or [] if str(x).strip()}:
            land_at[tid] = max(land_at.get(tid, -1), t)
        if tk := str(row.get("tree") or "").strip().lower():
            land_tree[tk] = max(land_tree.get(tk, -1), t)
    recs = reports.Box(r.root).since(min(at for _, _, at in open_.values()))
    art = maps / "artifacts" / "trainworld"
    runs_by_tree = {}
    for s in runs:
        if tk := run_history._tree_key(s):
            runs_by_tree.setdefault(tk, []).append(s)
    out = {}
    for tid, (launch, tree, since) in open_.items():
        latest = None
        for rec, built in tasks.task_reports(r, tid, recs, launches=launches):
            rat = run_history.iso_epoch(rec.get("at"))
            if built and rat is not None and rat >= since:
                text = str(rec.get("text") or "")
                if tasks.is_code_written(rec) or tasks.fate_of(text):
                    latest = (rec, rat)
        if not latest:
            continue
        rec, rat = latest
        text = str(rec.get("text") or "")
        code_written = tasks.is_code_written(rec)
        done = tasks.fate_done(text) and not code_written
        if not (done or code_written) or (can_land_only and not done):
            continue
        if max(land_at.get(tid, -1), land_tree.get(tree.lower(), -1)) >= rat:
            continue
        is_busy = tree.lower() in busy_set
        hold = None if can_land_only else blockers.setdefault(tid, tasks.blocker(tid, heads[tid].partition(" ")[2], ends))
        if not hold and not done:
            hold = "awaiting review"
        if not hold and done:
            hold = _review_hold(art, tree, tid, since, rat, maps / ".tw-trees" / tree, runs_by_tree.get(tree.lower(), ()))
        can_land = done and not is_busy and not hold
        if can_land_only and not can_land:
            continue
        out[tid] = {"launch": launch, "tree": tree, "report": rec, "done": done,
                    "busy": is_busy, "hold": hold, "can_land": can_land}
    return out


def ready_to_land(r, ends=None, *, open_trees=None, launches=None, runs=None, busy=None):
    """Open task ids that can land right now, by the single built_unlanded rule."""
    return list(built_unlanded(r, ends, open_trees=open_trees, launches=launches,
                               runs=runs, busy=busy, can_land_only=True))


def agent_target(r, ends=None, *, ready=None, open_trees=None, launches=None, runs=None, busy=None):
    """(target, waiting_count): drops to BACKLOG_TARGET while more than BACKLOG_AT finished tasks can land now."""
    n = len(ready_to_land(r, ends, open_trees=open_trees, launches=launches, runs=runs, busy=busy) if ready is None else ready)
    return (min(tasks.TARGET_AGENTS, tasks.BACKLOG_TARGET) if n > tasks.BACKLOG_AT else tasks.TARGET_AGENTS), n


def start_now(r):
    """running (working agents and resumed builders), target (agent_target), waiting (finished tasks that can land now),
    land (ready task ids when over BACKLOG_AT), free (slots under target), over (board rows and resumed builders that
    leave MAX_AGENTS less room than that), builds (Up next commands, empty while over BACKLOG_AT) and plans."""
    ends = tasks.ends_of(r)
    agents, upnext, others, _ = tasks.start_candidates(r, ends)
    fresh, bnames = fresh_builders(r.root)
    names = {a.get("name") for a in agents if a.get("name")} | bnames
    runs = run_history.runner_runs(r.root, run_history.ALL_RUN_DIRS, names=names)
    working = working_agents(r, agents, runs=runs)
    resumed = resumed_builders(runs, agents, fresh)
    busy = {k for a in working if (k := run_history._tree_key(a))} | {t.lower() for t in resumed}
    ready = ready_to_land(r, ends, busy=busy)
    target, waiting = agent_target(r, ends, ready=ready)
    backlog = waiting > tasks.BACKLOG_AT
    running = len(working) + len(resumed)
    free = target - running
    # brief.py counts every row against MAX_AGENTS, a finished one too.
    slots = max(0, min(free, tasks.MAX_AGENTS - len(agents) - len(resumed)))
    out = dict(running=running, target=target, waiting=waiting, land=ready if backlog else [], free=free,
               over=len(agents) + len(resumed) if free > slots else 0, builds=[], plans=[])
    if not slots:
        return out
    if not backlog:
        found = tasks.startability(r, upnext, apart=True)
        for t in upnext:
            problems, command = found[t]
            if (paths := tasks.to_commit(problems)) is not None:
                out["builds"].append(f"commit {paths}, then: {command}" if paths else command)
        out["builds"] = out["builds"][:slots]
    mine = [t for t in others if not tasks.world_task(ends["heads"][t])]
    out["plans"] = list(itertools.islice(unplanned_tasks(r, ends["heads"], upnext, mine), slots - len(out["builds"])))
    return out
