"""What can start now, for the board watch's idle and Up next lines: the tasks to launch into free agent slots, and the
tasks whose plan is to write or check."""
import itertools
import os
import re
import time

import reports
import run_history
import tasks

REPORT_SLACK = 60  # seconds a run may still write its log after its report, without counting as working again
RESUMED_WINDOW = 600  # seconds a released builder's guard.log change counts it as still working
BUILDER_DIR = ("claude", "builders")
BUILDER_RUN = re.compile(r"^(.+)-\d{8}-\d{4,6}$")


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


def start_now(r):
    """running (working agents and resumed builders), free (slots under TARGET_AGENTS), over (board rows and resumed
    builders that leave MAX_AGENTS less room than that), builds (the command for each Up next task that can start) and
    plans (tasks to plan for the slots no build fills)."""
    ends = tasks.ends_of(r)
    agents, upnext, others, _ = tasks.start_candidates(r, ends)
    fresh, bnames = fresh_builders(r.root)
    names = {a.get("name") for a in agents if a.get("name")} | bnames
    runs = run_history.runner_runs(r.root, run_history.ALL_RUN_DIRS, names=names)
    resumed = resumed_builders(runs, agents, fresh)
    running = len(working_agents(r, agents, runs=runs)) + len(resumed)
    free = tasks.TARGET_AGENTS - running
    # brief.py counts every row against MAX_AGENTS, a finished one too.
    slots = max(0, min(free, tasks.MAX_AGENTS - len(agents) - len(resumed)))
    out = dict(running=running, free=free, over=len(agents) + len(resumed) if free > slots else 0, builds=[], plans=[])
    if not slots:
        return out
    found = tasks.startability(r, upnext, apart=True)
    for t in upnext:
        problems, command = found[t]
        if (paths := tasks.to_commit(problems)) is not None:
            out["builds"].append(f"commit {paths}, then: {command}" if paths else command)
    out["builds"] = out["builds"][:slots]
    mine = [t for t in others if not tasks.world_task(ends["heads"][t])]
    out["plans"] = list(itertools.islice(unplanned_tasks(r, ends["heads"], upnext, mine), slots - len(out["builds"])))
    return out
