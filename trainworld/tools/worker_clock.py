"""Worker time-limit numbers, phase times, and messages shared by every worker runner (T-6032).

Stdlib only and light: imported by ops/tree_guard.py on every Claude worker tool call.
"""
import time

LIMIT_MIN = 120
WARN_BEFORE_MIN = 20
STOP_AFTER_MIN = 5


def times(start, limit_min=LIMIT_MIN):
    """(warn_at, limit_at, stop_at) in epoch seconds for a session started at `start` with limit `limit_min`.
    The warning never fires before half the run for a short --timeout."""
    warn_min = max(limit_min - WARN_BEFORE_MIN, limit_min / 2.0)
    limit_at = start + limit_min * 60
    return start + warn_min * 60, limit_at, limit_at + STOP_AFTER_MIN * 60


def warning(left_min, limit_epoch, note_path):
    """One plain paragraph telling a worker to reach a safe stopping point before its time limit."""
    mins = max(1, int(round(left_min)))
    at = time.strftime("%H:%M", time.localtime(limit_epoch))
    return (
        f"Time warning: about {mins} minutes are left before the time limit (at {at}). "
        "Finish or back out of the step you are on and start nothing new; leave the tree compiling; "
        f"write your state and what is left in {note_path}; then report. "
        f"At the limit only {note_path} and your report are allowed; {STOP_AFTER_MIN} minutes later the run ends."
    )


def limit_reason(limit_min):
    return f"your time limit of {limit_min} min is up"


def warn_once(env):
    warn_at = float(env.get("TW_WORKER_WARN_AT") or 0)
    deadline = float(env.get("TW_WORKER_DEADLINE") or 0)
    flag = env.get("TW_WORKER_WARNED")
    now = time.time()
    if not (flag and warn_at and warn_at <= now < deadline):
        return None
    try:
        with open(flag, "x", encoding="utf-8") as f:
            f.write(f"{int(now)}\n")
    except FileExistsError:
        return None
    task = env.get("TW_WORKER_TASK") or "T-xxxx"
    return warning((deadline - now) / 60, deadline, f"trainworld/notes/{task}.md")
