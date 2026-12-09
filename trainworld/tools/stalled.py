"""What Anita asked for that failed or has waited over a day, in her words, so the orchestrator puts it to her (T-5709).
handoff.py status (both modes) prints these lines; board/watch.py prints a "stalled:" line when an ask first shows.

    venv\Scripts\python.exe trainworld/tools/stalled.py      the same lines on their own

Her ask reaches a rebuild-queue job (notes/rebuildq.json) by the job's own "asked": {"on": "YYYY-MM-DD", "words": "..."},
or, without one, by its task's Context in TASKS.md when that quotes her ("Your 12-07: ...", "You, 11-24: ..."). The
field comes first because a job outlives its task: T-4659 was archived the day its Spain job was queued. Jobs with the
same ask are one item. An ask is stalled while a job of it is not done and a try of that job failed (its logs in
artifacts/trainworld/rebuildq/ end in a non-zero exit, or in none once it no longer runs) or she asked over STALL_H hours
ago. A job waiting only behind another job of the same ask is left out: that job carries the reason.

The watch also prints a "queue:" line for the queue's own failures, whoever asked (queue_lines, T-5708).
"""
import datetime
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rebuildq  # noqa: E402
import tasks  # noqa: E402

STALL_H = 24
STOP_H = 2   # a STOP file this old: the queue stopped and nothing restarted it
LOG_RE = r"^{}-(\d{{8}}-\d{{6}})\.log$"
CONTEXT_RE = re.compile(r"^  - Context: You(?:r)?\b[^:\d]{0,30}?(?:(\d{4})-)?(\d\d)-(\d\d)\b[^:]*:\s*(.+)$")
EXIT_RE = re.compile(r" exit (-?\d+)\s*$")


def ask_of(job, task_lines, today):
    """(date, her words) for a job, or None when nothing links it to something she asked."""
    a = job.get("asked")
    if isinstance(a, dict) and a.get("on") and a.get("words"):
        return datetime.date.fromisoformat(a["on"]), a["words"]
    for i in tasks.find_head(task_lines, job.get("task") or "-"):
        for line in task_lines[i + 1:tasks.block_end(task_lines, i)]:
            m = CONTEXT_RE.match(line)
            if m:
                year, month, day = int(m.group(1) or today.year), int(m.group(2)), int(m.group(3))
                on = datetime.date(year, month, day)
                if on > today and not m.group(1):   # "Your 12-30" read in January
                    on = on.replace(year=year - 1)
                return on, m.group(4)
    return None


def tries(jid):
    """[(start, exit code or None, log path)] of every run of the job, oldest first."""
    pat = re.compile(LOG_RE.format(re.escape(jid)))
    out = []
    for p in sorted(rebuildq.LOGS.glob(f"{jid}-*.log")) if rebuildq.LOGS.exists() else []:
        m = pat.match(p.name)
        if not m:
            continue
        rc = None
        with open(p, "rb") as f:
            f.seek(max(0, os.path.getsize(p) - 4000))   # the exit line comes before rebuildq's END record
            for line in f.read().decode("utf-8", "replace").splitlines():
                e = EXIT_RE.search(line)
                if e:
                    rc = int(e.group(1))
        out.append((datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S"), rc, p))
    return out


def plain_reason(path):
    """The line of a failed try's log that says why, shortened: a parked row, a problem world_run named, a refusal, a
    server that did not start, an exception; else the last line before the exit."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f if l.strip()]
    except OSError:
        return "its log is gone"
    tests = (lambda l: ": PARKED: " in l, lambda l: ": FAILED (" in l, lambda l: l.startswith("problem: "),
             lambda l: "refused" in l, lambda l: "did not start" in l, lambda l: re.match(r"\w*(Error|Exception)\b", l))
    body = [l for l in lines if not EXIT_RE.search(l) and rebuildq.END not in l]
    hit = next((l for t in tests for l in body if t(l)), body[-1] if body else "no output")
    hit = re.sub(r"\([^()]{30,}\)", "(...)", hit.replace(": PARKED: ", " parked: ").replace(": FAILED (", " failed ("))
    return hit[:140]


def short(t):
    return t.strftime("%m-%d %H:%M")


def job_reason(job, status, why, rows, by_id, runner):
    """Why a job of hers is not done, in words: its state, then its failed tries."""
    runs = tries(job["id"])
    failed = [r for r in runs if r[1] not in (0, None) or (r[1] is None and not (status == "running" and r is runs[-1]))]
    if status == "running":
        started = by_id[job["id"]][3].get("started")
        text = f"running for {rebuildq.age(started) if started else '?'}, try {len(runs)}"
    elif status == "failed":
        if not failed:
            return f"failed: {why}", True
        last = failed[-1]
        return (f"failed {len(failed)} of {len(runs)} tries since {short(runs[0][0])}; last ({short(last[0])}): "
                f"{plain_reason(last[2])}"), True
    elif status == "waits":
        text = f"held: {why}"
    elif status == "blocked" and why.startswith("after "):
        other = by_id.get(why[len("after "):])
        text = (f"waiting behind \"{other[0]['what'][:70]}\", which is {other[1]}"
                + (f" ({other[2][:70]})" if other[2] and other[1] != "running" else "")) if other else f"waiting: {why}"
    elif status == "blocked":
        text = f"waiting: {why}"
    else:
        top = rebuildq.top_ready(rows)
        if top is not job:
            text = f"queued behind \"{top['what'][:70]}\""
        else:
            gate = rebuildq.why_not(job, rows)
            text = f"next in the queue, waits: {gate}" if gate else "next in the queue, starts at the runner's next tick"
    if status not in ("running", "waits") and not runner:
        text += "; the queue runner is not running"
    if failed:
        last = failed[-1]
        text += f"; {len(failed)} earlier tr{'y' if len(failed) == 1 else 'ies'} failed, last ({short(last[0])}): {plain_reason(last[2])}"
    return text, bool(failed)


def items(now=None):
    """Stalled asks, oldest first: {"on", "words", "waited_d", "jobs": [(what, reason)]}."""
    now = now or rebuildq.now()
    rows, st = rebuildq.snapshot()
    by_id = {j["id"]: (j, s, w, st["jobs"].get(j["id"]) or {}) for j, s, w in rows}
    try:
        with open(rebuildq.TW / "TASKS.md", encoding="utf-8") as f:
            task_lines = f.read().split("\n")
    except OSError:
        task_lines = []
    runner = rebuildq.shared_lock.is_held("rebuildq-runner", root=rebuildq.TW)
    asks = {}
    for j, s, w in rows:
        if s == "done":
            continue
        ask = ask_of(j, task_lines, now.date())
        if ask is None:
            continue
        after = w[len("after "):] if s == "blocked" and w.startswith("after ") else None
        if after in by_id and ask_of(by_id[after][0], task_lines, now.date()) == ask:
            continue
        text, failed = job_reason(j, s, w, rows, by_id, runner)
        a = asks.setdefault(ask, {"on": ask[0].isoformat(), "words": ask[1], "waited_d": (now.date() - ask[0]).days,
                                  "jobs": [], "failed": False})
        a["jobs"].append((j["what"], text))
        a["failed"] |= failed or s == "failed"
    return [a for a in sorted(asks.values(), key=lambda a: a["on"])
            if a["failed"] or a["waited_d"] * 24 >= STALL_H]


def key(a):
    return f"{a['on']} {a['words'][:80]}"


def head(a):
    waited = "today" if a["waited_d"] == 0 else f"{a['waited_d']} d ago"
    return f"her {a['on'][5:]} ({waited}): \"{a['words'][:110]}\""


def lines(cap=None):
    """The status section: per ask, her words with the date and wait, then each job and why it isn't done."""
    try:
        found = items()
    except (OSError, ValueError) as e:
        return [f"  unknown ({type(e).__name__}: {e})"]
    out = []
    for a in found[:cap]:
        out.append("  " + head(a))
        out += [f"    {what if len(what) <= 80 else what[:77] + '...'}: {why}" for what, why in a["jobs"]]
    if cap and len(found) > cap:
        out.append(f"  {len(found) - cap} more (handoff.py status)")
    return out or ["  none"]


def tell_new(found, told):
    """found's lines whose keys told lacks; told becomes found's keys, so a line gone and back is told again."""
    out = [line for k, line in found.items() if k not in told]
    told.intersection_update(found)
    told.update(found)
    return out


def watch_lines(told):
    """A "stalled:" line for each ask that has just become stalled; told (keys already printed, kept on disk by the
    watch) is updated, and an ask that is done or moving again leaves it."""
    try:
        found = {key(a): a for a in items()}
    except (OSError, ValueError):
        return []
    return tell_new({k: f"stalled: {head(a)}; {a['jobs'][0][1][:200]}; put it to her in her words (handoff.py status)"
                     for k, a in found.items()}, told)


def end_reason(rec):
    """Why a queue job ended badly: a run fault's own line, else the line of its log that says why."""
    return rec.get("why") if rec.get("status") == "faulted" or not rec.get("log") else plain_reason(rec["log"])


def queue_lines(told, now=None):
    """A "queue:" line, once each (told as watch_lines), for the rebuild queue's own failures: a job that ended failed or
    faulted in the last STALL_H hours, the last 3 ended jobs failing alike, ready jobs with no runner, and a STOP file
    over STOP_H hours old. The orchestrator tells Anita."""
    now = now or rebuildq.now()
    try:
        rows, st = rebuildq.snapshot()
        stop = rebuildq.STOP.stat().st_mtime if rebuildq.STOP.exists() else None
        runner = rebuildq.shared_lock.is_held("rebuildq-runner", root=rebuildq.TW)
    except (OSError, ValueError):
        return []
    what = {j["id"]: j["what"] for j, _, _ in rows}
    ended = sorted((r["ended"], jid, r) for jid, r in st["jobs"].items() if r.get("ended"))
    bad = [(t, jid, r) for t, jid, r in ended if r.get("status") in ("failed", "faulted")]
    found = {f"end {jid} {t}": f"queue: \"{what.get(jid, jid)[:90]}\" {r['status']}: {end_reason(r)}"
                               + (f"; it was retried because: {r['again'][:160]}" if r.get("again") else "")
             for t, jid, r in bad if now - datetime.datetime.fromisoformat(t) < datetime.timedelta(hours=STALL_H)}
    alike = {re.sub(r"\d+", "#", (end_reason(r) or "").replace(jid, "<id>")) for _, jid, r in ended[-3:]}
    if len(bad) >= 3 and bad[-3:] == ended[-3:] and len(alike) == 1:
        found[f"alike {ended[-1][0]}"] = f"queue: the last 3 jobs failed alike ({end_reason(ended[-1][2])}): one cause to fix"
    if stop is None and not runner and any(s == "ready" for _, s, _ in rows):
        found["no runner"] = "queue: jobs are ready and no runner is running (rebuildq.py run)"
    if stop is not None and now.timestamp() - stop > STOP_H * 3600:
        found[f"stop {stop:.0f}"] = (f"queue: stopped {(now.timestamp() - stop) / 3600:.0f} h ago: "
                                     f"{rebuildq.STOP.read_text(encoding='utf-8', errors='replace').strip()[:200]}")
    return tell_new(found, told)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(lines()))