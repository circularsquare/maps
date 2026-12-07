"""Tokens per finished agent (T-4600): one line each in notes/agent-tokens.jsonl, so tasks are sized from what similar
ones used (Anita 2026-11-28: 200-500k tokens per agent context, a note at 400k). Run from the maps root:

  venv\Scripts\python.exe trainworld/tools/agent_tokens.py sync [--all]   add agents of the orchestrating sessions
                                                                          (--all: also ones still running), then backfill
  venv\Scripts\python.exe trainworld/tools/agent_tokens.py backfill [--dry-run] [--task T-n]
                                  fill "changed" on finished claude/gemini runner records that lack it (run_history.py)
  venv\Scripts\python.exe trainworld/tools/agent_tokens.py stats          median and highest per budget row
  venv\Scripts\python.exe trainworld/tools/agent_tokens.py add <transcript or agent id> [--root <dir>]

A record: task, kind (the budget row named in the brief's "Kind:" line; "unknown" for older briefs), model, tokens (the
largest context an agent reached: input + cache + output of one call, the figure the 400k note watches), final
(its last call's), calls, minutes (first to last entry), compacted, agent_id, session, name, at, changed (the source
files it wrote with the file tools; run_history.py counts only runs that have some).
reports.py's SubagentStop hook calls add_from_stop, so the file stays current without a sweep.
--root <dir> reads and writes another copy of trainworld/ (for testing)."""
import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import claude2  # noqa: E402
import claude_audit  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402

USAGE = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
KIND = re.compile(r"^\s*Kind:\s*([^.\n]+)", re.M)
ROWS = ("UI, text, CSS", "App logic", "Edit speed", "Trip figures, sim", "Loading, memory", "Tooling")


def kind_of(prompt):
    """The budget row a brief names in its "Kind:" line (brief.py writes the row's name; "tooling" for no game runs)."""
    for m in KIND.finditer(prompt):
        k = m.group(1).strip().lower()
        for row in ROWS:
            if k.startswith(row.lower()):
                return row
    return "unknown"
IDLE_MINUTES = 10          # an unreported agent whose transcript is this old counts as finished


def file_path(root):
    return os.path.join(root, "notes", "agent-tokens.jsonl")


def measure(path):
    """(record fields from the transcript, or None if it holds no model call)."""
    es = reports.entries(path)
    ctx, models, stamps = [], {}, []
    seen = set()
    for e in es:
        ts = e.get("timestamp")
        if ts:
            stamps.append(ts)
        msg = e.get("message") if e.get("type") == "assistant" else None
        u = (msg or {}).get("usage")
        if not isinstance(u, dict):
            continue
        key = msg.get("id") or e.get("uuid")
        total = sum(u.get(k) or 0 for k in USAGE)
        if not total:
            continue                             # an entry the harness wrote without a model call
        if key in seen:
            ctx[-1] = total                      # the same reply written again with its final usage
            continue
        seen.add(key)
        ctx.append(total)
        models[msg.get("model", "?")] = models.get(msg.get("model", "?"), 0) + 1
    if not ctx:
        return None
    t0, t1 = reports.parse_t(stamps[0]), reports.parse_t(stamps[-1])
    minutes = round((t1 - t0).total_seconds() / 60, 1) if t0 and t1 else None
    drops = sum(1 for a, b in zip(ctx, ctx[1:]) if b < a * 0.6 and a > 50_000)
    return {"model": max(models, key=models.get), "tokens": max(ctx), "final": ctx[-1], "calls": len(ctx),
            "minutes": minutes, "compacted": drops > 0, "start": stamps[0], "at": stamps[-1]}, es


def written_paths(es):
    """Paths of the file-tool writes that went through."""
    calls, failed = {}, set()
    for e in es:
        content = (e.get("message") or {}).get("content")
        for b in content if isinstance(content, list) else []:
            if b.get("type") == "tool_use" and b.get("name") in ("Edit", "MultiEdit", "Write", "NotebookEdit"):
                inp = b.get("input") or {}
                calls[b.get("id")] = inp.get("file_path") or inp.get("notebook_path")
            elif b.get("type") == "tool_result" and b.get("is_error"):
                failed.add(b.get("tool_use_id"))
    return [p for i, p in calls.items() if p and i not in failed]


def task_line(root, tid):
    """The {L:slug} of a task, from TASKS.md or the archive; '' if not found."""
    for name in ("TASKS.md", "ARCHIVE.md"):
        try:
            with open(os.path.join(root, name), encoding="utf-8", errors="replace") as f:
                for l in f:
                    if l.startswith(f"- {tid} ") or l.startswith(f"- {tid}\t"):
                        m = re.search(r"\{L:([\w-]+)\}", l)
                        if m:
                            return m.group(1)
        except OSError:
            pass
    return ""


def make(root, path, session=None):
    """The record for one agent transcript, or None (an agent's helper, or no model call)."""
    meta = reports.meta_for(path)
    if int(meta.get("spawnDepth") or 1) > 1:
        return None
    got = measure(path)
    if not got:
        return None
    m, es = got
    first = reports.first_prompt_text(es)
    desc = meta.get("description", "")
    task = (reports.TASK.search(desc) or reports.TASK.search(first[:400]) or [None])[0]
    name = reports.AGENT_NAME.search(first[:2000])
    box = reports.Box(root)
    agent_id = os.path.basename(path)[6:-6]
    if not session:
        session = os.path.basename(os.path.dirname(os.path.dirname(path)))
    return {"task": task, "kind": kind_of(first), "line": task_line(root, task) if task else "",
            "model": meta.get("model") or m["model"], "tokens": m["tokens"], "final": m["final"], "calls": m["calls"],
            "minutes": m["minutes"], "compacted": m["compacted"], "agent_id": agent_id, "session": session,
            "name": (name.group(1) if name else None) or box.board_name(task) or desc[:40], "start": m["start"],
            "at": m["at"], "size": os.path.getsize(path),
            "changed": run_history.edited_sources(root, written_paths(es))}


def load(root):
    out = {}
    try:
        with open(file_path(root), encoding="utf-8") as f:
            for l in f:
                try:
                    r = json.loads(l)
                    out[r["agent_id"]] = r
                except (ValueError, KeyError):
                    pass
    except OSError:
        pass
    return out


def save(root, recs):
    rows = sorted(recs.values(), key=lambda r: r.get("start") or "")
    os.makedirs(os.path.dirname(file_path(root)), exist_ok=True)
    tmp = file_path(root) + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, file_path(root))


def upsert(root, rec):
    recs = load(root)
    recs[rec["agent_id"]] = rec
    save(root, recs)


def add_from_stop(box, data):
    """SubagentStop: keep this agent's record when the session orchestrates trainworld and the agent is top-level."""
    sid = data.get("session_id") or ""
    path = data.get("agent_transcript_path") or ""
    if not sid or not path or not box.accepts(sid):
        return None
    rec = make(box.root, path, sid)
    if rec:
        upsert(box.root, rec)
    return rec


def sync(root, everything=False):
    import time
    box = reports.Box(root)
    recs, new = load(root), 0
    for sid in box.registered():
        for path in [p for d in claude2.project_dirs() for p in glob.glob(os.path.join(d, "*", sid, "subagents", "agent-*.jsonl"))]:
            aid = os.path.basename(path)[6:-6]
            if not everything and time.time() - os.path.getmtime(path) < IDLE_MINUTES * 60:
                continue
            if aid in recs and recs[aid].get("size") == os.path.getsize(path) and "changed" in recs[aid]:
                continue
            rec = make(root, path, sid)
            if rec and recs.get(aid) != rec:
                new += aid not in recs
                recs[aid] = rec
    save(root, recs)
    return len(recs), new


GEMINI_WRITES = ("write_file", "write_to_file", "edit_file", "replace_file_content", "multi_replace_file_content")
# Only claims about the whole run: "changed nothing" or "no sim files were edited" are often about something narrower.
NO_CHANGE = re.compile(r"\bno (?:code(?: files)?|files) (?:were |was )?(?:changed|modified|edited)\b"
                       r"|\b0 files changed in its tree\b", re.I)


def runner_writes(run):
    """Paths a runner's own log shows it wrote, or None when no log of it is left."""
    steps = os.path.join(run["dir"], "steps.txt")
    if os.path.isfile(steps):
        with open(steps, encoding="utf-8", errors="replace") as f:
            rows = [l.rstrip().split(" ", 2) for l in f]
        return [r[2] for r in rows if len(r) == 3 and r[0] == "DONE" and r[1] in GEMINI_WRITES]
    sid = run.get("session_id")
    logs = [p for d in claude2.project_dirs() for p in glob.glob(os.path.join(d, "*", sid + ".jsonl"))] if sid else []
    if not logs:
        return None
    logs += [p for log in logs for p in glob.glob(os.path.join(log[:-6], "subagents", "agent-*.jsonl"))]
    return [p for log in logs for p in written_paths(reports.entries(log))]


def committed_sources(root, commit):
    """The source files a commit changed, or None when git can't say."""
    try:
        r = subprocess.run(["git", "-C", root, "show", "--no-renames", "--name-only", "--pretty=format:", commit, "--"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                           creationflags=claude_audit.CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    return None if r.returncode else [p for p in r.stdout.splitlines() if p and run_history.is_source(p)]


def landing_of(run, src):
    """(the landing that took this run's tree, whether no other run worked there since the one before), or (None, False)."""
    tree, t0 = str(run.get("tree") or "").lower(), run_history.local_epoch(run.get("started"))
    if not tree or t0 is None:
        return None, False
    t1 = run_history.local_epoch(run.get("ended")) or t0
    lands = sorted((run_history.iso_epoch(x.get("t")) or 0, i, x) for i, x in enumerate(src["landings"])
                   if str(x.get("tree") or "").lower() == tree)
    land = next(((t, x) for t, _, x in lands if t >= t1), None)
    if not land:
        return None, False
    after = max((t for t, _, _ in lands if t < t0), default=0)
    starts = [run_history.local_epoch(r.get("started")) for r in src["runners"]
              if r["dir"] != run["dir"] and str(r.get("tree") or "").lower() == tree]
    starts += [run_history.iso_epoch(r.get("start")) for r in src["tokens"]
               if str(r.get("name") or "").split(":")[0].strip().lower() == tree]
    return land[1], not any(t is not None and after < t <= land[0] for t in starts)


def evidence(root, run, src):
    """(source files the run changed, where that was read), or None when nothing says either way: it stays counted."""
    writes = runner_writes(run)
    edited = None if writes is None else run_history.edited_sources(root, writes)
    if edited:
        return edited, "transcript"
    land, alone = landing_of(run, src)
    landed = committed_sources(root, land["commit"]) if land and land.get("commit") else None
    if landed and alone:                 # shell edits leave no file-tool call
        return landed, "landing " + land["commit"]
    if edited is not None:
        return [], "transcript"
    if landed == []:
        return [], "landing " + land["commit"]
    try:
        with open(os.path.join(run["dir"], "report.md"), encoding="utf-8", errors="replace") as f:
            said = NO_CHANGE.search(f.read())
    except OSError:
        return None
    return ([], "report") if said else None


def backfill(root, dry=False):
    """Give finished runner records that lack "changed" the answer their evidence supports, naming it in "changed_from".
    Returns (the sources as they now read, [records filled], [records left without evidence])."""
    src = run_history.sources(root)
    filled, unknown = [], []
    for run in src["runners"]:
        if run.get("changed") is not None or run.get("status") == "running":
            continue
        got = evidence(root, run, src)
        if not got:
            unknown.append(run)
            continue
        run["changed"], run["changed_from"] = got
        filled.append(run)
        if dry:
            continue
        path = os.path.join(run["dir"], "state.json")
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        state["changed"], state["changed_from"] = got
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(state, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)
    return src, filled, unknown


def print_backfill(root, dry=False, task=None):
    before = run_history.history(root, [task]) if task else None
    src, filled, unknown = backfill(root, dry)
    by = {}
    for r in filled:
        key = r["changed_from"].split()[0], "changed" if r["changed"] else "no change"
        by[key] = by.get(key, 0) + 1
    print(f"{'would fill' if dry else 'filled'} {len(filled)} runner records, {len(unknown)} without evidence"
          + "".join(f"\n  {s}, {what}: {n}" for (s, what), n in sorted(by.items())))
    if not task:
        return
    for r in src["runners"] + src["tokens"]:
        if r.get("task") == task:
            print(f"  {r.get('run') or r.get('name')}: {r.get('readonly') or r.get('status') or 'in-session'}, "
                  f"changed {len(r['changed']) if r.get('changed') is not None else '?'} ({r.get('changed_from', 'recorded')})")
    after = run_history.history(root, [task], src=src)
    print(f"{task}: runs {before['runs']} -> {after['runs']}, hours {before['hours']} -> {after['hours']}")


def groups(recs):
    by = {}
    for r in recs:
        by.setdefault(r["kind"], []).append(r["tokens"])
    return by


def mins(kind, recs):
    m = [r["minutes"] for r in recs if r["kind"] == kind and r.get("minutes") is not None]
    return int(statistics.median(m)) if m else "?"


def stats(root):
    recs = list(load(root).values())
    for kind, v in sorted(groups(recs).items(), key=lambda kv: -len(kv[1])):
        print(f"{kind:28} n={len(v):3}  median {int(statistics.median(v)) // 1000}k  highest {max(v) // 1000}k  "
              f"past 500k: {sum(x > 500_000 for x in v)}  median minutes {mins(kind, recs)}")
    print(f"{len(recs)} agents, median {int(statistics.median(r['tokens'] for r in recs)) // 1000}k" if recs else "no records")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync")
    s.add_argument("--all", action="store_true")
    sub.add_parser("stats")
    b = sub.add_parser("backfill")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--task")
    a = sub.add_parser("add")
    a.add_argument("transcript")
    ns = ap.parse_args()
    if ns.cmd == "sync":
        n, new = sync(ns.root, ns.all)
        print(f"{n} records, {new} new")
        print_backfill(ns.root)
    elif ns.cmd == "backfill":
        print_backfill(ns.root, ns.dry_run, ns.task)
    elif ns.cmd == "stats":
        stats(ns.root)
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "checks"))
        import token_usage
        path = token_usage.find(ns.transcript)
        rec = make(ns.root, path)
        if not rec:
            sys.exit("no record: an agent's helper, or no model call")
        upsert(ns.root, rec)
        print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
