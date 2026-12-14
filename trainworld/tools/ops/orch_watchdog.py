"""Hourly watchdog for the trainworld orchestrator (T-4582, T-5308; Anita 2026-11-28: "maybe hourly").

    venv\Scripts\pythonw.exe trainworld/tools/ops/orch_watchdog.py [--app] [--place app|terminal] [--dry-run] [--now ISO]
                             [--notes DIR] [--board F] [--projects DIR ...] [--agy-brain DIR] [--reports DIR]
                             [--tw-root DIR] [--state F]

Every run checks each orchestrator role of next_orchestrator.ROLES whose handoff file exists (main: notes/handoff.md;
world: notes/handoff-world.md, T-5955), the same way, one stamp line each; what differs for a world role: only agents
on a world line count for its quiet check, it never gets a Gemini successor, and its state keys start with "world_".

Two hourly runs share the work while next_orchestrator.PLACE is "app" (her 12-08: successors in the Claude app,
overnight stalls matter):
  --app   the Claude app's scheduled task "trainworld orchestrator watchdog". A Claude stall whose successor can run
          on the app's account is its own: it writes the Stalled: line and ends with "take over now: run /takeover
          <args>, ...", and that app session runs the /takeover it names (her 12-09: "everything in app"). One run
          takes over one role; another role stalled at once waits for the next run. Everything else it leaves to the
          Windows task. It files no recurring checks.
  (none)  the Windows scheduled task. It handles Gemini stalls, a successor on the other account (the app's account
          is out of usage, so the app task can't even run), and app stalls too once no --app run has been seen for
          APP_SILENT_H hours (the app closed), starting those in a terminal tab.
With PLACE "terminal" the Windows task does everything, as before. Reads the Orchestrator
line of the handoff file, finds that session's transcript, and starts a successor when the session is stalled:
  Claude orchestrator (next_orchestrator.py):
    (a) its last assistant entry is an API error naming a usage or spend limit -> successor on the OTHER account;
    (b) neither its transcript nor its subagents' transcripts were written for 60 minutes while notes/board-live.json
        lists agents -> try that role's live inbox, then recheck after 90 seconds even if the pipe was absent
        (the app may be resuming). Only unchanged sessions get a successor on the SAME account (PLACE "app":
        the app's account, unless that one is out of usage).
  Antigravity / Gemini orchestrator (gemini-orch; next_gemini_orch.py trainworld):
    (a) its transcript ends in an unanswered/waiting tool call (e.g. hung BypassSandbox modal) for >=15 minutes;
    (b) its transcript was unwritten for >=25 minutes while agents, unread reports, or landings are active.
It skips (stamping why in the state file) when the target Claude account's newest main transcript ends in a limit error
whose reset time has not passed (no parseable time: out for 5 hours), or when it started one within the last 3 hours
(after that, the same session still on the Orchestrator line means that start never took: it starts one more, and
after MAX_STARTS starts for one session it only stamps that it gave up), or when a Previous: line says the session
took over less than 3 hours ago (whoever started it: it may sit quiet waiting on the old session's landings).
On a stall it writes a "Stalled:" line under the Orchestrator line of the handoff file and in handoff-log.md. Every Windows
run (but --dry-run) first files the recurring checks that are due as tasks (tools/recurring.py; its line goes in the
state file as "recurring"). The two runs take turns on %TEMP%\claude-orchestrator\watchdog.json (a lock beside it):
each run's one-line stamp goes there, the Windows run's as "last_run", the app's as "app_last_line", with
"app_last_run" the time of the app's latest run.
Switch off: schtasks /Change /TN "trainworld orchestrator watchdog" /DISABLE  (on again: /ENABLE); the app's task is
paused in the app's Scheduled list.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MAPS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MAPS))
sys.path.insert(0, str(MAPS / "trainworld" / "pipeline"))
sys.path.insert(0, str(MAPS / "trainworld" / "tools"))
sys.path.insert(0, str(MAPS / "trainworld" / "tools" / "ops"))
import claude2  # noqa: E402
import inbox  # noqa: E402
import next_orchestrator  # noqa: E402
from filelock import FileLock  # noqa: E402
import recurring  # noqa: E402
import shared_lock  # noqa: E402
import tasks  # noqa: E402

QUIET_MIN = 60
# The app reads the final verdict within a two-minute shell limit. Writes take seconds and app resume took ~30s.
WAKE_SECONDS = 90
AGY_QUIET_MIN = 25
AGY_TOOL_HANG_MIN = 15
MIN_GAP_H = 3
MAX_STARTS = 2  # starts for one stalled session: the first, and one retry once MIN_GAP_H has passed
APP_SILENT_H = 2  # the Windows task takes over app stalls once the app's hourly run has been missing this long
TAKE_OVER = "take over now"  # the app task's prompt looks for this in the last line
OUT_DEFAULT_H = 5
UTC = dt.timezone.utc
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LIMIT_RE = re.compile(r"(usage|spend) limit|hit your[^.]*limit|reached your[^.]*limit", re.I)
RESET_RE = re.compile(r"resets\s+(?:(\w{3,9})\s+(\d{1,2}),?\s*)?(?:at\s*)?(\d{1,2})(?::(\d\d))?\s*(am|pm)"
                      r"(?:\s*\(([^)]+)\))?", re.I)
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
AGY_WAITING_STATUSES = {"PENDING", "WAITING", "WAITING_FOR_USER", "NEEDS_APPROVAL", "AWAITING_APPROVAL"}
AGY_NON_RESULT_TYPES = {"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE"}
AGY_DETAIL_KEYS = ("CommandLine", "command", "Path", "path", "TargetFile", "AbsolutePath", "Url", "toolSummary")


def say(*a):
    if sys.stdout:
        print(*a)


def parse_ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def last_assistant(path):
    """(timestamp, text, is_error) of the last assistant entry, read from the file's tail."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        for tail in (262144, 4194304, size):
            f.seek(max(0, size - tail))
            lines = f.read().decode("utf-8", "replace").splitlines()
            for ln in reversed(lines):
                if '"type":"assistant"' not in ln:
                    continue
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue  # a cut first line
                if e.get("type") != "assistant" or e.get("isSidechain"):
                    continue
                parts = e.get("message", {}).get("content") or []
                text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text")
                err = bool(e.get("isApiErrorMessage")) or e.get("message", {}).get("model") == "<synthetic>"
                return parse_ts(e["timestamp"]), text, err
            if tail >= size:
                break
    return None


def limit_error(path):
    """(entry time, text) when the transcript's last assistant entry is a usage or spend limit error."""
    la = last_assistant(path)
    if la and la[2] and LIMIT_RE.search(la[1]):
        return la[0], la[1]
    return None


def reset_time(ts, text):
    m = RESET_RE.search(text)
    if m:
        mon, day, hh, mm, ap, tz = m.groups()
        h = int(hh) % 12 + (12 if ap.lower() == "pm" else 0)
        zone = dt.timezone(dt.timedelta(hours=-5))  # her time, unless the message names a zone we can load
        if tz:
            try:
                import zoneinfo
                zone = zoneinfo.ZoneInfo(tz.strip())
            except Exception:
                pass
        base = ts.astimezone(zone)
        try:
            if mon and mon[:3].lower() in MONTHS:
                t = base.replace(month=MONTHS[mon[:3].lower()], day=int(day), hour=h, minute=int(mm or 0),
                                 second=0, microsecond=0)
                if t < base:
                    t = t.replace(year=t.year + 1)
            else:
                t = base.replace(hour=h, minute=int(mm or 0), second=0, microsecond=0)
                if t < base:
                    t += dt.timedelta(days=1)
            return t.astimezone(UTC)
        except ValueError:
            pass
    return ts + dt.timedelta(hours=OUT_DEFAULT_H)


def find_transcript(sid, proj_dirs):
    """(path, account number 1|2|...) of <sid>.jsonl; the account is the config folder's place in claude2.ACCOUNTS."""
    for pd in proj_dirs:
        hit = glob.glob(os.path.join(pd, "*", sid + ".jsonl"))
        if hit:
            cfg = os.path.dirname(pd)
            accts = [os.path.normcase(os.path.abspath(a)) for a in claude2.ACCOUNTS]
            n = os.path.normcase(os.path.abspath(cfg))
            return hit[0], (accts.index(n) + 1 if n in accts else 1)
    return None, None


def newest_main(pd):
    files = glob.glob(os.path.join(pd, "*", "*.jsonl"))
    return max(files, key=os.path.getmtime) if files else None


def account_dir_for(n, proj_dirs):
    want = os.path.normcase(os.path.abspath(claude2.ACCOUNTS[n - 1] if n <= len(claude2.ACCOUNTS) else ""))
    for pd in proj_dirs:
        if os.path.normcase(os.path.abspath(os.path.dirname(pd))) == want:
            return pd
    return None


def newest_write(path):
    sid = Path(path).stem
    files = [path] + glob.glob(os.path.join(os.path.dirname(path), sid, "subagents", "*.jsonl"))
    return dt.datetime.fromtimestamp(max(os.path.getmtime(f) for f in files), UTC)


def find_agy_transcript(sid, brain_dir):
    """Path to Antigravity's transcript.jsonl for <sid>, or None."""
    root = Path(brain_dir)
    direct = root / sid / ".system_generated" / "logs" / "transcript.jsonl"
    if direct.is_file():
        return str(direct)
    if len(sid) >= 8:
        hits = glob.glob(str(root / f"{sid}*" / ".system_generated" / "logs" / "transcript.jsonl"))
        if hits:
            return max(hits, key=os.path.getmtime)
    return None


def _unwrap_arg(val):
    if isinstance(val, str):
        s = val.strip()
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
            try:
                decoded = json.loads(s)
                if isinstance(decoded, str):
                    return decoded
            except ValueError:
                pass
        return s
    return val


def _is_truthy(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().strip('"').lower() in ("true", "1", "yes")
    return bool(val)


def describe_tool_call(tc):
    """One-line summary of an Antigravity tool call or waiting step for the Stalled: line."""
    if not isinstance(tc, dict):
        return "unknown"
    name = tc.get("name") or tc.get("tool") or tc.get("type") or "unknown"
    args = tc.get("args") if "args" in tc else tc.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    src = args if isinstance(args, dict) else tc
    bypass = _is_truthy(src.get("BypassSandbox")) if isinstance(src, dict) else False
    detail = ""
    if isinstance(src, dict):
        for k in AGY_DETAIL_KEYS:
            v = src.get(k)
            if v is not None and str(v).strip():
                detail = " ".join(str(_unwrap_arg(v)).split())
                break
    if len(detail) > 120:
        detail = detail[:117] + "..."
    label = f"{name} (BypassSandbox)" if bypass else str(name)
    return f"{label}: {detail}" if detail else label


def _entry_ts(entry, fallback_path):
    for key in ("created_at", "timestamp", "updated_at"):
        val = entry.get(key)
        if isinstance(val, str) and val:
            try:
                return parse_ts(val)
            except ValueError:
                pass
    return dt.datetime.fromtimestamp(os.path.getmtime(fallback_path), UTC)


def unanswered_tool_call(path):
    """(timestamp, description) when the Antigravity transcript ends in an unanswered/waiting tool call, else None."""
    size = os.path.getsize(path)
    if size == 0:
        return None
    entries = []
    with open(path, "rb") as f:
        for tail in (262144, 4194304, size):
            f.seek(max(0, size - tail))
            lines = f.read().decode("utf-8", "replace").splitlines()
            entries = []
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue  # a cut first line
                if isinstance(e, dict):
                    entries.append(e)
            has_anchor = any((e.get("type") or "").upper() in ("PLANNER_RESPONSE", "USER_INPUT") for e in entries)
            if has_anchor or tail >= size:
                break
    if not entries:
        return None

    planner_idx = None
    for i in range(len(entries) - 1, -1, -1):
        t = (entries[i].get("type") or "").upper()
        if t == "PLANNER_RESPONSE":
            planner_idx = i
            break
        if t == "USER_INPUT":
            break

    if planner_idx is not None:
        planner = entries[planner_idx]
        tcs = planner.get("tool_calls") or []
        if tcs:
            answered = 0
            for e in entries[planner_idx + 1:]:
                t = (e.get("type") or "").upper()
                if t in AGY_NON_RESULT_TYPES:
                    continue
                st = (e.get("status") or "").upper()
                if st in AGY_WAITING_STATUSES:
                    tc = tcs[answered] if answered < len(tcs) else e
                    return _entry_ts(e, path), describe_tool_call(tc)
                answered += 1
            if answered < len(tcs):
                return _entry_ts(planner, path), describe_tool_call(tcs[answered])

    last = entries[-1]
    if (last.get("status") or "").upper() in AGY_WAITING_STATUSES:
        return _entry_ts(last, path), describe_tool_call(last)
    return None


def _read_or_empty(path):
    try:
        return shared_lock.read_json(path)
    except (OSError, ValueError):
        return {}


def agy_active_work(board_path, reports_dir, tw_root):
    """List of active work labels (agents, unread reports, landings/builds) for the Antigravity quiet check."""
    active = []
    board = _read_or_empty(board_path)
    agents = board.get("agents") or []
    if agents:
        active.append(f"{len(agents)} {'agent' if len(agents) == 1 else 'agents'}")
    runs = board.get("runs") or []
    if runs:
        active.append(f"{len(runs)} {'run' if len(runs) == 1 else 'runs'}")
    unread = glob.glob(os.path.join(reports_dir, "r-*.json")) if reports_dir else []
    if unread:
        active.append(f"{len(unread)} unread {'report' if len(unread) == 1 else 'reports'}")
    if tw_root:
        busy = shared_lock.app_busy(tw_root)
        if busy:
            active.append("WASM rebuild" if "WASM" in busy else "landing")
        elif shared_lock.lock_file_live(Path(tw_root) / "data/work/snapbuild.lock"):
            active.append("8800 build")
    return active


def _insert_stalled_line(handoff_path, log_path, hand, match_start, sid, line):
    if f"Stalled: session {sid}," in hand:
        return
    eol = hand.find("\n", match_start)
    if eol == -1:
        updated = hand + "\n" + line + "\n"
    else:
        updated = hand[:eol + 1] + line + "\n" + hand[eol + 1:]
    Path(handoff_path).write_text(updated, encoding="utf-8")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + line + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", action="store_true", help="the Claude app's hourly run (see the top of this file)")
    ap.add_argument("--place", choices=("app", "terminal"), default=next_orchestrator.PLACE,
                    help="where successors start (default: next_orchestrator.PLACE)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--now", help="ISO time to act as (tests)")
    ap.add_argument("--notes", default=str(MAPS / "trainworld/notes"),
                    help="folder of the roles' handoff files (next_orchestrator.ROLES)")
    ap.add_argument("--board", default=str(MAPS / "trainworld/notes/board-live.json"))
    ap.add_argument("--log", default=str(MAPS / "trainworld/notes/handoff-log.md"))
    ap.add_argument("--projects", action="append", help="projects folders (default: every account's)")
    ap.add_argument("--agy-brain", default=str(Path.home() / ".gemini" / "antigravity" / "brain"),
                    help="Antigravity brain folder (default: ~/.gemini/antigravity/brain)")
    ap.add_argument("--reports", default=str(MAPS / "trainworld/notes/agent-reports"),
                    help="unread agent-reports folder")
    ap.add_argument("--tw-root", default=str(MAPS / "trainworld"),
                    help="trainworld root for landing.lock / wasm-rebuild checks")
    ap.add_argument("--state", default=os.path.join(tempfile.gettempdir(), "claude-orchestrator", "watchdog.json"))
    a = ap.parse_args(argv)
    lines = {}
    pending = {}
    lock = FileLock(a.state + ".lock", timeout=600, stale=900)
    with lock:
        _run(a, lines, pending)
    # Let a returning app publish its heartbeat before Windows decides whether to open a terminal.
    if pending and _wait_for_resume(a):
        with lock:
            _run(a, lines, pending, recheck=True)
    # The app task's prompt reads the last line for TAKE_OVER.
    result = sorted(lines.values(), key=lambda ln: TAKE_OVER in ln)
    for ln in result:
        say(ln)
    return "\n".join(result)


def _wait_for_resume(a):
    if a.dry_run:
        return False
    time.sleep(WAKE_SECONDS)
    return True


def account_out(n, proj_dirs, now):
    """When account n's newest main transcript ends in a usage limit that has not reset yet: the reset time."""
    tpd = account_dir_for(n, proj_dirs)
    nm = newest_main(tpd) if tpd else None
    tl = limit_error(nm) if nm else None
    if tl:
        until = reset_time(*tl)
        if until > now:
            return until
    return None


def role_agents(board, role, tw_root):
    """The board's agents this role answers for: all of them, or for a world role those whose task is on a world line
    (a world orchestrator waiting out a long run is not stalled by the trainworld orchestrator's agents)."""
    agents = _read_or_empty(board).get("agents") or []
    if not role.world:
        return agents
    try:
        lines = tasks.read(tasks.Root(tw_root).tasks)[0].split("\n")
    except OSError:
        return []
    heads = {l.split(" ", 2)[1]: l for l in lines if l.startswith("- T-")}
    return [x for x in agents if tasks.world_task(heads.get(x.get("task") or "", ""))]


def handover_since(hand, sid, now):
    """Hours since the Previous: line's hand-over (her local time), when another session handed over to sid less than
    MIN_GAP_H ago: that successor is still starting up, waiting on the old session's landings, so it may sit quiet."""
    m = re.search(r"^Previous:\s+session\s+([^\s,]+).*?handed over (\d{4}-\d\d-\d\d \d\d:\d\d)", hand, re.M)
    if not m or m.group(1) == sid:
        return None
    since = (now - dt.datetime.strptime(m.group(2), "%Y-%m-%d %H:%M").astimezone(UTC)).total_seconds() / 3600
    return since if 0 <= since < MIN_GAP_H else None


def _run(a, lines, pending, recheck=False):
    now = parse_ts(a.now) if a.now else dt.datetime.now(UTC)
    proj_dirs = a.projects or claude2.project_dirs()
    state = _read_or_empty(a.state)

    if a.app:
        state["app_last_run"] = f"{now:%Y-%m-%dT%H:%M:%S}Z"
    elif not recheck:
        try:
            state["recurring"] = "; ".join(recurring.run(tasks.Root(a.tw_root), now, file=not a.dry_run))
        except (Exception, SystemExit) as e:  # a held tasks lock or a bad TASKS.md must not stop the stall check
            state["recurring"] = f"failed: {e}"
        say("recurring:", state["recurring"])

    for role_name, role in next_orchestrator.ROLES.items():
        if recheck and role_name not in pending:
            continue
        path = Path(a.notes) / role.handoff
        if path.exists():
            taken = any(TAKE_OVER in ln for ln in lines.values())
            lines[role_name] = _check(a, role_name, role, path, state, now, proj_dirs, taken, pending)
        elif recheck:
            lines[role_name] = f"{role_name}: skipped, handoff disappeared"


def _wake(a, role_name, state, key, sid, reason, now):
    # Overlapping runs share a successful send, never permission to skip their own grace period.
    wake = state.get(key, {})
    if wake.get("sid") == sid and dt.timedelta() <= now - parse_ts(wake["at"]) < dt.timedelta(seconds=WAKE_SECONDS):
        return "already messaged"
    if a.dry_run:
        return "dry run: would message"
    message = (f"[watchdog, automatic] {reason}. Check your agents and continue orchestration "
               "if you still own this handoff.")
    if not inbox.send(message, tw=a.tw_root, roles=(role_name,), backlog=False):
        return "no live inbox for"
    state[key] = {"sid": sid, "at": now.isoformat()}
    return "messaged"


def _check(a, role_name, role, handoff, state, now, proj_dirs, taken, pending):
    """One role's stall check and start; returns its stamp line. The main role keeps the state file's unprefixed keys
    (a start recorded before roles existed still counts); another role's keys start with its name. `taken`: this app
    run already takes over another role (one session is one successor)."""
    pre, label = ("", "") if role_name == "main" else (f"{role_name}_", f"{role_name}: ")

    def stamp(msg):
        key = pre + ("app_last_line" if a.app else "last_run")
        state[key] = f"{now:%Y-%m-%d %H:%M}Z {label}{msg}"
        if not a.dry_run:
            os.makedirs(os.path.dirname(a.state), exist_ok=True)
            tmp = a.state + ".tmp"
            with open(tmp, "w") as f:
                json.dump(state, f)
            os.replace(tmp, a.state)
        return state[key]

    hand = handoff.read_text(encoding="utf-8")
    m = re.search(r"^Orchestrator:\s+session\s+([^\s,]+)(?:,\s*name\s+([^\s,]+))?(?:,\s*account\s+(\d))?", hand, re.M)
    if not m:
        return stamp("ok: no Orchestrator line")
    sid, name = m.group(1), m.group(2) or "?"
    prior = pending.get(role_name)
    if prior and prior[0] != sid:
        return stamp("ok: orchestrator changed during wakeup")
    eol = hand.find("\n", m.start())
    orch_line = hand[m.start():(eol if eol != -1 else len(hand))]
    # next_gemini_orch.py starts only the main role
    is_gemini = not role.world and ("gemini" in name.lower() or "gemini-orch" in orch_line.lower())

    reason = None
    target = None
    if is_gemini:
        path = find_agy_transcript(sid, a.agy_brain)
        if not path:
            return stamp(f"ok: no antigravity transcript for {sid}")
        hung = unanswered_tool_call(path)
        if hung:
            hung_min = (now - hung[0]).total_seconds() / 60
            if hung_min >= AGY_TOOL_HANG_MIN:
                reason = f"unanswered tool call for {int(hung_min)} minutes: {hung[1]}"
        if not reason:
            quiet = (now - dt.datetime.fromtimestamp(os.path.getmtime(path), UTC)).total_seconds() / 60
            active = agy_active_work(a.board, a.reports, a.tw_root)
            if active and quiet >= AGY_QUIET_MIN:
                reason = f"quiet for {int(quiet)} minutes with {', '.join(active)} active"
    else:
        path, acct = find_transcript(sid, proj_dirs)
        if not path:
            return stamp(f"ok: no transcript for {sid}")
        written = newest_write(path)
        if prior and prior[1] != written:
            return stamp("ok: transcript changed during wakeup")
        le = limit_error(path)
        if le:
            reason, target = f"hit its usage limit on account {acct}", 3 - acct if acct in (1, 2) else 1
        else:
            agents = role_agents(a.board, role, a.tw_root)
            quiet = (now - written).total_seconds() / 60
            if agents and quiet >= QUIET_MIN:
                reason = f"quiet for {int(quiet)} minutes with {len(agents)} agents listed"
                # in the app unless the app's account is out of usage (then its runs can't happen at all)
                app_ok = a.place == "app" and not account_out(next_orchestrator.APP_ACCOUNT, proj_dirs, now)
                target = next_orchestrator.APP_ACCOUNT if app_ok else acct
    if not reason:
        return stamp("ok")

    # Who acts: an app stall (a Claude successor the app's account can run) is the --app run's; the rest, and app
    # stalls while the app's runs have been missing APP_SILENT_H hours, are the Windows task's (terminal tabs).
    app_stall = not is_gemini and a.place == "app" and target == next_orchestrator.APP_ACCOUNT
    if a.app and not app_stall:
        return stamp(f"stalled ({reason}); left to the Windows watchdog")
    if a.app and taken:
        return stamp(f"stalled ({reason}); left to the next app run, this one takes over another role")
    if not a.app and app_stall:
        seen_app = state.get("app_last_run")
        silent_h = (now - parse_ts(seen_app)).total_seconds() / 3600 if seen_app else None
        if silent_h is not None and silent_h < APP_SILENT_H:
            return stamp(f"stalled ({reason}); left to the app watchdog (last ran {silent_h:.1f} h ago)")

    # A successor claims the Orchestrator line within minutes, so the same session still named there MIN_GAP_H after
    # a start means that start never took (a tab that died, an app run that didn't take over): start once more, then
    # leave it to her (MAX_STARTS) rather than open a session every few hours. A successor that has just claimed the
    # line (a recent Previous: line) is still starting, whoever started it.
    same = state.get(pre + "started_for") == sid
    if same and state.get(pre + "started_count", 1) >= MAX_STARTS:
        return stamp(f"stalled ({reason}); gave up after {MAX_STARTS} starts for {sid}, none took over")
    if state.get(pre + "last_start"):
        since = (now - parse_ts(state[pre + "last_start"])).total_seconds() / 3600
        if since < MIN_GAP_H:
            if same:
                return stamp(f"stalled ({reason}); already started a successor for {sid} {since:.1f} h ago")
            return stamp(f"stalled ({reason}); skipped, last start {since:.1f} h ago")
    handed = handover_since(hand, sid, now)
    if handed is not None:
        return stamp(f"stalled ({reason}); skipped, {sid} took over {handed:.1f} h ago (Previous: line)")
    if not is_gemini:
        until = account_out(target, proj_dirs, now)
        if until:
            return stamp(f"stalled ({reason}); skipped, account {target} is out until {until:%Y-%m-%d %H:%M}Z")
        if not le and not prior:
            pending[role_name] = (sid, written)
            status = _wake(a, role_name, state, pre + "wake", sid, reason, now)
            return stamp(f"{status} {sid} ({reason}); recheck in {WAKE_SECONDS} seconds")

    def record_start():
        state[pre + "started_count"] = state.get(pre + "started_count", 1) + 1 if same else 1
        state[pre + "last_start"], state[pre + "started_for"] = f"{now:%Y-%m-%dT%H:%M:%S}Z", sid

    seen = f"{now:%Y-%m-%d %H:%M} UTC"
    line = f"Stalled: session {sid}, name {name}, {reason}, seen {seen} by the watchdog"
    if a.app:
        if a.dry_run:
            say("would write:", line)
            return stamp(f"dry run: stalled ({reason}); would {TAKE_OVER}")
        _insert_stalled_line(handoff, a.log, hand, m.start(), sid, line)
        record_start()
        cmd = f"/takeover {next_orchestrator.takeover_args('trainworld', role_name)}"
        return stamp(f"stalled ({reason}); {TAKE_OVER}: run {cmd}, this app session is the successor for {sid}")
    if is_gemini:
        cmd = [str(MAPS / "venv/Scripts/python.exe"), str(MAPS / "trainworld/tools/ops/next_gemini_orch.py"),
               "trainworld"] + (["--dry-run"] if a.dry_run else [])
    else:
        cmd = [str(MAPS / "venv/Scripts/python.exe"), str(MAPS / "trainworld/tools/ops/next_orchestrator.py"),
               "trainworld", "--role", role_name, "--advisor", "fable", "--account", str(target),
               "--place", "terminal"] + (["--dry-run"] if a.dry_run else [])
    if a.dry_run:
        say("would write:", line)
        say("would run:", " ".join(cmd))
        return stamp(f"dry run: stalled ({reason})")
    _insert_stalled_line(handoff, a.log, hand, m.start(), sid, line)
    r = subprocess.run(cmd, cwd=str(MAPS), capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    if r.returncode:
        return stamp(f"stalled ({reason}); start failed: {(r.stdout + r.stderr).strip()[-200:]}")
    record_start()
    if is_gemini:
        return stamp(f"started a Gemini successor for {sid}")
    return stamp(f"started a successor on account {target} for {sid}")


if __name__ == "__main__":
    main()
