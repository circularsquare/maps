"""Hooks for orchestrator continuity: the live handoff file each project keeps in notes/handoff.md.

    session-start  prints this session's id and where each project's handoff stands
    stop           blocks only when a board agent has gone quiet (_quiet_block, T-4670) for the session on trainworld's
                   handoff Orchestrator line; then, once at 200k, a look at what filled the context; then once per 100k tokens
                   past 500k that it is time for a fresh session. Neither note is printed at Stop (a Stop note makes the
                   session reply again, and that reply buries its last message to Anita): it is held in the state dir and
                   given at the next PostToolUse or UserPromptSubmit (T-4563)
    prompt         (UserPromptSubmit) gives a held note, if any
    agent-guard    stops a handed-over orchestrator from starting new agents
    reply-nudge    (PostToolUse) once per message: if her latest message has gone REPLY_AFTER seconds
                   with no reply text from this orchestrator, add a reminder to the tool result;
                   also the agent floor and Up next nag (floor_nag, once per FLOOR_NAG_GAP; T-4667, her 12-07: it was a Stop block that hid her answers), the intake reminder and the read-code reminder (post is the same command), and a
                   subagent's one note when its context passes 400k (T-4600)
    code-guard     (PreToolUse on edits and shell) refuses an orchestrator's edits to code under
                   app/, sim/, pipeline/, checks/ of trainworld and isochrone: brief an agent instead.
                   Anything else (notes, docs, tasks, tools) stays open. Subagents are never affected
                   (they share the orchestrator's session_id but their payloads carry agent_id).
                   Fails open on any internal error.

The skills that use this are .claude/skills/takeover and .claude/skills/handoff.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

MAPS = Path(os.path.abspath(__file__)).parents[2]
CYCLE_AT = 500_000   # Anita 2026-11-17: orchestrators start their successor at ~500k (was 400k)
EARLY_AT = 200_000   # Anita 2026-11-27: one early look at what fills the context, long before cycling
BAND = 100_000
STATE_DIR = Path(os.environ.get("TEMP", MAPS / ".claude")) / "claude-orchestrator"


def handoffs():
    """(project, path, orchestrator line, previous line, updated line) for each notes/handoff.md,
    in maps/ and in the projects beside it (transituniversalis lives outside maps)."""
    out = []
    for path in sorted(MAPS.glob("*/notes/handoff.md")) + sorted(MAPS.parent.glob("*/notes/handoff.md")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = {}
        for key in ("Orchestrator", "Previous", "Updated"):
            m = re.search(rf"^{key}:\s*(.*)$", text, re.M)
            lines[key] = m.group(1).strip() if m else ""
        out.append((path.parent.parent.name, path, lines["Orchestrator"], lines["Previous"], lines["Updated"]))
    return out


def account_note():
    """", account 2, ~/.claude-2" from CLAUDE_CONFIG_DIR (unset is account 1); empty on any error."""
    try:
        env = os.environ.get("CLAUDE_CONFIG_DIR")
        if not env:
            return ", account 1, ~/.claude"
        norm = lambda p: os.path.normcase(os.path.abspath(os.path.expanduser(p)))
        if norm(env) == norm("~/.claude-2"):
            return ", account 2, ~/.claude-2"
        if norm(env) == norm("~/.claude"):
            return ", account 1, ~/.claude"
        return f", config {env}"
    except Exception:
        return ""


def session_start(data):
    sid = data.get("session_id", "")
    msg = [f"Session id: {sid}{account_note()}."]
    found = handoffs()
    if found:
        parts = []
        for project, _, orch, _, updated in found:
            who = "this session" if sid and sid in orch else (orch.split(",")[0] or "nobody")
            parts.append(f"{project} (orchestrator {who}; updated {updated or '?'})")
        msg.append("Orchestrator handoffs in <project>/notes/handoff.md: " + "; ".join(parts)
                   + ". To start orchestrating one: /takeover <project>.")
    if data.get("source") == "compact":
        mine = [p for p, _, orch, _, _ in found if sid and sid in orch]
        if mine:
            msg.append(f"This session was just compacted. Re-read {mine[0]}/notes/handoff.md before acting: "
                       "it is more reliable than the summary.")
    print(" ".join(msg))


_USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def usage_tokens(u):
    """Context size of one model reply from its usage block. The top-level fields are summed over every iteration
    of the reply, so a reply that called the advisor counts its prompt twice (before and after the call) plus the
    advisor's own read of the whole conversation: 414k shown at a real 208k (T-4912). The context is the last
    plain "message" iteration's input and output; replies without iterations use the top-level fields."""
    its = [i for i in (u.get("iterations") or []) if isinstance(i, dict) and i.get("type", "message") == "message"]
    if its:
        u = its[-1]
    return sum(u.get(k) or 0 for k in _USAGE_KEYS)


def context_tokens(transcript):
    """Context size of the latest main-thread reply, read from the end of the transcript."""
    try:
        with open(transcript, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 2_000_000))
            tail = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    for line in reversed(tail):
        if '"usage"' not in line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("isSidechain") or entry.get("type") != "assistant":
            continue
        u = (entry.get("message") or {}).get("usage") or {}
        return usage_tokens(u)
    return 0


def hold(data, text, replace=False):
    """Keep a Stop-time note for the session's next tool result or prompt. A later cycling note replaces a held one."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / f"{data.get('session_id', 'unknown')}.pending.json"
    try:
        notes = [] if replace else json.loads(path.read_text())
    except (OSError, ValueError):
        notes = []
    notes.append(text)
    path.write_text(json.dumps(notes))


def take_held(data):
    """The held notes as one text (and forget them), or None. Never for a subagent's call."""
    if data.get("agent_id"):
        return None
    path = STATE_DIR / f"{data.get('session_id', 'unknown')}.pending.json"
    try:
        notes = json.loads(path.read_text())
        path.unlink()
    except (OSError, ValueError):
        return None
    return " ".join(n for n in notes if isinstance(n, str)) or None


def prompt(data):
    """UserPromptSubmit: the held Stop notes."""
    text = take_held(data)
    if text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}))


def early(data, tokens):
    """Once a session, at EARLY_AT: how fast the context filled, and where an orchestrator's usually goes."""
    state = STATE_DIR / f"{data.get('session_id', 'unknown')}-early.txt"
    if state.exists():
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text("1")
    try:
        mins = int((time.time() - os.path.getctime(data.get("transcript_path", ""))) // 60)
        age = f" after {mins} min"
    except (OSError, ValueError, TypeError):
        age = ""
    hold(data, f"Context is at {tokens // 1000}k tokens{age}. If this session orchestrates, look at what filled it: "
        "docs/orchestrator.md \"Your own context\" (verdict lines only, short briefs, no investigating, "
        "bookkeeping once a round, short messages).")


FLOOR_PROJECT = "trainworld"   # the project whose board and Up next the floor reads
FLOOR_NAG_GAP = 600           # seconds between two floor / Up next nags per session (her 12-07: nags at PostToolUse, not Stop)
FLOOR_CHECK_GAP = 60          # seconds between two looks at the board for it
QUIET_BUDGET = 6              # seconds the quiet check may take (a quiet agent costs a git call); the Stop hook times out at 10


def _floor_tasks():
    sys.path.insert(0, str(MAPS / FLOOR_PROJECT / "tools"))
    import tasks
    return tasks, tasks.Root(str(MAPS / FLOOR_PROJECT))


def _quiet_block(tasks, r, sid, agents):
    """The block JSON naming board agents that went quiet (tasks.quiet_minutes over tasks.STALE_MIN) since the last
    block, else None. Each agent is named once per quiet spell (T-4670): the names told are kept in <sid>.quiet.json and
    drop out when the agent is active again or off the board. That bounds it, so it needs no 3-block guard: an agent
    that is alive but slow (a long run touches no file) is not nagged about."""
    path = STATE_DIR / f"{sid}.quiet.json"
    try:
        told = set(json.loads(path.read_text()))
    except (OSError, ValueError):
        told = set()
    board = r.board()
    start = time.time()
    quiet, unchecked = {}, set()
    for ag in agents:
        if time.time() - start > QUIET_BUDGET:
            unchecked.add(ag["name"])
            continue
        m = tasks.quiet_minutes(r, ag, board)
        if m is not None and m > tasks.STALE_MIN:
            quiet[ag["name"]] = (ag, int(m))
    new = [n for n in quiet if n not in told]
    keep = set(quiet) | (told & unchecked)
    if keep != told:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(keep)))
    if not new:
        return None
    which = "; ".join(f"{n} ({quiet[n][0].get('task') or 'no task'}, tree {quiet[n][0].get('tree') or n}) {quiet[n][1]} min" for n in new)
    return {"decision": "block", "reason": (
        f"Board agents gone quiet (no file changed in the tree and no transcript written for over {tasks.STALE_MIN} min): {which}. "
        "Check each one now: read the tail of its output file. If it is alive and working, carry on. If it has finished, "
        "tasks.py release <name>. If it died, tasks.py release <name>, then start a fresh agent on its tree "
        "(tasks.py launch <new name> --task <id> --tree <tree>, brief it to carry on from notes/<id>.md and the tree's "
        "changes).")}


def floor_condition(tasks, r, agents, upnext, others, titles):
    """The one place the floor is judged (T-4667, her 11-28): (signature, nag text) when
      - unless a tasks.py allow-fewer reason stands (MIN_AGENTS up to MAX_AGENTS-1, never below MIN_AGENTS): fewer than TARGET_AGENTS board agents:
        start the top of Up next, or fill it; or more than SPARE_CORES cores free under MAX_AGENTS: start the top one;
      - else Up next holds fewer than UPNEXT_MIN startable tasks (unless a tasks.py upnext short reason stands):
        unblock or refill it.
    else None. A cores.py that can't be read counts as no spare cores."""
    n = len(agents)
    free = None if n < tasks.MIN_AGENTS else tasks.free_cores(str(MAPS))[1]
    allowed = n >= tasks.MIN_AGENTS and bool(tasks.active_allow_fewer(r=r))
    if n < tasks.TARGET_AGENTS and not allowed:
        top = upnext[0] if upnext else None
        start = (f"Start {top} ({titles.get(top, '')}) from Up next now: tasks.py launch, then Agent (docs/orchestrator.md)"
                 if top else "Put a ready in-scope task in Up next and start it (tasks.py upnext add, tasks.py launch)")
        reason = (f"Only {n} agents run on the board (hard floor {tasks.MIN_AGENTS}, no bypass). {start}."
                  if n < tasks.MIN_AGENTS else
                  f"Only {n} agents run on the board (target {tasks.TARGET_AGENTS}). {start}, or if fewer is genuinely "
                  'right say why: tasks.py allow-fewer "<reason>" (clears on launch/release).')
        return f"floor:{top}:{n}", reason
    if tasks.wants_start(n, free, allowed) and upnext:
        top = upnext[0]
        return f"start:{top}:{n}", (f"{free} cores are free and only {n} agents run. Start {top} ({titles.get(top, '')}) from Up next now: "
                                    "tasks.py launch, then Agent (docs/orchestrator.md).")
    if len(upnext) < tasks.UPNEXT_MIN and not tasks.active_upnext_short(r):
        pick = ", ".join(others[:4])
        return f"refill:{len(upnext)}:{n}", (f"Up next has {len(upnext)} startable tasks (keep {tasks.UPNEXT_MIN}). Unblock the ones waiting on a task, "
                                             f"or add ready ones now: tasks.py upnext add <ids>" + (f" (ready: {pick})" if pick else "") + ".")
    return None


def _is_floor_orchestrator(data):
    sid = data.get("session_id", "")
    if data.get("agent_id") or not sid:
        return False
    return any(p == FLOOR_PROJECT and sid in orch for p, _, orch, _, _ in handoffs())


def floor_block(data):
    """Stop: the JSON that refuses to end the turn, else None. Applies to the session on the Orchestrator line of
    FLOOR_PROJECT's handoff.md only. The only Stop block left is a board agent gone quiet (_quiet_block, T-4670):
    check its output file, start a fresh agent on its tree if dead. The floor and Up next nags are not blocks any
    more: floor_nag gives them at PostToolUse, so the closing message is not replaced by a short one (her 12-07)."""
    if not _is_floor_orchestrator(data):
        return None
    tasks, r = _floor_tasks()
    agents = tasks.start_candidates(r)[0]
    return _quiet_block(tasks, r, data.get("session_id", ""), agents)


def floor_nag(data):
    """PostToolUse: the floor_condition text, at most once per FLOOR_NAG_GAP per session while it holds, else None.
    The condition is looked up at most once per FLOOR_CHECK_GAP (it reads the board). Never blocks."""
    return None  # her 12-07: one nag source only, watch.py's idle line (at most every 5 minutes, only when it changes)
    if not _is_floor_orchestrator(data):
        return None
    sid = data["session_id"]
    state = STATE_DIR / f"{sid}.floornag.json"
    now = time.time()
    try:
        st = json.loads(state.read_text())
    except (OSError, ValueError):
        st = {}
    if now - st.get("nagged", 0) < FLOOR_NAG_GAP or now - st.get("checked", 0) < FLOOR_CHECK_GAP:
        return None
    st["checked"] = now
    tasks, r = _floor_tasks()
    agents, upnext, others, titles = tasks.start_candidates(r)
    found = floor_condition(tasks, r, agents, upnext, others, titles)
    if found:
        st["nagged"] = now
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(st))
    return found[1] if found else None


def stop(data):
    try:
        blocked = floor_block(data)
    except Exception:
        blocked = None          # a broken floor check must not trap the session
    if blocked:
        print(json.dumps(blocked))
        return
    tokens = context_tokens(data.get("transcript_path", ""))
    if tokens < EARLY_AT:
        return
    if tokens < CYCLE_AT:
        early(data, tokens)
        return
    band = tokens // BAND
    state = STATE_DIR / f"{data.get('session_id', 'unknown')}.txt"
    try:
        warned = int(state.read_text())
    except (OSError, ValueError):
        warned = 0
    if band <= warned:
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text(str(band))
    k = tokens // 1000
    # systemMessage goes to Anita's screen only (no new turn); the instruction itself is held for the session.
    print(json.dumps({"systemMessage": f"Context is at {k}k tokens. If this session orchestrates, it starts its successor now."}))
    hold(data, f"Context is at {k}k tokens, past the ~500k cycling point. If you are "
                                 "orchestrating: finish anything mid-landing, bring notes/handoff.md current "
                                 "(/handoff), then start your successor as your project's orchestrator doc "
                                 "describes (trainworld: docs/orchestrator.md, \"Your own cycling\": standby "
                                 "session first, else next_orchestrator.py with its flags), and wind down per "
                                 "/handoff once it messages you (Anita 2026-11-16). After handing over, send her "
                                 "one line, 'talk to <new name> now', and nothing more.", replace=True)


REPLY_AFTER = 60    # Anita 2026-11-28: a reply within a minute (was 180 from 11-23)
NUDGE_TAIL = 3_000_000


def _ts(s):
    from datetime import datetime
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except (ValueError, AttributeError):
        return 0.0


def _prompt_text(prompt):
    if isinstance(prompt, list):
        return "".join(b.get("text", "") for b in prompt if isinstance(b, dict))
    return prompt if isinstance(prompt, str) else ""


def waiting_message(transcript):
    """(time sent, key) of her latest message if no main-thread reply text follows it, else None.
    Reads the transcript backwards: the first reply or message found decides. A mid-turn message is a
    queued_command attachment (origin human); its enqueue entry holds the time she sent it."""
    try:
        with open(transcript, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - NUDGE_TAIL))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        human = '"kind":"human"' in line
        if not human and '"type":"assistant"' not in line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "assistant":
            if e.get("isSidechain"):
                continue
            content = (e.get("message") or {}).get("content")
            if isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "text" and (b.get("text") or "").strip() for b in content):
                return None
            continue
        att = e.get("attachment")
        if e.get("type") == "user" and (e.get("origin") or {}).get("kind") == "human":
            return _ts(e.get("timestamp")), e.get("uuid") or e.get("timestamp")
        if e.get("type") == "attachment" and att and att.get("type") == "queued_command" \
                and (att.get("origin") or {}).get("kind") == "human":
            sent = _ts(e.get("timestamp"))
            want = _prompt_text(att.get("prompt")).strip()
            for j in range(i - 1, max(-1, i - 400), -1):
                if '"enqueue"' in lines[j] and want[:40] and want[:40] in lines[j]:
                    try:
                        q = json.loads(lines[j])
                    except ValueError:
                        continue
                    if q.get("operation") == "enqueue" and (q.get("content") or "").strip() == want:
                        sent = _ts(q.get("timestamp")) or sent
                        break
            return sent, e.get("uuid") or e.get("timestamp")
    return None


def reply_nudge(data):
    """The reminder text, or None."""
    return None  # her 12-07: no reply nag; reply whenever, and at once only when she asks for a reply
    if data.get("agent_id"):          # a subagent's tool call, not the orchestrator
        return None
    sid = data.get("session_id", "")
    found = waiting_message(data.get("transcript_path", ""))
    if not sid or not found:
        return None
    sent, key = found
    waited = time.time() - sent
    if waited < REPLY_AFTER:
        return None
    if not any(sid in orch for _, _, orch, _, _ in handoffs()):
        return None
    state = STATE_DIR / f"{sid}.nudge"
    try:
        if state.read_text() == str(key):
            return None
    except OSError:
        pass
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text(str(key))
    return (f"Anita's message has waited {int(waited // 60)} min with no reply: reply to her "
            "now (a short text message, even mid-task), then go on.")


INTAKE_LIMIT = 40_000    # chars of tool output an orchestrator takes in before the delegate reminder (Anita 2026-11-27)
INTAKE_GAP = 300         # seconds between two reminders at the earliest; and another INTAKE_LIMIT must come in
NOT_INTAKE = {"Agent", "SendMessage", "Poll", "Monitor", "TaskStop", "Skill", "ExitWorktree", "EnterWorktree"}


def _intake_size(data):
    """Characters this call put into the orchestrator's context, or None when it doesn't count. Calls made
    inside a REPL script (tool_use_id repl_...) are skipped: only what the script returns reaches the context,
    and that is the REPL call's own result."""
    name = data.get("tool_name", "")
    if name in NOT_INTAKE or str(data.get("tool_use_id", "")).startswith("repl_"):
        return None
    resp = data.get("tool_response")
    if name == "REPL" and isinstance(resp, dict):
        return sum(len(resp.get(k) or "") for k in ("result", "stdout", "stderr") if isinstance(resp.get(k), str))
    if isinstance(resp, str):
        return len(resp)
    return len(json.dumps(resp, ensure_ascii=False)) if resp is not None else 0


def _intake_state(sid):
    path = STATE_DIR / f"{sid}.intake.json"
    try:
        return path, json.loads(path.read_text())
    except (OSError, ValueError):
        return path, {}


def intake_reset(sid, prompt_id=""):
    path, st = _intake_state(sid)
    st.update({"chars": 0, "since": 0, "prompt": prompt_id or st.get("prompt", "")})
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(st))


def intake(data):
    """Reminder text once an orchestrator has taken in INTAKE_LIMIT chars since Anita last wrote (a new
    prompt_id; starting an agent does not reset it, her 11-28), else None. Never blocks."""
    sid = data.get("session_id", "")
    if data.get("agent_id") or not sid:
        return None
    size = _intake_size(data)
    if size is None:
        return None
    if not any(sid in orch for _, _, orch, _, _ in handoffs()):
        return None
    path, st = _intake_state(sid)
    pid = data.get("prompt_id") or ""
    if pid and st.get("prompt") and pid != st["prompt"]:
        st.update({"chars": 0, "since": 0})
    if pid:
        st["prompt"] = pid
    st["chars"] = st.get("chars", 0) + size
    st["since"] = st.get("since", 0) + size
    now = time.time()
    msg = None
    if st["chars"] >= INTAKE_LIMIT and st["since"] >= INTAKE_LIMIT and now - st.get("at", 0) >= INTAKE_GAP:
        st["at"], st["since"] = now, 0
        msg = (f"You have read about {st['chars'] // 1000}k characters of tool output since Anita last "
               "wrote. Delegate, don't investigate: brief an agent with the question "
               "(docs/orchestrator.md, rule 2).")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(st))
    return msg


READ_GAP = 300            # seconds between two read-code reminders (T-4596, her 11-28: reminders, never blocks)
CODE_PATH = re.compile(r"(?:trainworld|isochrone)[/\\](?:app|sim|pipeline|checks|tools)(?:[/\\]|$)|\.claude[/\\]hooks(?:[/\\]|$)", re.I)
CODE_TOKEN = re.compile(r"[^\s'\"|;&<>]*(?:(?:trainworld|isochrone)[/\\](?:app|sim|pipeline|checks|tools)(?:[/\\]|$)|\.claude[/\\]hooks(?:[/\\]|$))[^\s'\"|;&<>]*", re.I)
SHELL_READS = re.compile(r"\b(?:cat|head|tail|rg|grep|egrep|bat|Get-Content|Select-String)\b|\bsed\s+-n", re.I)
REPL_READS = re.compile(r"\bfile\(|\bRead\(|\bGrep\(|\.text\(\)|\.lines\(\)|\bcat\b|\bsed\s+-n|\bhead\b|\btail\b|\brg\b|\bgrep\b", re.I)
REPL_QUIET = re.compile(r"git\s+(?:-C\s+\S+\s+)?(?:diff|show)\b", re.I)


def _is_code_file(path):
    p = str(path or "").replace("\\", "/")
    return bool(CODE_PATH.search(p)) and not p.lower().endswith(OPEN_SUFFIXES)


def _segments_read_code(cmd, mask):
    """Per command of a chain: a read verb and a code file in the same command. Running a script under tools/ or
    checks/ (python x.py, node x.mjs) prints no file, so it stays quiet; so does anything starting with git."""
    if not CODE_PATH.search(cmd.replace("\\", "/")):
        return False
    masked = _mask_quotes(cmd) if mask else cmd
    start = 0
    for m in list(re.finditer(r"&&|\|\||;|\||\n", masked)) + [None]:
        end = m.start() if m else len(masked)
        seg_m, seg = masked[start:end], cmd[start:end]
        start = m.end() if m else end
        if re.match(r"\s*(?:await\s+)?(?:\$`)?\s*git\b", seg_m) or not SHELL_READS.search(seg_m):
            continue
        if any(_is_code_file(t) for t in CODE_TOKEN.findall(seg)):
            return True
    return False


def _reads_code(data):
    """Does this call read source code (not notes or docs)? git diff and git show never count: reviewing an
    agent's diff is the orchestrator's job. Calls inside a REPL script are skipped; the REPL call is judged by
    its code, since only what it returns reaches the context."""
    name = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    if not isinstance(ti, dict) or str(data.get("tool_use_id", "")).startswith("repl_"):
        return False
    if name == "Read":
        return _is_code_file(ti.get("file_path"))
    if name in ("Grep", "Glob"):
        return any(_is_code_file(ti.get(k)) or (CODE_PATH.search(str(ti.get(k) or "").replace("\\", "/"))
                   and not str(ti.get(k)).lower().endswith(OPEN_SUFFIXES))
                   for k in ("path", "glob", "pattern") if k != "pattern" or name == "Glob")
    if name in ("Bash", "PowerShell"):
        return _segments_read_code(ti.get("command") or "", True)
    if name == "REPL":
        code = ti.get("code") or ""
        if _segments_read_code(code, False):
            return True
        # the file() and Read() calls of a script: a code file named inside them
        return any(_is_code_file(t) for m in re.finditer(r"\b(?:file|Read)\s*\(([^)]*)\)", code)
                   for t in CODE_TOKEN.findall(m.group(1)))
    return False


def read_nudge(data):
    """Reminder text when an orchestrator reads code, at most once per READ_GAP, else None. Never blocks."""
    sid = data.get("session_id", "")
    if data.get("agent_id") or not sid or not _reads_code(data):
        return None
    if not any(sid in orch for _, _, orch, _, _ in handoffs()):
        return None
    state = STATE_DIR / f"{sid}.readnudge"
    try:
        if time.time() - state.stat().st_mtime < READ_GAP:
            return None
    except OSError:
        pass
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text("1")
    return ("You are reading code. Brief an agent with the question instead (docs/orchestrator.md, rule 2); "
            "reviewing a diff is yours.")


AGENT_NOTE_AT = 400_000   # T-4600, her 11-28: an agent's task is 200-500k tokens, with a note at 400k


def _agent_transcript(data):
    """The subagent's own transcript: the payload's agent_transcript_path, a transcript_path that is already an
    agent's, else <session folder>/subagents/agent-<id>.jsonl beside the session's transcript."""
    path = data.get("agent_transcript_path") or ""
    if path:
        return path
    tp = data.get("transcript_path") or ""
    aid = data.get("agent_id") or ""
    if os.path.basename(tp).startswith("agent-"):
        return tp
    return str(Path(tp).with_suffix("") / "subagents" / f"agent-{aid}.jsonl") if tp and aid else ""


def agent_context(transcript):
    """Context size of a subagent's latest model call (its entries are sidechain ones), 0 when unreadable."""
    try:
        with open(transcript, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 2_000_000))
            tail = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    for line in reversed(tail):
        if '"usage"' not in line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("type") != "assistant":
            continue
        u = (entry.get("message") or {}).get("usage") or {}
        total = usage_tokens(u)
        if total:
            return total
    return 0


def agent_budget(data):
    """A subagent of an orchestrating session, once, when its context passes AGENT_NOTE_AT: finish the step, write
    its state to the task's notes, report. Delivered at the tool call, not at Stop. Never blocks."""
    aid = data.get("agent_id")
    sid = data.get("session_id", "")
    if not aid or not sid:
        return None
    if not any(sid in orch for _, _, orch, _, _ in handoffs()):
        return None
    safe = re.sub(r"[^\w.-]", "_", str(aid))
    state = STATE_DIR / f"{sid}-agent-{safe}.note"
    if state.exists():
        return None
    tokens = agent_context(_agent_transcript(data))
    if tokens < AGENT_NOTE_AT:
        return None
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text(str(tokens))
    return (f"Your context is at {tokens // 1000}k tokens, past the 400k note (an agent's task is 200-500k). Finish the "
            "step you are in, write your state to the task's notes (done, left, the next step), and report. Anything "
            "unfinished is filed as a new task for another agent.")


def post(data):
    """PostToolUse: every reminder that is due, as one additionalContext."""
    parts = []
    for fn in (take_held, reply_nudge, floor_nag, intake, read_nudge, agent_budget):
        try:
            text = fn(data)
        except Exception:
            text = None
        if text:
            parts.append(text)
    if parts:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse",
                                                 "additionalContext": " ".join(parts)}}))


PROTECTED = re.compile(r"/(?:trainworld|isochrone)/(?:app|sim|pipeline|checks)/", re.I)
OPEN_SUFFIXES = (".md", ".txt")          # a check index or a README is bookkeeping, not code
ALLOW_MINUTES = 30
SHELL_WRITES = re.compile(r"\bsed\s+(?:-[a-z]*i|--in-place)|\bperl\s+-[a-z]*i|\btee\b|\bSet-Content\b|\bAdd-Content\b"
                          r"|\bOut-File\b|\bgit\s+apply\b|\bpatch\b|\bcp\b|\bmv\b|\bCopy-Item\b|\bMove-Item\b"
                          r"|\bRemove-Item\b|\brm\b", re.I)
PROTECTED_TOKEN = re.compile(r"(?:trainworld|isochrone)[/\\](?:app|sim|pipeline|checks)[/\\]", re.I)


def _is_protected(path):
    p = "/" + str(path).replace("\\", "/").lstrip("/")
    return bool(PROTECTED.search(p)) and not p.lower().endswith(OPEN_SUFFIXES)


LANDING = re.compile(r"^\s*(?:\S*(?:node|python(?:\.exe)?)(?:\s+-\S+)*\s+)?(?:\S*[/\\])?(?:agent-tree\.mjs|snap8800\.py)\b|^\s*git\b", re.I)


def _mask_quotes(cmd):
    """The command with the inside of every quoted string blanked (same length), so a commit message that
    says 'patch' or names a path is not read as a command."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", lambda m: m.group(0)[0] + "_" * (len(m.group(0)) - 2) + m.group(0)[-1], cmd)


def _shell_edits_code(cmd):
    """A shell command that writes into protected code: a redirect to it, or an editing/copying/removing
    command naming it (the file's .md/.txt names don't count). Judged per command of a ; && | chain, on the
    program and its verbs outside quotes; landing commands (agent-tree.mjs, snap8800.py, git) are never refused."""
    masked = _mask_quotes(cmd)
    start = 0
    for m in list(re.finditer(r"&&|\|\||;|\||\n", masked)) + [None]:
        end = m.start() if m else len(masked)
        seg_m, seg = masked[start:end], cmd[start:end]
        start = m.end() if m else end
        if LANDING.search(seg_m):
            continue
        for r in re.finditer(r">>?\s*['\"]?([^\s'\"|;&]+)", seg_m):
            tgt = seg[r.start(1):r.end(1)]
            if PROTECTED_TOKEN.search(tgt) and _is_protected("/" + tgt.replace("\\", "/")):
                return True
        if not SHELL_WRITES.search(seg_m):
            continue
        for tok in re.findall(r"[^\s'\"|;&<>]*(?:trainworld|isochrone)[/\\](?:app|sim|pipeline|checks)[/\\][^\s'\"|;&<>]*", seg, re.I):
            if _is_protected("/" + tok.replace("\\", "/")):
                return True
    return False


def code_guard(data):
    """PreToolUse: refuse an orchestrator's own edits to code. Anything unexpected allows."""
    if data.get("agent_id"):
        return
    sid = data.get("session_id", "")
    name = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    if not sid or not isinstance(ti, dict):
        return
    if name in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        hit = _is_protected(ti.get("file_path") or ti.get("notebook_path") or "")
    elif name in ("Bash", "PowerShell"):
        cmd = ti.get("command") or ""
        hit = bool(PROTECTED_TOKEN.search(cmd)) and _shell_edits_code(cmd)
    else:
        return
    if not hit:
        return
    if not any(sid in orch for _, _, orch, _, _ in handoffs()):
        return
    try:
        if time.time() - (STATE_DIR / f"{sid}.allow-code").stat().st_mtime < ALLOW_MINUTES * 60:
            return
    except OSError:
        pass
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason":
            "An orchestrator doesn't edit code (Anita 11-27): brief an agent with what to change and where "
            "(docs/orchestrator.md, rule 2). Notes, tasks, docs, tools, the board and landing commands stay open. "
            f"For a real exception, such as a merge conflict while landing, create the file {STATE_DIR}/{sid}.allow-code "
            f"(good for {ALLOW_MINUTES} min), and say so to Anita.",
    }}))


def agent_guard(data):
    sid = data.get("session_id", "")
    desc = ((data.get("tool_input") or {}).get("description") or "").strip().lower()
    if not sid or desc.startswith("in-flight"):
        return
    for project, path, orch, prev, _ in handoffs():
        if sid in prev and sid not in orch:
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason":
                    f"Another session has taken over orchestrating {project} ({orch}). Start no new work: "
                    "land what is in flight, update notes/handoff.md (/handoff), then stop. If this agent "
                    "is needed to finish in-flight work, start its description with 'in-flight:' and retry.",
            }}))
            return


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace"))
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    cmds = {"session-start": session_start, "stop": stop, "agent-guard": agent_guard,
            "reply-nudge": post, "post": post, "prompt": prompt, "code-guard": code_guard}
    try:
        cmds[sys.argv[1]](data)
    except Exception:
        # A broken guard must never break a session: print nothing, which allows.
        if os.environ.get("ORCH_DEBUG"):
            raise


if __name__ == "__main__":
    main()
