"""Hooks for orchestrator continuity: the live handoff file each project keeps in notes/handoff.md.

    session-start  prints this session's id and where each project's handoff stands, and pins this session's
                   claude.exe off Anita's reserved cores (trainworld/tools/win_pin.py pin_session, T-6035)
    stop           never blocks (a board agent gone quiet is the board watch's quiet: line); once at 200k, a look at
                   what filled the context; then once per 100k tokens past 500k that it is time for a fresh session.
                   For a trainworld, isochrone or transituniversalis orchestrator, a note to push once its repo is
                   50 commits ahead of its upstream, and again every 50 after.
                   No note is printed at Stop (a Stop note makes the
                   session reply again, and that reply buries its last message to Anita): it is held in the state dir and
                   given at the next PostToolUse or UserPromptSubmit (T-4563)
    prompt         (UserPromptSubmit) gives a held note, if any
    agent-guard    stops a handed-over orchestrator of any project from starting new agents
    post           (PostToolUse) the read-code reminder, a
                   subagent's one note when its context passes 400k (T-4600), and an orchestrator's note after 6
                   commands in a row with nothing handed to an agent (stop and prompt start the count again)
    code-guard     (PreToolUse on edits and shell) refuses an orchestrator's edits to code under
                   app/, sim/, pipeline/, checks/ of trainworld and isochrone: brief an agent instead.
                   Anything else (notes, docs, tasks, tools) stays open. Its subagents (same session_id,
                   payload carries agent_id) may Edit/Write only .md/.txt files, a project's notes/ or docs/,
                   artifacts/ and paths outside maps; of their shell commands only a recursive copy is refused
                   (her 12-09, after a helper copied 58 GB). Builders (agent_type tw-builder) are judged by
                   trainworld/tools/builder.py, the hook in .claude/agents/tw-builder.md, instead.
                   Fails open on any internal error.

The skills that use this are .claude/skills/takeover and .claude/skills/handoff.
"""
import json
import os
import re
import subprocess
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


def pin_session():
    """Pin this session's claude.exe off Anita's reserved cores once; its children inherit it (T-6035). Silent."""
    try:
        sys.path.append(str(MAPS / "trainworld" / "tools"))
        import win_pin
        win_pin.pin_session()
    except Exception:
        pass


def session_start(data):
    pin_session()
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
    chain_reset(data)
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


PUSH_AT = 50   # Anita 2026-12-09: an orchestrator pushes once its repo has 50 unpushed commits
PUSHING_PROJECTS = ("trainworld", "isochrone", "transituniversalis")   # the orchestrators her CLAUDE.md lets push


def push_note(data):
    """At Stop, for an orchestrator of a project that may push: once its repo is PUSH_AT commits ahead of its
    upstream, hold a note to push; again only after another PUSH_AT. A push (count below PUSH_AT) resets it."""
    sid = data.get("session_id", "")
    if not sid or data.get("agent_id"):
        return
    paths = [path for project, path, orch, _, _ in handoffs() if sid in orch and project in PUSHING_PROJECTS]
    world = MAPS / "trainworld" / "notes" / "handoff-world.md"
    try:
        m = re.search(r"^Orchestrator:(.*)$", world.read_text(encoding="utf-8", errors="replace"), re.M)
        if m and sid in m.group(1):
            paths.append(world)
    except OSError:
        pass
    if not paths:
        return
    repo = paths[0].parent
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-list", "--count", "@{u}..HEAD"],
                             capture_output=True, text=True, timeout=15)
        ahead = int(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    state = STATE_DIR / f"{sid}-push.txt"
    if ahead < PUSH_AT:
        state.unlink(missing_ok=True)
        return
    try:
        noted = int(state.read_text())
    except (OSError, ValueError):
        noted = 0
    if noted and ahead < noted + PUSH_AT:
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text(str(ahead))
    hold(data, f"{ahead} commits are unpushed (Anita 12-09: push at {PUSH_AT}). Once nothing is mid-landing, "
               "run git push for this repository; no need to ask her.")


def stop(data):
    chain_reset(data)
    try:
        push_note(data)
    except Exception:
        pass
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
                                 "/handoff once it messages you (Anita 2026-11-16). After handing over, tell her "
                                 "in one line who has taken over; after that, only answer her questions.", replace=True)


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


SHORT_READ = 50          # lines: a short function looked up by name never counts (her 12-07, option B)
LONG_READ = 150          # lines: one read this long gets the reminder
READS_IN_WINDOW = 3      # or this many code reads of SHORT_READ lines or more within READ_WINDOW
READ_WINDOW = 600


def read_nudge(data):
    """Reminder text when an orchestrator reads a long code file, or a third one within READ_WINDOW; short reads
    never count. At most once per READ_GAP, else None. Never blocks."""
    sid = data.get("session_id", "")
    if data.get("agent_id") or not sid or not _reads_code(data):
        return None
    if not any(sid in orch for _, _, orch, _, _ in handoffs()):
        return None
    resp = data.get("tool_response")
    text = resp.get("result") or resp.get("stdout") or "" if isinstance(resp, dict) else resp
    lines = str(text or "").count("\n") + 1
    if lines < SHORT_READ:
        return None
    state = STATE_DIR / f"{sid}.readnudge.json"
    now = time.time()
    try:
        st = json.loads(state.read_text())
    except (OSError, ValueError):
        st = {}
    reads = [t for t in st.get("reads", []) if now - t < READ_WINDOW] + [now]
    st["reads"] = reads
    due = lines >= LONG_READ or len(reads) >= READS_IN_WINDOW
    if not due or now - st.get("at", 0) < READ_GAP:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps(st))
        return None
    st["at"], st["reads"] = now, []
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(st))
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


CHAIN_AT = 6   # her 12-22: an orchestrator's commands in one turn before the note, and again every 6 more
CHAIN_TOOLS = ("Bash", "PowerShell", "Read", "Grep", "Glob")


def chain_reset(data):
    """A turn starting or ending, or a hand-off: the count of commands in a row starts again. A subagent's never."""
    if data.get("agent_id"):
        return
    try:
        (STATE_DIR / f"{data.get('session_id', 'unknown')}.chain").unlink(missing_ok=True)
    except OSError:
        pass


def chain_nudge(data):
    """The note when an orchestrator's own commands reach CHAIN_AT in a row. Never blocks. The count is the size
    of a file (a byte a call); the handoffs are read only at a multiple of CHAIN_AT."""
    sid = data.get("session_id", "")
    if data.get("agent_id") or not sid:
        return None
    name = data.get("tool_name", "")
    if name in ("Agent", "SendMessage"):
        chain_reset(data)
    if name not in CHAIN_TOOLS:
        return None
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / f"{sid}.chain", "ab") as f:
        f.write(b"x")
        count = f.tell()
    if count % CHAIN_AT or not _orchestrator_session(sid):
        return None
    return (f"{CHAIN_AT} commands in a row with nothing handed off. If more than one or two are left, give the "
            "rest to an agent (docs/orchestrator.md, Your own context, item 2).")


def post(data):
    """PostToolUse: every reminder that is due, as one additionalContext."""
    parts = []
    for fn in (take_held, read_nudge, agent_budget, chain_nudge):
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
# The world data orchestrator keeps borders.json and the like by hand (docs/orchestrator-world.md).
PIPELINE_SETTINGS = re.compile(r"/(?:trainworld|isochrone)/pipeline/.*\.json$", re.I)
ALLOW_MINUTES = 30
SUBAGENT_OPEN = re.compile(r"^/(?:artifacts/|[^/]+/(?:notes|docs)/)", re.I)
SHELL_WRITES = re.compile(r"\bsed\s+(?:-[a-z]*i|--in-place)|\bperl\s+-[a-z]*i|\btee\b|\bSet-Content\b|\bAdd-Content\b"
                          r"|\bOut-File\b|\bgit\s+apply\b|\bpatch\b|\bcp\b|\bmv\b|\bCopy-Item\b|\bMove-Item\b"
                          r"|\bRemove-Item\b|\brm\b", re.I)
PROTECTED_TOKEN = re.compile(r"(?:trainworld|isochrone)[/\\](?:app|sim|pipeline|checks)[/\\]", re.I)


def _is_protected(path):
    p = "/" + str(path).replace("\\", "/").lstrip("/")
    return bool(PROTECTED.search(p)) and not p.lower().endswith(OPEN_SUFFIXES) and not PIPELINE_SETTINGS.search(p)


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


def _subagent_may_edit(path):
    """An orchestrator's subagent writes notes, docs and artifacts; code is a worker's, in its own tree."""
    try:
        rel = Path(os.path.abspath(path)).relative_to(MAPS)
    except ValueError:
        return True                      # scratch folders and other places outside maps
    p = "/" + rel.as_posix()
    return p.lower().endswith(OPEN_SUFFIXES) or bool(SUBAGENT_OPEN.match(p))


# A recursive copy: robocopy, xcopy, rsync, cp -r/-R/-a/--recursive, Copy-Item -Recurse, shutil.copytree.
RECURSIVE_COPY = re.compile(
    r"(?:^|[\s;&|(`])(?:robocopy|xcopy|rsync)(?:\.exe)?\b"
    r"|(?:^|[\s;&|(`])cp\s+(?:[^;&|\n]*\s)?(?:-[a-zA-Z]*[rRa][a-zA-Z]*|--recursive|--archive)\b"
    r"|\b(?:Copy-Item|copy|cpi)\b[^;&|\n]*\s-r(?:e(?:c(?:u(?:r(?:se?)?)?)?)?)?\b"
    r"|\bcopytree\b",
    re.I)


def _orchestrator_session(sid):
    """sid is on an Orchestrator line: any project's notes/handoff.md, or trainworld's world-data handoff."""
    if any(sid in orch for _, _, orch, _, _ in handoffs()):
        return True
    for path in TRAINWORLD_HANDOFFS:
        try:
            m = re.search(r"^Orchestrator:(.*)$", path.read_text(encoding="utf-8", errors="replace"), re.M)
        except OSError:
            continue
        if m and sid in m.group(1):
            return True
    return False


def copy_guard(data):
    """An orchestrator's subagent never copies a folder (her 12-09, after a measuring helper copied 58 GB):
    copies of game data or saves are a board worker's, in its own tree. Builders (tw-builder) answer to
    their own guard. True when it refused."""
    ti = data.get("tool_input") or {}
    if not data.get("agent_id") or data.get("agent_type") == "tw-builder":
        return False
    if data.get("tool_name") not in ("Bash", "PowerShell") or not isinstance(ti, dict):
        return False
    if not RECURSIVE_COPY.search(_mask_quotes(ti.get("command") or "")):
        return False
    if not _orchestrator_session(data.get("session_id", "")):
        return False
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason":
            "An orchestrator's helper doesn't copy folders (Anita 12-09, after a helper copied 58 GB): copying "
            "game data or saves is a builder's job, in its own tree. Read files where they are, or say in your "
            "report what you would need copied and why.",
    }}))
    return True


BROWSER_TOOL = re.compile(r"mcp__(?:Claude_Browser|claude-in-chrome|computer-use)__")
# node running checks/play.mjs or look.mjs; reading or grepping them is fine.
OPENS_GAME = re.compile(r"(?:^|[\s;&|(/\\])(node)(?:\.exe)?\s+(?:-\S+\s+)*['\"]?(?:[^\s'\"]*[/\\])?(?:play|look)\.mjs\b", re.I)
# Text a command only writes, such as a brief: a Bash heredoc or a PowerShell here-string.
HERE_TEXT = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?\n\s*\2\b|@(['\"])\r?\n.*?\n\3@", re.S)


def _opens_game(cmd):
    cmd = HERE_TEXT.sub(" ", cmd)
    masked = _mask_quotes(cmd)
    return any(masked[m.start(1):m.end(1)] == m.group(1) for m in OPENS_GAME.finditer(cmd))


def browser_guard(data):
    """An orchestrator's main conversation doesn't open the game or a browser (her 12-21): a subagent does, and
    saves a picture. True when it refused."""
    if data.get("agent_id"):
        return False
    name = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    if name in ("Bash", "PowerShell"):
        hit = isinstance(ti, dict) and _opens_game(ti.get("command") or "")
    else:
        hit = bool(BROWSER_TOOL.match(name))
    if not hit or not _orchestrator_session(data.get("session_id") or "no session"):
        return False
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason":
            "Orchestrators don't open the game or a browser (Anita 12-21). Start a subagent with the question, and "
            "look at the picture it saves.",
    }}))
    return True


def code_guard(data):
    """PreToolUse: refuse an orchestrator's own edits to code and its own use of a browser, its subagents' edits
    outside notes, and its subagents' recursive copies. Anything unexpected allows. A builder (tw-builder) writes code
    in its own tree, by its own guard (trainworld/tools/builder.py)."""
    sub = bool(data.get("agent_id"))
    sid = data.get("session_id", "")
    name = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    if not sid or not isinstance(ti, dict) or data.get("agent_type") == "tw-builder":
        return
    if copy_guard(data) or browser_guard(data):
        return
    if name in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        path = ti.get("file_path") or ti.get("notebook_path") or ""
        hit = bool(path) and not _subagent_may_edit(path) if sub else _is_protected(path)
    elif name in ("Bash", "PowerShell") and not sub:
        cmd = ti.get("command") or ""
        hit = bool(PROTECTED_TOKEN.search(cmd)) and _shell_edits_code(cmd)
    else:
        return
    if not hit:
        return
    if not _orchestrator_session(sid):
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


TRAINWORLD_HANDOFFS = [MAPS / "trainworld" / "notes" / n for n in ("handoff.md", "handoff-world.md")]


def agent_guard(data):
    sid = data.get("session_id", "")
    desc = ((data.get("tool_input") or {}).get("description") or "").strip().lower()
    if not sid:
        return
    if desc.startswith("in-flight"):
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
