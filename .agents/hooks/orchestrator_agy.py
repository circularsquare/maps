"""Antigravity lifecycle hook adapter for trainworld's orchestrator rules.

Reuses .claude/hooks/orchestrator.py (single source of truth for handoff lookup,
agent floor / Up next / quiet-agent checks, and code-guard) and translates
Antigravity's camelCase stdin/stdout JSON contract.

Only enforces orchestrator guards/allowlist when conversationId appears on a
project's notes/handoff.md Orchestrator: or Previous: line; all other sessions
(including Gemini dev workers) pass through with normal defaults.
"""
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
MAPS = HERE.parents[1]


def _load_orch():
    spec = importlib.util.spec_from_file_location(
        "claude_orchestrator_hook",
        str(MAPS / ".claude" / "hooks" / "orchestrator.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def session_start(orch, data):
    sid = data.get("conversationId") or ""
    found = orch.handoffs()
    if not found:
        return {}
    parts = []
    for project, _, oline, _, updated in found:
        who = "this session" if sid and sid in oline else (oline.split(",")[0] or "nobody")
        parts.append(f"{project} (orchestrator {who}; updated {updated or '?'})")
    msg = (
        f"Antigravity conversationId: {sid}. "
        f"Orchestrator handoffs: {'; '.join(parts)}."
    )
    return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}


_AGENT_START_RE = re.compile(r"\b(?:gemini_agent|claude_agent)\.py\s+(?:start|run)\b", re.I)

# Hard-denied commands for every orchestrator call (GEMINI.md hard rules).
_HARD_DENY_RE = re.compile(
    r"(?:^|[;&|\s])(?:aws(?:\.exe)?\b|boto3\b|git\s+(?:push|reset|clean|worktree\s+remove)\b|git\s+stash\s+pop\s*$)",
    re.I,
)

# Narrow allowlist of ONLY BypassSandbox commands confirmed Always-Allowed in Antigravity UI (Anita 2026-12-03).
# Anything else with BypassSandbox=true is auto-denied here before it can hang overnight on a UI modal, and the deny
# reason names these families, so the skill keeps no copy (T-5500). Sandboxed commands (BypassSandbox=false) don't
# use this list; ask Anita before adding new unsandboxed prefixes.
_SHELL_CHAIN_RE = re.compile(r"[;&|`<>]|\$\(")
_PY = r"(?:venv[/\\]Scripts[/\\]python(?:\.exe)?|python(?:\.exe)?)\s+"
_ORCH_ALLOW = [
    ("python trainworld/tools/{gemini_agent,gemini_audit,claude_agent,claude_audit,claude_play,agent_cargo}.py",
     _PY + r"trainworld[/\\]tools[/\\](?:gemini_agent|gemini_audit|claude_agent|claude_audit|claude_play|agent_cargo)\.py\b"),
    ("python .tw-trees/<tree>/trainworld/tools/agent_cargo.py",
     _PY + r"\.tw-trees[/\\][a-zA-Z0-9_-]+[/\\]trainworld[/\\]tools[/\\]agent_cargo\.py\b"),
    ("python trainworld/tools/ops/{snap8800,check_resources,next_gemini_orch}.py",
     _PY + r"trainworld[/\\]tools[/\\]ops[/\\](?:snap8800|check_resources|next_gemini_orch)\.py\b"),
    ("python trainworld/board/watch.py", _PY + r"trainworld[/\\]board[/\\]watch\.py\b"),
    ("node trainworld/checks/{agent-tree,smoke,settings-matrix}.mjs",
     r"node\s+trainworld[/\\]checks[/\\](?:agent-tree|smoke|settings-matrix)\.mjs\b"),
    ("powershell [-NoProfile] [-ExecutionPolicy Bypass] -File trainworld/tools/ops/{reserve_cores,bench_hold}.ps1",
     r"powershell(?:\.exe)?\s+(?:-NoProfile\s+)?(?:-ExecutionPolicy\s+Bypass\s+)?-File\s+trainworld[/\\]tools[/\\]ops[/\\]"
     r"(?:reserve_cores|bench_hold)\.ps1\b"),
    ('schtasks /Query|/Change /TN "trainworld orchestrator watchdog"',
     r"schtasks(?:\.exe)?\s+/(?:Query|Change)\s+/TN\s+\"?trainworld orchestrator watchdog\"?(?:\s|$)"),
    ("git [-C <dir>] add|commit|rm|worktree prune", r"git(?:\.exe)?\s+(?:-C\s+\S+\s+)?(?:add|commit|rm|worktree\s+prune)\b"),
]
_ORCH_ALLOW_RE = re.compile(r"^\s*(?:" + "|".join(rx for _, rx in _ORCH_ALLOW) + ")", re.I)
_ALLOW_TEXT = ("Allowed unsandboxed: " + "; ".join(d for d, _ in _ORCH_ALLOW)
               + ". One command per call, no ; & | ` < > or $( ). Anything else runs sandboxed (BypassSandbox false).")


def _default_pre_decision(data):
    """PreToolUse requires an explicit decision field; omitting it denies the call.
    Auto-reject unsandboxed commands outside the allowlist instead of interrupting Anita (11-30)."""
    tc = data.get("toolCall") or {}
    name = tc.get("name") or ""
    args = tc.get("args") or {}
    if name == "run_command" and isinstance(args, dict) and args.get("BypassSandbox"):
        return {
            "decision": "deny",
            "reason": "Unsandboxed command not on the pre-approved allowlist (auto-rejected instead of prompting Anita).",
        }
    return {"decision": "allow"}


def _safe_handoffs(orch):
    """Retry handoff.md reads briefly on transient Windows sharing/mmap locks."""
    for i in range(4):
        try:
            res = orch.handoffs()
            if res or i == 3:
                return res
        except OSError:
            pass
        time.sleep(0.1 * (i + 1))
    return []


def _log_hook(orch, cmd, data, out, t0, err=None):
    try:
        log_path = orch.STATE_DIR / "agy-hook.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tc = data.get("toolCall") or {}
        name = tc.get("name") or ""
        args = tc.get("args") or {}
        bypass = bool(args.get("BypassSandbox")) if isinstance(args, dict) else False
        detail = ""
        if name == "run_command" and isinstance(args, dict):
            detail = (args.get("CommandLine") or "").strip()[:140]
        elif name in ("edit_file", "write_file") and isinstance(args, dict):
            detail = str(args.get("Path") or "")[-100:]
        ms = int((time.time() - t0) * 1000)
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        dec = out.get("decision", "-") if isinstance(out, dict) else "-"
        extra = f" err={err!r}" if err else ""
        line = f"{ts} {cmd} ms={ms} tool={name} bypass={bypass} dec={dec} {detail}{extra}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


def pre_tool_use(orch, data):
    sid = data.get("conversationId") or ""
    tc = data.get("toolCall") or {}
    name = tc.get("name") or ""
    args = tc.get("args") or {}
    if not sid or not isinstance(args, dict):
        return _default_pre_decision(data)

    hs = _safe_handoffs(orch)

    # 1. agent-guard: block a handed-over orchestrator from launching new agents.
    for project, _, oline, prev, _ in hs:
        if sid in prev and sid not in oline:
            is_launch = name == "invoke_subagent" or (
                name == "run_command" and bool(_AGENT_START_RE.search(args.get("CommandLine") or ""))
            )
            if is_launch:
                return {
                    "decision": "deny",
                    "reason": (
                        f"Another session has taken over orchestrating {project} ({oline}). "
                        "Start no new workers: finish only in-flight work, update notes/handoff.md, and stop."
                    ),
                }

    # 2. Non-orchestrator sessions pass through with normal defaults (allow outgoing Previous: to run next_gemini_orch.py).
    is_orch = any(sid in oline for _, _, oline, _, _ in hs)
    is_prev = any(sid in prev for _, _, _, prev, _ in hs)
    if not is_orch:
        if is_prev and name == "run_command":
            cmd = (args.get("CommandLine") or "").strip()
            if cmd and not _SHELL_CHAIN_RE.search(cmd) and re.match(
                r"^\s*(?:venv[/\\]Scripts[/\\]python(?:\.exe)?|python(?:\.exe)?)\s+trainworld[/\\]tools[/\\]ops[/\\]next_gemini_orch\.py\b",
                cmd,
                re.I,
            ):
                return {"decision": "allow"}
        return _default_pre_decision(data)

    # 2b. Hard-deny dangerous commands (no AWS, no git push/reset/clean/worktree remove, no bare stash pop).
    if name == "run_command":
        cmd_raw = (args.get("CommandLine") or "").strip()
        if _HARD_DENY_RE.search(cmd_raw):
            return {
                "decision": "deny",
                "reason": "Blocked by GEMINI.md hard rule (no AWS, git push/reset/clean, git worktree remove, or bare git stash pop).",
            }

    # 3. code-guard: block the active orchestrator from editing code under app/, sim/, pipeline/, checks/.
    hit = False
    if name in ("edit_file", "write_file"):
        hit = orch._is_protected(args.get("Path") or "")
    elif name == "run_command":
        cmd = args.get("CommandLine") or ""
        hit = bool(orch.PROTECTED_TOKEN.search(cmd)) and orch._shell_edits_code(cmd)
    if hit:
        try:
            if time.time() - (orch.STATE_DIR / f"{sid}.allow-code").stat().st_mtime < orch.ALLOW_MINUTES * 60:
                hit = False
        except OSError:
            pass
    if hit:
        return {
            "decision": "deny",
            "reason": (
                "An orchestrator doesn't edit code (Anita 11-27): brief a Gemini worker with what to change and where "
                "(docs/orchestrator.md, rule 2). Notes, tasks, docs, tools, the board and landing commands stay open. "
                f"For a real exception, create {orch.STATE_DIR}/{sid}.allow-code "
                f"(good for {orch.ALLOW_MINUTES} min) and tell Anita."
            ),
        }

    # 4. Auto-allow narrow, unchained trainworld orchestrator tool commands so Anita isn't prompted.
    if name == "run_command":
        cmd = (args.get("CommandLine") or "").strip()
        if not args.get("BypassSandbox"):
            return {"decision": "allow"}
        if cmd and not _SHELL_CHAIN_RE.search(cmd) and _ORCH_ALLOW_RE.match(cmd):
            return {"decision": "allow"}
        return {
            "decision": "deny",
            "reason": "Unsandboxed command not on the pre-approved orchestrator allowlist (auto-rejected instead of prompting "
                      "Anita). " + _ALLOW_TEXT,
        }

    return {"decision": "allow"}


DISK_WARN_GB = 30.0
DISK_TARGET_GB = 60.0
EARLY_AT = 200_000            # the Stop hook's one early check, a whole extra turn
NUDGE_AT = 100_000            # PreInvocation's early nudge, injected without a turn (T-5500)
FAST_BURN_AT = 80_000
FAST_BURN_RATE_PER_HR = 140_000
CYCLE_AT = 450_000
BAND = 100_000
INTAKE_LIMIT = 40_000
INTAKE_GAP = 300
READ_GAP = 300
POLL_GAP = 180
BIG_CALL_CHARS = 10_000       # one tool output this long is named once; handoff.py status stays under it
REPLY_AFTER = 60
_READ_CODE_RE = re.compile(
    r"(?:(?:trainworld|isochrone)[/\\](?:app|sim|pipeline|checks|tools)|\.(?:claude|agents)[/\\]hooks)[/\\].+"
    r"\.(?:ts|tsx|rs|py|mjs|js|css)$",
    re.I,
)


def _transcript_tail(transcript_path, max_bytes=500_000):
    if not transcript_path:
        return []
    try:
        with open(transcript_path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - max_bytes))
            return f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _agy_context_tokens(transcript_path):
    """Latest context size from Antigravity's transcript.jsonl (input + cache_read + output)."""
    for line in reversed(_transcript_tail(transcript_path)):
        if '"input_tokens"' not in line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "input_tokens" in d:
            return int(d.get("input_tokens") or 0) + int(d.get("cache_read_tokens") or 0) + int(d.get("output_tokens") or 0)
    return 0


def _session_age_mins(transcript_path):
    if not transcript_path:
        return 0.0
    try:
        return max(0.5, (time.time() - os.path.getctime(transcript_path)) / 60.0)
    except OSError:
        return 0.0


def _call_text(tc):
    """'<tool> <command or path>' of a transcript tool call, whose args are JSON-quoted strings."""
    if not isinstance(tc, dict):
        return "tool unknown"
    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
    what = next((args[k] for k in ("CommandLine", "Path", "AbsolutePath", "TargetFile") if args.get(k)), "")
    return f"{tc.get('name') or '?'} {str(what).strip().strip(chr(34))[:90]}".strip()


def _load_state(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(path, obj):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding="utf-8")
    except OSError:
        pass


def pre_invocation(orch, data):
    """Mid-turn Antigravity alerts via PreInvocation injectSteps (non-blocking nudges, Anita 11-30)."""
    sid = data.get("conversationId") or ""
    if not sid:
        return {}
    if not any(p == orch.FLOOR_PROJECT and sid in oline for p, _, oline, _, _ in orch.handoffs()):
        return {}

    tp = data.get("transcriptPath") or ""
    if not tp:
        guess = Path.home() / ".gemini" / "antigravity" / "brain" / sid / ".system_generated" / "logs" / "transcript.jsonl"
        if guess.exists():
            tp = str(guess)
    tail = _transcript_tail(tp)
    if not tail:
        return {}

    state_path = orch.STATE_DIR / f"{sid}.agy-nudges.json"
    st = _load_state(state_path)
    now = time.time()
    notes = []

    tokens = 0
    for line in reversed(tail):
        if '"input_tokens"' in line:
            try:
                d = json.loads(line)
                if "input_tokens" in d:
                    tokens = int(d.get("input_tokens") or 0) + int(d.get("cache_read_tokens") or 0) + int(d.get("output_tokens") or 0)
                    break
            except ValueError:
                pass

    age_min = _session_age_mins(tp)
    changed = False
    if tokens and "base_tokens" not in st:
        st["base_tokens"], st["base_at"], changed = tokens, now, True
    grow_min = (now - float(st.get("base_at") or now)) / 60.0
    rate_hr = int((tokens - int(st.get("base_tokens") or 0)) * 60.0 / grow_min) if grow_min >= 5.0 else 0

    if tokens >= CYCLE_AT:
        band = tokens // BAND
        if band > int(st.get("cycle_band") or 0):
            st["cycle_band"] = band
            notes.append(
                f"Context is at {tokens // 1000}k tokens after {int(age_min)} min (past ~450k cycling point). "
                "Finish any mid-flight landing, update notes/handoff.md, cancel schedule wakeups, and run "
                "`venv\\Scripts\\python.exe trainworld/tools/ops/next_gemini_orch.py trainworld`."
            )
    elif tokens >= NUDGE_AT and not st.get("early_nudge"):
        st["early_nudge"] = 1
        notes.append(
            f"Context is at {tokens // 1000}k tokens after {int(age_min)} min (~{rate_hr // 1000}k/hr since the first "
            "reading; target 2.5-5 h/session). "
            "Check what filled it: delegate reading/triage/diffs to `research` (`flash`/`flash_lite`), never poll `manage_task`, read verdicts only."
        )
    elif tokens >= FAST_BURN_AT and rate_hr >= FAST_BURN_RATE_PER_HR and not st.get("fast_burn"):
        st["fast_burn"] = 1
        notes.append(
            f"Fast context burn: {tokens // 1000}k tokens after {int(age_min)} min, growing ~{rate_hr // 1000}k/hr since "
            "the first reading (on track to miss the 2.5-5 h target). "
            "Delegate file/notes/log reading to `research` (`flash`), stop polling `manage_task`, and stay strictly on board/launch/land/Anita replies."
        )

    # Scan steps since last USER_INPUT for output intake, code reads, and manage_task polling.
    since_user_chars = 0
    recent_polls = 0
    code_read_hit = False
    last_user_idx = -1
    entries = []
    for line in tail[-160:]:
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
    for idx, d in enumerate(entries):
        if d.get("type") == "USER_INPUT":
            last_user_idx = idx
    window = entries[last_user_idx + 1 :] if last_user_idx >= 0 else entries
    calls, k, big = [], 0, None   # a model step's tool calls; their outputs follow it in order
    for d in window:
        t = d.get("type") or ""
        if d.get("tool_calls"):
            calls, k = d["tool_calls"], 0
        elif t == "GENERIC":
            content = str(d.get("content") or "")
            since_user_chars += len(content)
            if _READ_CODE_RE.search(content[:400]):
                code_read_hit = True
            step = d.get("step_index")
            if len(content) >= BIG_CALL_CHARS and isinstance(step, int) and step > int(st.get("big_step", -1)):
                big = (len(content), step, calls[k] if k < len(calls) else None)
            k += 1
    if big:
        st["big_step"] = big[1]
        notes.append(
            f"One tool output was ~{big[0] // 1000}k chars ({_call_text(big[2])}). Ask for less next time: "
            "`handoff.py status --wake`, verdict lines, `git diff --stat`, or a `research` subagent."
        )
    for d in window[-8:]:
        raw_s = json.dumps(d)
        if '"manage_task"' in raw_s and '"status"' in raw_s:
            recent_polls += 1

    last_intake_chars = int(st.get("intake_chars") or 0)
    if (
        since_user_chars >= INTAKE_LIMIT
        and since_user_chars - last_intake_chars >= INTAKE_LIMIT
        and now - float(st.get("intake_at") or 0) >= INTAKE_GAP
    ):
        st["intake_chars"] = since_user_chars
        st["intake_at"] = now
        notes.append(
            f"You have pulled ~{since_user_chars // 1000}k chars of tool output since the last user message. "
            "Delegate reading/investigation to a `research` subagent (`flash`/`flash_lite`) or Gemini worker instead."
        )
    if code_read_hit and now - float(st.get("read_at") or 0) >= READ_GAP:
        st["read_at"] = now
        notes.append(
            "You are reading code files directly. Delegate codebase reading/triage to `research` (`flash`) or a worker; keep orchestrator context to verdicts, board, landings, and Anita."
        )
    if recent_polls >= 3 and now - float(st.get("poll_at") or 0) >= POLL_GAP:
        st["poll_at"] = now
        notes.append(
            "Avoid polling `manage_task status` in a loop: end the turn with `schedule(..., TimerCondition: 'any')` and let reactive wakeup notify you."
        )

    if notes or changed:
        _save_state(state_path, st)
    if not notes:
        return {}
    return {"injectSteps": [{"systemMessage": {"systemMessage": " ".join(notes)}}]}


def stop(orch, data):
    sid = data.get("conversationId") or ""
    if not sid:
        return {}
    if (data.get("terminationReason") or "") != "NO_TOOL_CALL":
        return {}
    if data.get("continuationActive") or int(data.get("executionNum") or 0) >= 1:
        return {}

    # Only run orchestrator Stop guards for the active trainworld orchestrator session.
    if not any(p == orch.FLOOR_PROJECT and sid in oline for p, _, oline, _, _ in orch.handoffs()):
        return {}

    # 1. Low-disk guard (< 30 GB free -> clear to >= 60 GB, and NEVER nudge spawning new trees).
    try:
        free_gb = shutil.disk_usage(str(MAPS)).free / (1 << 30)
    except OSError:
        free_gb = 999.0
    if free_gb < DISK_WARN_GB:
        return {
            "decision": "continue",
            "reason": (
                f"LOW DISK: C: has only {free_gb:.1f} GB free (under {DISK_WARN_GB:.0f} GB). "
                f"Do NOT start new worktrees; clear rebuildable caches, finished trees, and old TEMP scratch "
                f"to at least {DISK_TARGET_GB:.0f} GB free (notes/T-4088.md)."
            ),
        }

    # 2. Context cycling guard (mirrors Claude's 200k early check and 500k handoff point).
    tokens = _agy_context_tokens(data.get("transcriptPath") or "")
    if tokens >= CYCLE_AT:
        band = tokens // BAND
        state = orch.STATE_DIR / f"{sid}.agy-cycle.txt"
        try:
            warned = int(state.read_text())
        except (OSError, ValueError):
            warned = 0
        if band > warned:
            orch.STATE_DIR.mkdir(parents=True, exist_ok=True)
            state.write_text(str(band))
            return {
                "decision": "continue",
                "reason": (
                    f"Context is at {tokens // 1000}k tokens (past the ~450k cycling point). "
                    "Finish anything mid-landing, bring notes/handoff.md current, and hand off to a fresh "
                    "Antigravity orchestrator (or /compact per Anita's preference)."
                ),
            }
    elif tokens >= EARLY_AT:
        state = orch.STATE_DIR / f"{sid}.agy-early.txt"
        if not state.exists():
            orch.STATE_DIR.mkdir(parents=True, exist_ok=True)
            state.write_text("1")
            return {
                "decision": "continue",
                "reason": (
                    f"Context is at {tokens // 1000}k tokens (early check). Stay light: verdict lines only, "
                    "short briefs, delegate investigations, commit once per round."
                ),
            }

    # 3. Agent floor / Up next / quiet-agent check (reused from Claude's orchestrator.py).
    blocked = orch.floor_block({"session_id": sid})
    if not blocked or blocked.get("decision") != "block":
        return {}

    reason = blocked.get("reason") or ""
    reason = reason.replace(
        "tasks.py launch, then Agent",
        "brief.py + tasks.py launch + gemini_agent.py run",
    )
    return {"decision": "continue", "reason": reason}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}

    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    out = _default_pre_decision(data) if cmd == "pre-tool-use" else {}
    t0 = time.time()
    err = None
    orch = None
    try:
        orch = _load_orch()
        if cmd == "session-start":
            out = session_start(orch, data)
        elif cmd == "pre-invocation":
            out = pre_invocation(orch, data)
        elif cmd == "pre-tool-use":
            out = pre_tool_use(orch, data)
        elif cmd == "stop":
            out = stop(orch, data)
    except Exception as exc:
        err = exc
        if os.environ.get("ORCH_DEBUG"):
            raise
    if orch is not None and (cmd == "pre-tool-use" or err is not None):
        _log_hook(orch, cmd, data, out, t0, err)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
