"""Run a read-only GPT-6.3 Astra (Codex CLI) audit or review from the orchestrator.

    venv\\Scripts\\python.exe trainworld/tools/codex_audit.py "Audit ..."
    venv\\Scripts\\python.exe trainworld/tools/codex_audit.py --brief trainworld/notes/audit-brief.md --out trainworld/research/audit.md
    venv\\Scripts\\python.exe trainworld/tools/codex_audit.py --resume <thread-id> "Follow-up question..."

Runs the npm Codex CLI (`@openai/codex`) in Codex's native `read-only` sandbox on Anita's ChatGPT login, passing
`--ignore-user-config` and `--ignore-rules` so her Codex app config is untouched. Logs go to
`artifacts/trainworld/codex/logs/` and a usage-limit hit is recorded once in `artifacts/trainworld/codex/limit.json`
(self-expiring by `resets_at`). Exits 0 with a complete answer, 1 on failure or missing closing line (`--out` left
untouched), or 3 when Astra's usage limit is reached. Stdlib only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parents[1]) not in sys.path:
    sys.path.append(str(HERE.parents[1]))
import cores  # noqa: E402
import gemini_audit  # noqa: E402
import run_history  # noqa: E402
import twpaths  # noqa: E402
import worker_messages  # noqa: E402
import worker_models  # noqa: E402

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DEFAULT_MODEL = worker_models.cli_model("astra")
REVIEWER = (
    "You are a careful reviewer reading Anita's maps repository for the trainworld orchestrator. "
    "Read files and search with shell commands, change nothing, cite exact file paths and line numbers, "
    "and say when you are unsure.\n"
    + gemini_audit.SIMPLICITY
)


def codex_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "codex"


def limit_path():
    return codex_dir() / "limit.json"


def logs_dir():
    return codex_dir() / "logs"


def find_codex():
    """Return (node_bin, codex_js) for the npm Codex CLI; never codex.exe or .ps1/.cmd."""
    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found on PATH; cannot run npm Codex CLI")
    appdata = os.environ.get("APPDATA", "")
    codex_js = Path(appdata) / "npm" / "node_modules" / "@openai" / "codex" / "bin" / "codex.js" if appdata else None
    if not codex_js or not codex_js.is_file():
        shown = codex_js or "%APPDATA%\\npm\\node_modules\\@openai\\codex\\bin\\codex.js"
        raise SystemExit(f"npm Codex CLI not found at {shown}; install @openai/codex globally with npm")
    return node, str(codex_js)


def codex_cmd(node, codex_js, out_last, cwd, model=DEFAULT_MODEL, effort="medium", resume=None,
              sandbox="read-only", ignore_rules=True, write_dirs=(), trust_dir=None, read_only_paths=(), hook_cmd=None):
    """Build the `node codex.js exec ...` command; all Codex flags live here only."""
    shared = [
        "--json",
        "-o", str(out_last),
        "-m", model,
        "--ignore-user-config",
    ]
    if ignore_rules:
        shared.append("--ignore-rules")
    shared += [
        "--skip-git-repo-check",
        "-c", 'approval_policy="never"',
    ]
    if effort:
        shared += ["-c", f'model_reasoning_effort="{effort}"']
    shared += ["-c", 'windows.sandbox="elevated"']
    if hook_cmd:
        command = json.dumps(hook_cmd, ensure_ascii=False)
        shared += ["-c", 'hooks.PostToolUse=[{hooks=[{type="command",command=' + command + ',timeout=10}]}]',
                   "--dangerously-bypass-hook-trust"]
    if trust_dir is not None:
        shared += ["-c", f"projects={{'{str(trust_dir)}'={{trust_level=\"trusted\"}}}}"]
    use_profile = bool(read_only_paths or write_dirs)
    if use_profile:
        # sandbox_mode and default_permissions cannot both be set (Codex 0.177.3); the profile extends :workspace.
        # Absolute keys avoid Codex creating stub folders in extra write roots (T-6242).
        fs = [f'{json.dumps(str(Path(cwd) / p))}="read"' for p in read_only_paths]
        fs += [f'{json.dumps(str(d))}="write"' for d in write_dirs]
        entries = ", ".join(fs)
        shared += [
            "-c", 'default_permissions="astra"',
            "-c", f'permissions.astra={{extends=":workspace", filesystem={{{entries}}}}}',
        ]
    if resume:
        extra = [] if use_profile else ["-c", f'sandbox_mode="{sandbox}"']
        return [node, codex_js, "exec", "resume", *shared, *extra, resume, "-"]
    extra = [] if use_profile else ["-s", sandbox]
    return [node, codex_js, "exec", *shared, *extra, "-C", str(cwd), "-"]


def run_codex(cmd, prompt, cwd, events_path, stderr_path, timeout_sec):
    """Run Codex with prompt on stdin and output to files (not pipes, so sandbox-setup helpers cannot hang wait)."""
    with tempfile.TemporaryFile() as fin, open(events_path, "wb") as fout, open(stderr_path, "wb") as ferr:
        fin.write(prompt.encode("utf-8"))
        fin.seek(0)
        proc = subprocess.Popen(
            cmd,
            stdin=fin,
            stdout=fout,
            stderr=ferr,
            cwd=str(cwd),
            creationflags=CREATE_NO_WINDOW,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
            return rc, False
        except subprocess.TimeoutExpired:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
            )
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            return 1, True


def read_events(path):
    """Parse Codex --json JSONL events for thread_id, turn token usage, error messages, and turn completion."""
    thread_id = ""
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    errors = []
    completed = False
    if not Path(path).is_file():
        return {"thread_id": thread_id, "usage": usage, "errors": errors, "completed": completed}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "thread.started" and ev.get("thread_id"):
            thread_id = str(ev["thread_id"])
        elif etype == "turn.started":
            completed = False
        elif etype == "turn.completed":
            completed = True
            u = ev.get("usage")
            if isinstance(u, dict):
                for k in usage:
                    if isinstance(u.get(k), (int, float)):
                        usage[k] += int(u[k])
        elif etype in ("error", "turn.failed"):
            if etype == "turn.failed":
                completed = False
            msg = ev.get("message") or (ev.get("error") or {}).get("message") or ""
            if msg:
                errors.append(str(msg))
    return {"thread_id": thread_id, "usage": usage, "errors": errors, "completed": completed}


def _token_count_event(ev):
    if not isinstance(ev, dict):
        return None
    if ev.get("type") == "token_count":
        return ev
    payload = ev.get("payload")
    if isinstance(payload, dict) and payload.get("type") == "token_count":
        return payload
    return None


REFUSAL_MARKS = (cores.SANDBOX_REFUSED, twpaths.WRITE_REFUSED)
CODEX_REJECTED = ("rejected by user approval settings", "rejected: blocked by policy")
ACCESS_DENIED = re.compile(
    r"\b(?:Access to the path (?P<path>.+?) is denied|Access is denied|Permission denied|PermissionError|EACCES)\b",
    re.IGNORECASE,
)


def _refused_command(item):
    if item.get("type") != "CommandExecution" or item.get("status") != "failed":
        return None
    output = item.get("aggregated_output") or ""
    denied = ACCESS_DENIED.search(output)
    if not denied and not any(mark in output for mark in REFUSAL_MARKS):
        return None
    command = item.get("command") or ""
    if isinstance(command, list):
        command = " ".join(command)
    command = command.partition("powershell.exe -Command ")[2] or command
    if denied:
        path = denied["path"]
        if not path:
            line = output[denied.end():].partition("\n")[0]
            quoted = re.search(r"""['"](.+?)['"]""", line)
            path = quoted[1] if quoted else None
        if path:
            return worker_messages.call_preview(command, path.strip("'\""))
    return command


def _refused_call(payload, inputs):
    kind = payload.get("type")
    call_id = payload.get("call_id")
    if kind == "item_completed":
        return _refused_command(payload.get("item") or {})
    elif kind in ("custom_tool_call", "function_call"):
        inputs[call_id] = payload.get("input") or payload.get("arguments") or payload.get("name")
    elif kind in ("custom_tool_call_output", "function_call_output"):
        source = inputs.pop(call_id, None)
        output = payload.get("output")
        if isinstance(output, list):
            output = "".join(part.get("text", "") for part in output if isinstance(part, dict))
        if (isinstance(output, str) and output.startswith(("Script error:", "exec_command failed: CreateProcess"))
                and any(mark in output for mark in CODEX_REJECTED)):
            return source or call_id or "unknown call"


def read_rollout_stats(thread_id, sessions_root=None, *, since=None):
    """Read thread-wide usage and the calls refused since this run started."""
    if not thread_id or any(c in thread_id for c in ("/", "\\", "*", "..")):
        return None
    root = Path(sessions_root) if sessions_root is not None else (Path.home() / ".codex" / "sessions")
    if not root.is_dir():
        return None
    matches = sorted(root.glob(f"*/*/*/rollout-*-{thread_id}.jsonl"))
    if not matches:
        return None
    last_rl = None
    max_tokens = 0
    final_tokens = 0
    calls = 0
    refused, inputs = [], {}
    start = run_history.iso_epoch(since) if since else None
    for line in matches[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        tok_ev = _token_count_event(ev)
        if tok_ev is None:
            payload = ev.get("payload") if isinstance(ev, dict) else None
            if isinstance(payload, dict) and (call := _refused_call(payload, inputs)):
                stamp = run_history.iso_epoch(ev.get("timestamp"))
                if start is None or (stamp is not None and stamp >= start):
                    refused.append(worker_messages.call_preview(call))
            continue
        calls += 1
        info = tok_ev.get("info")
        if isinstance(info, dict):
            ltu = info.get("last_token_usage")
            if isinstance(ltu, dict) and isinstance(ltu.get("total_tokens"), (int, float)):
                t = int(ltu["total_tokens"])
                max_tokens = max(max_tokens, t)
                final_tokens = t
        rl = tok_ev.get("rate_limits")
        if isinstance(rl, dict):
            last_rl = rl
    return {"rate_limits": last_rl, "tokens": max_tokens, "final": final_tokens, "calls": calls, "refused": refused}


def read_rollout(thread_id, sessions_root=None):
    """Read the last `rate_limits` dict from this run's Codex rollout JSONL, or None if unavailable."""
    stats = read_rollout_stats(thread_id, sessions_root=sessions_root)
    return stats["rate_limits"] if stats is not None else None


def format_rate_limits(rate_limits):
    if not isinstance(rate_limits, dict):
        return ""
    parts = []
    primary = rate_limits.get("primary")
    if isinstance(primary, dict) and primary.get("used_percent") is not None:
        s = f"5-hour window {primary['used_percent']:.0f}% used"
        if isinstance(primary.get("resets_at"), (int, float)):
            s += f", resets {time.strftime('%H:%M', time.localtime(primary['resets_at']))}"
        parts.append(s)
    secondary = rate_limits.get("secondary")
    if isinstance(secondary, dict) and secondary.get("used_percent") is not None:
        parts.append(f"week {secondary['used_percent']:.0f}%")
    return "; ".join(parts)


def detect_limit(events_info, rate_limits, stderr_text=""):
    """Return limit record dict if this run hit Astra's usage limit, else None."""
    msgs = list(events_info.get("errors") or [])
    if stderr_text and "usage limit" in stderr_text.lower() and not msgs:
        msgs.append(stderr_text.strip())
    msg_hit = next((m for m in msgs if "usage limit" in m.lower()), "")
    reached = (rate_limits or {}).get("rate_limit_reached_type") if isinstance(rate_limits, dict) else None
    if not msg_hit and reached is None:
        return None

    resets_at = None
    window = ""
    if isinstance(rate_limits, dict):
        at_100 = []
        for key, label in (("primary", "5-hour window"), ("secondary", "weekly window")):
            w = rate_limits.get(key)
            if isinstance(w, dict) and isinstance(w.get("resets_at"), (int, float)):
                if (w.get("used_percent") or 0) >= 100:
                    at_100.append((w["resets_at"], label))
        if at_100:
            resets_at, window = max(at_100, key=lambda item: item[0])
        elif reached is not None:
            rlow = str(reached).lower()
            pick = "secondary" if ("week" in rlow or "secondary" in rlow) else "primary"
            w = rate_limits.get(pick)
            if isinstance(w, dict) and isinstance(w.get("resets_at"), (int, float)):
                resets_at = w["resets_at"]
                window = "weekly window" if pick == "secondary" else "5-hour window"

    resets_text = None
    if resets_at is None:
        m = re.search(r"try again[^.\n]*", msg_hit, re.IGNORECASE)
        resets_text = m.group(0).strip() if m else (msg_hit.strip() or "unknown reset time")
        window = window or "usage limit"

    return {
        "resets_at": int(resets_at) if resets_at is not None else None,
        "resets_text": resets_text,
        "window": window,
        "message": msg_hit or (f"rate_limit_reached_type={reached}" if reached is not None else ""),
        "recorded_at": int(time.time()),
    }


def format_limit_line(info, path=None):
    window = info.get("window") or "usage limit"
    resets_at = info.get("resets_at")
    if isinstance(resets_at, (int, float)):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(resets_at))
        return f"Astra's usage limit is reached until {when} ({window}); start no Astra work until then"
    when = info.get("resets_text") or info.get("message") or "unknown reset time"
    p = path or limit_path()
    return f"Astra's usage limit is reached ({when}; {window}); start no Astra work until then (delete {p} to clear)"


def record_limit(info, path=None):
    p = Path(path) if path is not None else limit_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    return p


def limit_until(now=None, path=None):
    """Return the stop message if limit.json is still active, else None (expired limits need no repair)."""
    p = Path(path) if path is not None else limit_path()
    if not p.is_file():
        return None
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(info, dict):
        return None
    resets_at = info.get("resets_at")
    if isinstance(resets_at, (int, float)):
        t_now = time.time() if now is None else now
        if resets_at > t_now:
            return format_limit_line(info, p)
        return None
    return format_limit_line(info, p)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="Audit prompt text (or use --brief)")
    ap.add_argument("--brief", help="Path to a markdown/text brief file")
    ap.add_argument("--out", help="Write the answer to this file and print a short status line")
    ap.add_argument("--resume", help="Continue a previous Codex thread ID")
    ap.add_argument("--model", default=DEFAULT_MODEL, type=worker_models.cli_model, help=f"Codex model (default {DEFAULT_MODEL})")
    ap.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    ap.add_argument("--timeout", default="30m", type=gemini_audit.minutes, help="whole run, e.g. 30m (default)")
    ap.add_argument("--cwd", help="Working directory (defaults to current directory)")
    a = ap.parse_args(argv)

    prompt = a.prompt or ""
    if a.brief:
        brief_text = Path(a.brief).read_text(encoding="utf-8")
        prompt = f"{brief_text}\n\n{prompt}".strip() if prompt else brief_text
    if not prompt:
        ap.error("provide a prompt or --brief <file>")
    if not a.resume:
        prompt = f"{REVIEWER}\n\n{prompt}"
    prompt = gemini_audit.ask_to_close(prompt)

    blocked = limit_until()
    if blocked:
        sys.stderr.write(blocked + "\n")
        return 3

    node, codex_js = find_codex()
    cwd = Path(a.cwd) if a.cwd else Path.cwd()
    ldir = logs_dir()
    ldir.mkdir(parents=True, exist_ok=True)
    stem = f"audit-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    log = ldir / f"{stem}.log"
    out_last = ldir / f"{stem}-last.md"
    stderr_log = ldir / f"{stem}-stderr.log"

    cmd = codex_cmd(node, codex_js, out_last, cwd, model=a.model, effort=a.effort, resume=a.resume)
    t0 = time.time()
    rc, timed_out = run_codex(cmd, prompt, cwd, log, stderr_log, a.timeout * 60)
    elapsed_min = (time.time() - t0) / 60.0

    events_info = read_events(log)
    thread_id = events_info["thread_id"] or a.resume or ""
    rate_limits = read_rollout(thread_id)
    u = events_info["usage"]
    rate_str = format_rate_limits(rate_limits)
    summary = (
        f"thread {thread_id or 'unknown'}, {elapsed_min:.1f}m, "
        f"tokens {u['input_tokens']} in ({u['cached_input_tokens']} cached) / {u['output_tokens']} out"
    )
    if rate_str:
        summary += f"; {rate_str}"
    summary += f"; log {log}"
    sys.stderr.write(summary + "\n")
    with open(log, "a", encoding="utf-8", newline="\n") as f:
        f.write(summary + "\n")

    stderr_text = stderr_log.read_text(encoding="utf-8", errors="replace") if stderr_log.is_file() else ""
    hit = detect_limit(events_info, rate_limits, stderr_text)
    if hit is not None:
        lp = record_limit(hit)
        sys.stderr.write(format_limit_line(hit, lp) + "\n")
        return 3

    if timed_out:
        sys.stderr.write(f"Astra timed out after {a.timeout:.0f}m (thread {thread_id or 'unknown'})\n")
        return 1

    raw = out_last.read_text(encoding="utf-8", errors="replace") if out_last.is_file() else ""
    answer = gemini_audit.closed_answer(raw)
    if rc != 0 or answer is None:
        why = f"codex exited {rc}" if rc != 0 else "no closing line"
        if events_info["errors"]:
            why += ": " + events_info["errors"][-1]
        sys.stderr.write(
            f"Astra gave no complete answer ({why}; thread {thread_id or 'unknown'}). "
            f"Last words: {raw[-800:]}\n"
        )
        return 1

    text = answer + "\n"
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {out_path} ({len(text.splitlines())} lines)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
