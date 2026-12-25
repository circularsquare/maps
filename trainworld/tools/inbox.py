"""Direct messages to the active orchestrator's Claude Code named pipe (T-6002).

Each orchestrator records its own pipe and token into %USERPROFILE%\\.trainworld-inbox\\inbox-<role>.json (outside
the maps root so no worktree link reaches it) when it runs `handoff.py status`, `reports.py show`, or
`rebuildq.py` (`status` without `--json`, `add`). `send(text)` tries the world-data
orchestrator's inbox first, then the trainworld orchestrator's (skipping any inbox whose sid no longer matches the
handoff file), and appends to inbox-unsent.jsonl if both fail; the next `record()` flushes that backlog.
"""
import datetime
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
sys.path.insert(0, str(HERE))
import shared_lock  # noqa: E402
import twpaths  # noqa: E402

BACKLOG_HEAD = "[inbox, automatic] unsent messages:"
ROLES_ORDER = ("world", "main")
NAMES = {"world": "world-data", "main": "trainworld"}
FALLBACK_NOTE = "the {} orchestrator's inbox did not answer; pass it on if it isn't yours"
INBOX_DIR_NAME = ".trainworld-inbox"
PIPE_PREFIX = "\\\\.\\pipe\\"


def inbox_dir(tw=None):
    """Where inbox files live: %USERPROFILE%\\.trainworld-inbox\\ in live use, or inside the test root under tests."""
    if os.environ.get(twpaths.OVERRIDE) or twpaths.in_test():
        return Path(tw if tw is not None else twpaths.main()) / INBOX_DIR_NAME
    home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    return Path(home) / INBOX_DIR_NAME


def _inbox_path(role, tw):
    return inbox_dir(tw) / f"inbox-{role}.json"


def _unsent_path(tw):
    return inbox_dir(tw) / "inbox-unsent.jsonl"


def _sending_path(tw):
    return inbox_dir(tw) / "inbox-unsent.sending"


def _valid_pipe(pipe):
    return isinstance(pipe, str) and pipe.startswith(PIPE_PREFIX)


def _payload(token, text):
    return (json.dumps({"type": "auth", "token": token}) + "\n"
            + json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n").encode("utf-8")


def _post(pipe, token, text):
    """Write auth + user message to `pipe` in one write, retrying briefly on Windows ERROR_PIPE_BUSY."""
    if not _valid_pipe(pipe):
        raise OSError(f"refused non-pipe path: {pipe!r}")
    data = _payload(token, text)
    for attempt in range(3):
        try:
            with open(pipe, "r+b", buffering=0) as f:
                f.write(data)
            return
        except OSError as e:
            if getattr(e, "winerror", None) == 231 and attempt < 2:
                time.sleep(0.1)
                continue
            raise


def _next_orch():
    ops = str(HERE / "ops")
    if ops not in sys.path:
        sys.path.insert(0, ops)
    import next_orchestrator
    return next_orchestrator


def send(text, tw=None, roles=ROLES_ORDER, backlog=True):
    """Send `text` to the first live inbox in `roles` (skipping stale sids that no longer match the handoff file),
    else append to inbox-unsent.jsonl when `backlog` is True (otherwise return None). Never raises: on total failure,
    prints to stderr."""
    try:
        tw = Path(tw) if tw is not None else twpaths.main()
        no = _next_orch()
        for role in roles:
            try:
                active = no.orchestrator_session(role, tw)
                if not active:
                    continue
                rec = shared_lock.read_json(_inbox_path(role, tw))
                if rec.get("sid") != active:
                    continue
                pipe, token = rec["pipe"], rec["token"]
                if not pipe or not token:
                    continue
                msg = text if role == roles[0] else f"{text} | {FALLBACK_NOTE.format(NAMES.get(roles[0], roles[0]))}"
                _post(pipe, token, msg)
                return role
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if not backlog:
            return None
        idir = inbox_dir(tw)
        idir.mkdir(parents=True, exist_ok=True)
        with shared_lock.held("inbox", "inbox unsent", root=tw):
            entry = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "text": text}
            with open(_unsent_path(tw), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return None
    except Exception as e:  # noqa: BLE001 (must never mask the caller's error or lose the message silently)
        print(f"inbox.send failed ({type(e).__name__}: {e}): {text}", file=sys.stderr)
        return None


def _read_backlog_lines(path):
    lines = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.strip():
            continue
        try:
            lines.append(json.loads(raw)["text"])
        except (ValueError, KeyError, TypeError):
            lines.append(raw)
    return lines


def live_sessions(tw=None):
    """The session ids on both roles' Orchestrator lines (empty entries omitted)."""
    no = _next_orch()
    tw = Path(tw) if tw is not None else twpaths.main()
    return [sid for role in no.ROLES if (sid := no.orchestrator_session(role, tw))]


def session_roles(tw=None):
    """The roles whose Orchestrator line names this session (CLAUDE_CODE_SESSION_ID)."""
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID") or ""
    if not sid:
        return []
    no = _next_orch()
    tw = Path(tw) if tw is not None else twpaths.main()
    return [role for role in no.ROLES if no.orchestrator_session(role, tw) == sid]


def _same_record(path, sid, pipe, token):
    try:
        cur = shared_lock.read_json(path)
    except (OSError, ValueError):
        return False
    return (isinstance(cur, dict)
            and cur.get("sid") == sid and cur.get("pipe") == pipe and cur.get("token") == token)


def refresh(tw=None):
    """Record this session's inbox for every role whose Orchestrator line names it, skipping unchanged entries.
    Swallows every failure, imports included; returns the roles recorded for."""
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID") or ""
    pipe = os.environ.get("CLAUDE_CODE_MESSAGING_SOCKET") or ""
    token = os.environ.get("CLAUDE_CODE_MESSAGING_TOKEN") or ""
    if not (sid and pipe and token):
        return []
    try:
        tw = Path(tw) if tw is not None else twpaths.main()
        roles = session_roles(tw)
        if not roles:
            return []
        idir = inbox_dir(tw)
        data = None
        for role in roles:
            path = _inbox_path(role, tw)
            if _same_record(path, sid, pipe, token):
                continue
            if data is None:
                idir.mkdir(parents=True, exist_ok=True)
                rec = {"sid": sid, "pipe": pipe, "token": token,
                       "at": datetime.datetime.now().isoformat(timespec="seconds")}
                data = json.dumps(rec, indent=1, ensure_ascii=False) + "\n"
            shared_lock.write_atomic(path, data)
        return roles
    except Exception:  # noqa: BLE001 (must never fail or disturb a caller's command)
        return []


def record(tw=None):
    """Record this session's inbox for every role whose Orchestrator line names it, then flush inbox-unsent.jsonl
    outside the inbox lock. Returns any unsent backlog lines that could not be flushed (for handoff.py status)."""
    if not refresh(tw):
        return []
    pipe = os.environ.get("CLAUDE_CODE_MESSAGING_SOCKET") or ""
    token = os.environ.get("CLAUDE_CODE_MESSAGING_TOKEN") or ""
    tw = Path(tw) if tw is not None else twpaths.main()
    try:
        unsent, sending = _unsent_path(tw), _sending_path(tw)
        if not unsent.exists() and not sending.exists():
            return []
        # Move backlog to .sending under the lock, then send outside the lock so a slow pipe never blocks senders.
        with shared_lock.held("inbox", "inbox unsent", root=tw):
            if unsent.exists():
                if sending.exists():
                    with open(sending, "ab") as dst:
                        dst.write(unsent.read_bytes())
                    unsent.unlink(missing_ok=True)
                else:
                    os.replace(unsent, sending)
        if not sending.exists():
            return []
        lines = _read_backlog_lines(sending)
        if not lines:
            sending.unlink(missing_ok=True)
            return []
        try:
            _post(pipe, token, f"{BACKLOG_HEAD}\n" + "\n".join(lines))
        except OSError:
            return lines
        # Truncate before unlink so even if unlink fails on Windows, the backlog cannot be sent twice.
        try:
            sending.write_bytes(b"")
        except OSError:
            pass
        try:
            sending.unlink(missing_ok=True)
        except OSError:
            pass
        return []
    except OSError:
        return []


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Send a message to an orchestrator's inbox.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("send")
    s.add_argument("--role", choices=ROLES_ORDER, required=True)
    s.add_argument("text")
    a = ap.parse_args(argv)
    if a.cmd == "send":
        other = "main" if a.role == "world" else "world"
        sent = send(a.text, roles=(a.role, other))
        print(sent or "backlog")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
