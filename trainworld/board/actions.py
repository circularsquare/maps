"""Her board actions (trainworld/notes/board-inbox.jsonl): pending state, owner routing, and direct announcements (T-6034).

serve.py appends her actions to board-inbox.jsonl and notifies an Announcer here, which sends [board, automatic]
messages through tools/inbox.py to the owning orchestrator without any session polling. Must stay Python 3.9
stdlib-only (serve.py runs under system Python 3.9).
"""
import datetime as dt
import json
import os
import sys
import threading
import time
from pathlib import Path

HOME = Path(os.path.abspath(__file__)).parents[1]
TOOLS = str(HOME / "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import inbox  # noqa: E402
import tasks  # noqa: E402
import tell  # noqa: E402

QUIET_S = 180
REPEAT_S = 900
IMMEDIATE_REASONS = {
    "send-now": "send now",
    "pad-send": "scratch pad",
    "orch-reply": "orch reply",
}
PENDING_CMD = r"venv\Scripts\python.exe trainworld/board/watch.py pending"


def rows(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue                 # a line still being written
                if isinstance(obj, dict):
                    out.append(obj)
    except FileNotFoundError:
        pass
    return out


def when(stamp):
    try:
        return dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def state(path):
    """(pending (unhandled) actions, time of her last line, time of her last Send now)"""
    rs = rows(path)
    handled = {str(r["handled"]) for r in rs if "handled" in r}
    pending, last, sent = [], None, None
    for r in rs:
        if "handled" in r and r.get("by") != "anita":
            continue                         # the orchestrator's marks are not her activity
        t = when(r.get("at"))
        if t:
            last = max(last or t, t)
        if r.get("type") == "send-now":
            sent = t
        elif "id" in r and str(r["id"]) not in handled:
            pending.append(r)
    return pending, last, sent


def append(path, obj):
    obj["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _load_asks(root):
    roles = {}
    notes = Path(root) / "notes"
    for r in rows(notes / "asks-log.jsonl"):
        if r.get("event") == "add" and r.get("id"):
            roles[str(r["id"])] = r.get("role")
    try:
        raw = (notes / "asks.json").read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw else []
        if isinstance(data, list):
            for a in data:
                if isinstance(a, dict) and a.get("id"):
                    roles[str(a["id"])] = a.get("role")
    except (OSError, ValueError):
        pass
    return roles


def _load_messages(root):
    roles = {}
    for r in tell.read_rows(Path(root) / "notes" / "orch-messages.jsonl"):
        if "read" not in r and r.get("id"):
            roles[str(r["id"])] = r.get("role")
    return roles


def owner_context(root):
    """Read TASKS.md heads, asks roles and orch-messages roles once per announcement or listing."""
    try:
        heads = tasks.open_heads(tasks.Root(str(root)))
    except OSError:
        heads = {}
    return heads, _load_asks(root), _load_messages(root)


def owner(action, heads, asks, messages):
    """'world' when the thing this action names belongs to world data, else 'main'."""
    ask = action.get("ask")
    if ask and asks.get(str(ask)) == "world":
        return "world"
    reply_to = action.get("reply_to")
    if reply_to and messages.get(str(reply_to)) == "world":
        return "world"
    tid = action.get("task")
    if tid and tid in heads and tasks.world_task(heads[tid]):
        return "world"
    line = action.get("line")
    if line and line in tasks.WORLD_LINES:
        return "world"
    return "main"


ROLE_PAIRS = {"world": ("world", "main"), "main": ("main", "world")}


def task_roles(root, task):
    """(owner, fallback) role pair for a task id or comma-separated ids: world if any is world, else main."""
    ids = [t.strip() for t in str(task or "").split(",") if t.strip()]
    if ids:
        ctx = owner_context(root)
        if any(owner({"task": tid}, *ctx) == "world" for tid in ids):
            return ROLE_PAIRS["world"]
    return ROLE_PAIRS["main"]


class Announcer:
    """Coalesce board inbox posts and send [board, automatic] direct messages to the owning orchestrator."""

    def __init__(self, inbox_path, root, timer=threading.Timer):
        self.inbox = Path(inbox_path)
        self.root = Path(root)
        self._timer_cls = timer
        self._lock = threading.Lock()
        self._quiet = None
        self._repeat = None

    def _start_timer(self, delay, fn):
        t = self._timer_cls(delay, fn)
        if hasattr(t, "daemon"):
            t.daemon = True
        t.start()
        return t

    def posted(self, row):
        try:
            kind = row.get("type") if isinstance(row, dict) else None
            with self._lock:
                if self._quiet is not None:
                    self._quiet.cancel()
                    self._quiet = None
                if kind in IMMEDIATE_REASONS:
                    why = IMMEDIATE_REASONS[kind]
                    self._quiet = self._start_timer(0, lambda w=why: self.announce(w))
                else:
                    why = f"idle {QUIET_S // 60} min"
                    self._quiet = self._start_timer(QUIET_S, lambda w=why: self.announce(w))
        except Exception as e:  # noqa: BLE001 (must never raise into serve.py)
            print(f"board actions posted failed ({type(e).__name__}: {e})", flush=True)

    def started(self):
        self.announce("server start")

    def announce(self, why):
        try:
            with self._lock:
                if self._repeat is not None:
                    self._repeat.cancel()
                    self._repeat = None
            pending = state(self.inbox)[0]
            if not pending:
                return
            ctx = owner_context(self.root)
            by_owner = {"world": [], "main": []}
            for r in pending:
                by_owner[owner(r, *ctx)].append(str(r["id"]))
            delivered = False
            for role, roles in ROLE_PAIRS.items():
                ids = by_owner[role]
                if not ids:
                    continue
                text = (f"[board, automatic] batch ready ({why}): {len(ids)} pending: "
                        f"{', '.join(ids)} | {PENDING_CMD}")
                if inbox.send(text, tw=self.root, roles=roles) is not None:
                    delivered = True
            if delivered and state(self.inbox)[0]:
                repeat_why = f"still unhandled after {REPEAT_S // 60} min"
                with self._lock:
                    if self._repeat is not None:
                        self._repeat.cancel()
                    self._repeat = self._start_timer(REPEAT_S, lambda w=repeat_why: self.announce(w))
        except Exception as e:  # noqa: BLE001 (must never raise into serve.py)
            print(f"board actions announce failed ({type(e).__name__}: {e})", flush=True)
