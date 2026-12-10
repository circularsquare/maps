"""Persistent orchestrator messages for the trainworld board (T-5167). Run from the maps root:

  venv\\Scripts\\python.exe trainworld/tools/tell.py send "<msg>" [--need] [--title "..."] [--from <orch>]
  venv\\Scripts\\python.exe trainworld/tools/tell.py list [--unread] [--need] [--json]
  venv\\Scripts\\python.exe trainworld/tools/tell.py read <id> [<id> ...] [--by <who>]
  venv\\Scripts\\python.exe trainworld/tools/tell.py read --all [--by <who>]

Append-only JSONL at trainworld/notes/orch-messages.jsonl:
  message: {"id": "m-YYYY-MM-DD-N", "at": "<ISO UTC>", "from": "<orch>", "title": "...", "text": "...", "need": false, "role"?: "..."}
  read:    {"read": "<id>", "at": "<ISO UTC>", "by": "<who>"}

Nothing ever rewrites or truncates the file. serve.py imports state() and mark_read() from here so the
CLI and the board share one implementation. --root <dir> runs on another copy of trainworld/ (for testing).
"""
import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from filelock import FileLock
import inbox  # noqa: E402

ID_RE = re.compile(r"^m-(\d{4}-\d{2}-\d{2})-(\d+)$")
READ_TTL_HOURS = 4
READ_TTL_SECONDS = READ_TTL_HOURS * 3600


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts):
    if not ts:
        return None
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def messages_path(root):
    return Path(root) / "notes" / "orch-messages.jsonl"


def lock_path(path):
    p = Path(path)
    return p.with_name(p.stem + ".lock")


def locked(path):
    lp = lock_path(path)
    return FileLock(lp, err=RuntimeError, message=f"{lp} is held; if no tell.py is running, delete it")


def read_rows(path):
    """Parse append-only JSONL; skip missing file or half-written lines."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except FileNotFoundError:
        pass
    return rows


def state(path, now=None, include_expired=False):
    """Return {"messages": [...], "unread": int, "need_unread": int, "total": int}.

    Messages are sorted with all unread first (oldest at top), then all read below (oldest at top).
    Read messages are filtered out once READ_TTL_HOURS (4 h) have passed since read_at, unless
    include_expired is True.
    """
    rows = read_rows(path)
    read_by = {}
    msgs = []
    seen = set()
    for r in rows:
        if "read" in r:
            rid = str(r["read"])
            read_by.setdefault(rid, {"at": r.get("at"), "by": r.get("by", "")})
            continue
        mid = r.get("id")
        if not mid or str(mid) in seen:
            continue
        mid = str(mid)
        seen.add(mid)
        msgs.append({
            "id": mid,
            "at": str(r.get("at") or ""),
            "from": str(r.get("from") or "orchestrator"),
            "title": str(r.get("title") or ""),
            "text": str(r.get("text") or ""),
            "need": bool(r.get("need")),
        })
    now_dt = now if now is not None else datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    unread_msgs = []
    read_msgs = []
    need_unread = 0
    for idx, m in enumerate(msgs):
        rm = read_by.get(m["id"])
        m["read"] = rm is not None
        m["read_at"] = rm["at"] if rm else None
        if not m["read"]:
            if m["need"]:
                need_unread += 1
            unread_msgs.append((m["at"], idx, m))
        else:
            if not include_expired:
                rt = _parse_iso(m["read_at"])
                if rt is not None and (now_dt - rt).total_seconds() >= READ_TTL_SECONDS:
                    continue
            read_msgs.append((m["at"], idx, m))
    unread_msgs.sort(key=lambda item: (item[0], item[1]))
    read_msgs.sort(key=lambda item: (item[0], item[1]))
    out = [item[2] for item in unread_msgs] + [item[2] for item in read_msgs]
    return {"messages": out, "unread": len(unread_msgs), "need_unread": need_unread, "total": len(out)}


def _append_lines(path, records):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _next_id(rows, day):
    top = 0
    for r in rows:
        m = ID_RE.match(str(r.get("id") or ""))
        if m and m.group(1) == day:
            top = max(top, int(m.group(2)))
    return f"m-{day}-{top + 1}"


def default_sender(root):
    try:
        live = json.loads((Path(root) / "notes" / "board-live.json").read_text(encoding="utf-8"))
        orch = str(live.get("orchestrator") or "").strip()
        if orch:
            return orch
    except (OSError, ValueError):
        pass
    return "orchestrator"


def send_message(path, text, title="", need=False, sender="orchestrator", role=None):
    text = str(text or "").strip()
    if not text:
        raise ValueError("message text is empty")
    title = str(title or "").strip()
    sender = str(sender or "orchestrator").strip() or "orchestrator"
    with locked(path):
        rows = read_rows(path)
        mid = _next_id(rows, date.today().isoformat())
        rec = {
            "id": mid,
            "at": now_iso(),
            "from": sender,
            "title": title,
            "text": text,
            "need": bool(need),
        }
        if role:
            rec["role"] = role
        _append_lines(path, [rec])
    return rec


def mark_read(path, ids=None, by="anita"):
    """Mark specific message ids (or all unread if ids is None) as read.
    Returns (marked_ids, missing_ids)."""
    with locked(path):
        st = state(path, include_expired=True)
        by_id = {m["id"]: m for m in st["messages"]}
        if ids is None:
            targets = [m["id"] for m in st["messages"] if not m["read"]]
            missing = []
        else:
            targets = []
            missing = []
            seen = set()
            for raw in ids:
                mid = str(raw)
                if mid in seen:
                    continue
                seen.add(mid)
                if mid not in by_id:
                    missing.append(mid)
                elif not by_id[mid]["read"]:
                    targets.append(mid)
        if targets:
            ts = now_iso()
            _append_lines(path, [{"read": mid, "at": ts, "by": by} for mid in targets])
    return targets, missing


def cmd_send(root, a):
    sender = a.sender or default_sender(root)
    if a.file:
        text = Path(a.file).read_text(encoding="utf-8")
    elif a.message is not None:
        text = a.message
    else:
        sys.stderr.write("tell.py send: provide a message or --file <path>\n")
        return 2
    roles = inbox.session_roles(root)
    role = roles[0] if roles else None
    try:
        rec = send_message(messages_path(root), text, title=a.title or "", need=a.need, sender=sender, role=role)
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    tag = " [needs you]" if rec["need"] else ""
    head = f" {rec['title']}" if rec["title"] else ""
    print(f"{rec['id']}: sent{tag}{head}")
    return 0


def cmd_list(root, a):
    st = state(messages_path(root))
    msgs = st["messages"]
    if a.unread:
        msgs = [m for m in msgs if not m["read"]]
    if a.need:
        msgs = [m for m in msgs if m["need"]]
    if a.json:
        print(json.dumps({"messages": msgs, "unread": st["unread"], "need_unread": st["need_unread"], "total": st["total"]},
                         ensure_ascii=False))
        return 0
    if not msgs:
        print("no unread messages" if a.unread else "no messages")
        return 0
    for m in msgs:
        status = "read" if m["read"] else "UNREAD"
        need = " [NEED]" if m["need"] else ""
        title = f"{m['title']} — " if m["title"] else ""
        snippet = m["text"].replace("\n", " ")
        print(f"{m['id']} [{status}]{need} ({m['at']}, {m['from']}) {title}{snippet}")
    return 0


def cmd_read(root, a):
    if a.all:
        ids = None
    elif a.ids:
        ids = a.ids
    else:
        print("read needs at least one <id> or --all", file=sys.stderr)
        return 1
    try:
        marked, missing = mark_read(messages_path(root), ids, by=a.by)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if missing:
        print(f"unknown message id: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not marked:
        print("already read")
    else:
        print(f"marked {len(marked)} read: {', '.join(marked)}")
    return 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_send = sub.add_parser("send", help="append a new orchestrator message")
    p_send.add_argument("message", nargs="?", default=None, help="message text (or pass --file)")
    p_send.add_argument("--file", default="", help="read markdown message text from a UTF-8 file")
    p_send.add_argument("--need", action="store_true", help="mark as needing Anita's attention")
    p_send.add_argument("--title", default="", help="short optional heading")
    p_send.add_argument("--from", dest="sender", default=None, help="orchestrator name")

    p_list = sub.add_parser("list", help="list messages (unread oldest-first, then recent read oldest-first)")
    p_list.add_argument("--unread", action="store_true", help="only unread messages")
    p_list.add_argument("--need", action="store_true", help="only messages marked --need")
    p_list.add_argument("--json", action="store_true", help="output JSON")

    p_read = sub.add_parser("read", help="mark message(s) as read")
    p_read.add_argument("ids", nargs="*", help="message id(s)")
    p_read.add_argument("--all", action="store_true", help="mark all unread messages as read")
    p_read.add_argument("--by", default="anita", help="who marked them read")

    a = ap.parse_args(argv)
    fn = {"send": cmd_send, "list": cmd_list, "read": cmd_read}[a.cmd]
    return fn(a.root, a)


if __name__ == "__main__":
    sys.exit(main())
