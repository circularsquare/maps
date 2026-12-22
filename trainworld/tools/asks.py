r"""Open asks by command (T-3667). Run from the maps root:
  venv\Scripts\python.exe trainworld/tools/asks.py add --title "few words" --text "the whole question" --by <name> [--new <ids>]
add prints every earlier ask on the same subject with her answers and refuses (exit 1) until a rerun passes --new with
the newest five matching ids (comma-separated, all if fewer); with no match it files at once.
  venv\Scripts\python.exe trainworld/tools/asks.py answer <id> --note "what she said, or why it closed" [--by <name>]
  venv\Scripts\python.exe trainworld/tools/asks.py list [--full]
notes/asks.json is the board's list of asks that are not tasks: [{id, title, text, since, by, role?}], oldest first.
Ids are a-YYYY-MM-DD-N and are never reused: every add and answer is also appended to notes/asks-log.jsonl, and the
next N for a day is one past the highest seen in the file or the log. Nothing else edits asks.json.
--root <dir> runs on another copy of trainworld/ (default: the main tree's, tools/twpaths.py)."""
import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from filelock import FileLock
import inbox  # noqa: E402
import goals  # noqa: E402
import twpaths  # noqa: E402

ID =re.compile(r"^a-(\d{4}-\d{2}-\d{2})-(\d+)$")
LONG_WORD = re.compile(r"[a-z]{5,}")
TASK_ID = re.compile(r"T-\d+")


class Store:
    def __init__(self, root):
        self.root = root
        self.file = os.path.join(root, "notes", "asks.json")
        self.log = os.path.join(root, "notes", "asks-log.jsonl")
        self.lock = os.path.join(root, "notes", "asks.lock")

    def asks(self):
        if not os.path.exists(self.file):
            return []
        with open(self.file, encoding="utf-8") as f:
            raw = f.read().strip()
        data = json.loads(raw) if raw else []
        if not isinstance(data, list):
            raise SystemExit("asks.json is not a list; fix it by hand once")
        return data

    def save(self, asks):
        tmp = self.file + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(asks, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, self.file)

    def logged(self):
        out = []
        if os.path.exists(self.log):
            with open(self.log, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except ValueError:
                            pass
        return out

    def append(self, rec):
        with open(self.log, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def next_id(self, asks, day):
        top = 0
        for i in [a.get("id", "") for a in asks] + [e.get("id", "") for e in self.logged()]:
            m = ID.match(str(i))
            if m and m.group(1) == day:
                top = max(top, int(m.group(2)))
        return f"a-{day}-{top + 1}"


def locked(path):
    return FileLock(path, err=SystemExit, message=f"{path} is held; if no asks.py is running, delete it")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def answers(log):
    return (e for e in log if e.get("event") == "answer" and e.get("note", "").strip())


def asked_before(s, title, text):
    """Earlier asks on the same subject, newest first, as (id, line) pairs with her answer: a shared task id in the
    title or text, or two shared title words of 5+ letters."""
    log = s.logged()
    notes = {e.get("id"): e["note"] for e in answers(log)}
    words, tids = set(LONG_WORD.findall(title.lower())), set(TASK_ID.findall(f"{title} {text}"))
    hits = [e for e in log if e.get("event") == "add" and (
        tids & set(TASK_ID.findall(f"{e.get('title', '')} {e.get('text', '')}"))
        or len(words & set(LONG_WORD.findall(e.get("title", "").lower()))) >= 2)]
    return [(e.get("id", ""), f"  {e.get('id')} ({e.get('since', '')}) {e.get('title', '')}: {notes.get(e.get('id')) or 'still open'}")
            for e in reversed(hits)]


def cmd_add(s, a, source=""):
    with locked(s.lock):
        asks = s.asks()
        before = asked_before(s, a.title, a.text)
        if before:
            ids = list(dict.fromkeys(eid for eid, _ in before))[:5]
            if set(goals.split_ids(a.new or "")) != set(ids):
                lines = "\n".join(line for _, line in before)
                print(f"Asked before:\n{lines}\ndifferent question? rerun with --new {','.join(ids)}")
                return 1
        day = date.today().isoformat()
        aid = s.next_id(asks, day)
        entry = {"id": aid, "title": a.title.strip(), "text": a.text.strip() + source, "since": day, "by": a.by}
        roles = inbox.session_roles(s.root)
        if roles:
            entry["role"] = roles[0]
        asks.append(entry)
        s.append({"event": "add", "at": now(), **entry})
        s.save(asks)
    print(f"{aid}: added ({len(asks)} open)")
    return 0


def cmd_answer(s, a):
    with locked(s.lock):
        asks = s.asks()
        hit = next((x for x in asks if x.get("id") == a.id), None)
        if hit is None:
            print(f"{a.id}: not an open ask (answered already, or a wrong id); `asks.py list` shows the open ones")
            return 1
        event = {"event": "answer", "at": now(), "id": a.id, "title": hit.get("title", ""), "note": a.note, "by": a.by or ""}
        if getattr(a, "yes", None) is not None:
            ids = goals.split_ids(a.yes)
            try:
                catalog = goals.read_goals(s.root)
                goals.validate(catalog, ids)
            except ValueError as exc:
                print(exc)
                return 1
            if not a.note.strip():
                print("--yes needs her words in --note")
                return 1
            for gid in ids:
                if not re.search(rf"\b{re.escape(gid)}\b", f"{hit.get('title', '')} {hit.get('text', '')}"):
                    print(f"{a.id}: the ask does not name goal {gid}")
                    return 1
            event["goals_true"] = [{"id": gid, "sentence": catalog[gid].sentence} for gid in ids]
        asks = [x for x in asks if x is not hit]
        s.append(event)
        s.save(asks)
    print(f"{a.id}: answered, removed ({len(asks)} open)")
    return 0


def age(since):
    try:
        d = (date.today() - date.fromisoformat(since)).days
    except ValueError:
        return "?"
    return "today" if d == 0 else f"{d}d"


def cmd_list(s, a):
    asks = s.asks()
    if not asks:
        print("no open asks")
        return 0
    for x in sorted(asks, key=lambda x: x.get("since") or "9"):
        print(f"{x.get('id')} ({age(x.get('since', ''))}, {x.get('by', '')}) {x.get('title') or x.get('text', '')[:70]}")
        if a.full:
            print(f"    {x.get('text', '')}")
    return 0


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    p.add_argument("--title", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--by", required=True)
    # Accept a bare --new so an old-habit call still prints matches and exits 1 from cmd_add.
    p.add_argument("--new", nargs="?", const="",
                   help="comma-separated ids of the newest five matching earlier asks (all if fewer)")
    p = sub.add_parser("answer")
    p.add_argument("id")
    p.add_argument("--note", required=True)
    p.add_argument("--yes", help="goals she explicitly confirmed, e.g. T5,L2 (quote her in --note)")
    p.add_argument("--by")
    p = sub.add_parser("list")
    p.add_argument("--full", action="store_true")
    a = ap.parse_args()
    s = Store(a.root or str(twpaths.main()))
    sys.exit({"add": cmd_add, "answer": cmd_answer, "list": cmd_list}[a.cmd](s, a))


if __name__ == "__main__":   # reports.py show --file-asks imports it
    main()
