"""Agent reports inbox (T-3668): each orchestrator subagent's final report is kept as a file, so whichever
orchestrator is current reads it, not only the session that started the agent. Run from the maps root:

  venv\Scripts\python.exe trainworld/tools/reports.py list [--all]          unread reports, one line each
  venv\Scripts\python.exe trainworld/tools/reports.py show <key> ... [--full] [--file-asks --by <name>]
                                                        first 30 lines, or all with --full (key: report id, T-id or agent name)
  list and show print every "Ask Anita" line of a report and of the notes/T-*.md it names as ASK ANITA (T-5502);
  show --file-asks files the report's unfiled Ask Anita lines through asks.py (already logged or open are skipped; matches are printed)
  venv\Scripts\python.exe trainworld/tools/reports.py read <key> ... | --session <id> | --tree <name>  --by <name> [--note "..."]
                                                        mark read once acted on (refuses while a report has unfiled Ask Anita lines; tasks.py done/close does it for its T-id)
  venv\Scripts\python.exe trainworld/tools/reports.py sweep [--session <id>] [--since <ISO time>]
  venv\Scripts\python.exe trainworld/tools/reports.py hook                  the SubagentStop hook (stdin JSON)
  venv\Scripts\python.exe trainworld/tools/reports.py add --name <agent> --text-file <f> [--task T-1] [--kind gemini]
                                                        keep a report that no hook sees (gemini_agent.py calls Box.add)

The hook also takes a treeless agent off the board and clears its taking marks (tasks.py release); an agent whose
board row names a tree stays held until its tree is landed, removed or released (the board agent is found by the name its description
starts with, the --agent or worktree its brief names, else the one agent on its task) and adds the agent's tokens to notes/agent-tokens.jsonl (tools/agent_tokens.py).
The hook (registered in .claude/settings.json) fires when any subagent of any maps session stops. It keeps only
top-level agents of a session that orchestrates trainworld: one registered by `handoff.py status`, or named on
notes/handoff.md's Orchestrator or Previous line. The reports are the agent's successful SubagentHandback
messages and SendMessages to "main"; a spawned agent (one with a .meta.json) without a SubagentHandback tool reports by its last text, unless that is a compaction summary. It always
exits 0. Oversized final text gets a rewrite request. The inbox also checks every delivery, including retries.
New reports file their own Ask Anita lines on arrival.

Files: notes/agent-reports/<id>.json unread, read/<id>.json once marked; one file per report, written with
shared_lock.write_atomic, so agents finishing together never clash and a repeat stop writes nothing new. A hook report from a
spawned agent whose .meta.json agentType is not tw-builder (an Agent-tool helper) is marked read immediately (by="hook")
and not announced, unless it has an unfiled Ask Anita line (then it stays unread, not announced, until filed and read).
sweep reads the same transcripts after the fact, for reports a hook missed (handback and SendMessage only).
--root <dir> runs on another copy of trainworld/ (for testing)."""
import argparse
import contextlib
import glob
import hashlib
import io
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import claude2  # noqa: E402 (maps root; the list of Claude config folders)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
import shared_lock  # noqa: E402
TASK = re.compile(r"\bT-\d+\b")
AGENT_NAME = re.compile(r"You are (?:the )?agent `([\w.-]+)`")
SESSION_LINE = re.compile(r"^(Orchestrator|Previous):\s*session\s+([0-9a-f-]{8,})", re.M)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_t(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class Box:
    def __init__(self, root):
        self.root = root
        self.dir = os.path.join(root, "notes", "agent-reports")
        self.readdir = os.path.join(self.dir, "read")
        self.sessions_file = os.path.join(self.dir, "sessions.jsonl")

    # --- sessions that orchestrate trainworld -------------------------------------------------------
    def handoff_sessions(self):
        try:
            with open(os.path.join(self.root, "notes", "handoff.md"), encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            return {}
        return {m.group(1): m.group(2) for m in SESSION_LINE.finditer(text)}

    def registered(self):
        """{session id: registered at}; the handoff's Orchestrator and Previous sessions count too."""
        out = {}
        try:
            with open(self.sessions_file, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        out.setdefault(r["session"], r.get("at"))
                    except (ValueError, KeyError):
                        continue
        except OSError:
            pass
        for sid in self.handoff_sessions().values():
            out.setdefault(sid, None)
        return out

    def register(self, sid):
        if self._in_file(sid):
            return False
        os.makedirs(self.dir, exist_ok=True)
        with open(self.sessions_file, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"session": sid, "at": now_iso()}) + "\n")
        return True

    def _in_file(self, sid):
        try:
            with open(self.sessions_file, encoding="utf-8") as f:
                return any(f'"{sid}"' in l for l in f)
        except OSError:
            return False

    def accepts(self, sid):
        return any(sid == s or (len(s) >= 8 and sid.startswith(s)) for s in self.registered())

    # --- report files ----------------------------------------------------------------------------------
    def exists(self, rid):
        return any(os.path.exists(os.path.join(d, rid + ".json")) for d in (self.dir, self.readdir))

    def write(self, rec):
        if self.exists(rec["id"]):
            return False
        if reason := report_refusal(rec["text"]):
            raise ValueError(reason)
        os.makedirs(self.dir, exist_ok=True)
        try:
            file_asks(self.root, rec, rec.get("name") or "reports.py")
        except (OSError, ValueError, SystemExit) as exc:
            # Keep the only copy of a worker's reply. The read guard still requires filing.
            print(f"{rec['id']}: could not file asks: {exc}", file=sys.stderr)
        shared_lock.write_atomic(os.path.join(self.dir, rec["id"] + ".json"),
                                 json.dumps(rec, ensure_ascii=False, indent=1).encode("utf-8"))
        return True

    def add(self, name, text, task=None, kind="gemini", session="gemini", agent_id=None, model=None, description="", tree=None):
        """Keep a report from an agent outside Claude's hooks. Box.announce skips reports whose session is a live
        orchestrator's id, so detached runners pass "gemini" or "claude" rather than a session id."""
        agent_id = agent_id or f"{kind}-{name}"
        rid = "r-" + hashlib.sha1(f"{agent_id}\0{kind}\0{text}".encode("utf-8")).hexdigest()[:8]
        rec = {"id": rid, "at": now_iso(), "session": session, "agent_id": agent_id, "name": name, "task": task,
               "description": description, "model": model, "kind": kind, "text": text}
        if tree:
            rec["tree"] = tree
        self.write(rec)
        return rec

    def announce(self, rec, status=None):
        """Send a [report, automatic] message to the task's owning orchestrator unless rec's session is live. Never raises."""
        try:
            board = os.path.join(os.path.dirname(HERE), "board")
            for p in (HERE, board):
                if p not in sys.path:
                    sys.path.insert(0, p)
            import actions
            import inbox
            sid = str(rec.get("session") or "")
            live = inbox.live_sessions(self.root)
            if sid and any(sid == s or (len(s) >= 8 and sid.startswith(s)) or (len(sid) >= 8 and s.startswith(sid))
                           for s in live):
                return None
            task = rec.get("task")
            roles = actions.task_roles(self.root, task)
            rid = rec["id"]
            text = (f"[report, automatic] {rec.get('name') or '?'} ({task or '-'}) {status or 'reported'}: {rid} | "
                    f"venv\\Scripts\\python.exe trainworld/tools/reports.py show {rid}")
            return inbox.send(text, tw=self.root, roles=roles)
        except Exception as e:  # noqa: BLE001 (must never block or disturb a runner or hook)
            print(f"reports.Box.announce failed ({type(e).__name__}: {e})", file=sys.stderr)
            return None

    def load(self, *dirs):
        return self._parsed(p for d in dirs for p in glob.iglob(os.path.join(d, "r-*.json")))

    def since(self, epoch):
        """Reports, read or not, whose file changed at or after epoch. Thousands are kept, so older ones are never opened."""
        paths = []
        for folder in (self.dir, self.readdir):
            if not os.path.isdir(folder):
                continue
            with os.scandir(folder) as entries:
                paths += [e.path for e in entries
                          if e.name.startswith("r-") and e.name.endswith(".json") and e.stat().st_mtime >= epoch]
        return self._parsed(paths)

    def latest_by_name(self, rows):
        """{board row name: its latest agent report since the row was made}."""
        since = {a.get("name"): (t.timestamp() if (t := parse_t(a.get("started"))) else 0) for a in rows}
        out = {}
        for rec in self.since(min(since.values())) if since else []:
            name, at = rec.get("name"), parse_t(rec.get("at"))
            if name in since and at and at.timestamp() >= since[name]:
                out[name] = rec
        return out

    def _parsed(self, paths):
        out = []
        for p in paths:
            try:
                with open(p, encoding="utf-8") as f:
                    out.append(json.load(f))
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda r: parse_t(r.get("at")) or datetime.min.replace(tzinfo=timezone.utc))

    def unread(self):
        return self.load(self.dir)

    def all(self):
        return self.load(self.dir, self.readdir)

    def mark_read(self, rec, by, note=""):
        src = os.path.join(self.dir, rec["id"] + ".json")
        if not os.path.exists(src):
            return False
        rec = dict(rec, read_by=by, read_at=now_iso(), read_note=note)
        shared_lock.write_atomic(os.path.join(self.readdir, rec["id"] + ".json"),
                                 json.dumps(rec, ensure_ascii=False, indent=1).encode("utf-8"))
        try:
            os.remove(src)
        except OSError:
            pass
        return True

    def read_task(self, task, by, note=""):
        """Mark every unread report for this task read; returns how many."""
        return sum(self.mark_read(r, by, note) for r in self.unread() if r.get("task") == task)

    def current(self):
        """The session id on the handoff's Orchestrator line, or ''."""
        return self.handoff_sessions().get("Orchestrator", "")

    def release_from_board(self, names, keep_with_tree=False):
        """Take agents off the board and clear their taking marks (tasks.py release). With keep_with_tree=True,
        agents whose board row names a tree stay held until landing, tree removal, or explicit release."""
        if not names:
            return []
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import tasks
        from filelock import FileLock
        r = tasks.Root(self.root)
        try:
            with FileLock(r.lock):
                keys = set(names)
                if keep_with_tree:
                    with_tree = {a["name"] for a in (r.board().get("agents") or []) if a.get("tree")}
                    keys -= with_tree
                if not keys:
                    return []
                gone = tasks.release(r, keys, match_tree=False)
        except (OSError, ValueError, KeyError, RuntimeError):
            return []
        if gone:
            tasks.refresh_board(self.root)
        return gone

    def board_agents(self, task, desc, prompt):
        """Names of the board agents a report belongs to: the name its description starts with ("<name>: T-1 ...",
        "<name> T-1 ..."), the name or tree its brief gives (--agent, the worktree path), else the one agent on its task."""
        try:
            with open(os.path.join(self.root, "notes", "board-live.json"), encoding="utf-8") as f:
                agents = json.load(f).get("agents") or []
        except (OSError, ValueError):
            return []
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import tasks
        keys = tasks.agent_keys(desc, prompt)
        hit = [a["name"] for a in agents if a["name"] in keys or a.get("tree") in keys]
        if not hit and task:
            on_task = [a["name"] for a in agents if task in re.findall(r"T-\d+", str(a.get("task", "")))]
            hit = on_task if len(on_task) == 1 else []
        return hit

    def board_name(self, task):
        try:
            with open(os.path.join(self.root, "notes", "board-live.json"), encoding="utf-8") as f:
                agents = json.load(f).get("agents") or []
        except (OSError, ValueError):
            return None
        for a in agents:
            if task and task in str(a.get("task", "")):
                return a.get("name")
        return None


def match(rec, key):
    k = key.lower()
    return k in (str(rec.get("id", "")).lower(), str(rec.get("task", "")).lower(), str(rec.get("name", "")).lower(),
                 str(rec.get("agent_id", "")).lower())


ASK_PREFIX = re.compile(r"^[\s\-*>`]*ask anita\b[\s*`]*:?[\s*`]*", re.I)
NOTE_LINK = re.compile(r"\bnotes/(T-\d+[\w.-]*\.md)\b")


def ask_line(l):
    """True if l is an Ask Anita line (not a heading, prose mention, or 'none'/'nothing'/'no')."""
    m = ASK_PREFIX.match(l)
    if not m:
        return False
    rest = re.sub(r"[\s.*`:-]+$", "", l[m.end():].strip(" \t*`:-")).lower()
    return rest not in ("", "none", "nothing", "no")


def _ask_body(l):
    return re.sub(r"^[-*\s]*", "", l)


def _ask_title(body, rec):
    return " ".join(ASK_PREFIX.sub("", body).strip(" :-*>`").split()[:8]) or f"{rec.get('task') or rec['id']} question"


def report_asks(rec):
    return [line.strip() for line in (rec.get("text") or "").splitlines() if ask_line(line)]


def anita_asks(root, rec):
    """T-5502: the "Ask Anita" lines of a report and of the notes/T-*.md it names (and notes/<its task>.md), as
    (where, line), so a question for her is never left inside a report nobody opens."""
    text = rec.get("text") or ""
    out = [("report", line) for line in report_asks(rec)]
    names = set(NOTE_LINK.findall(text)) | ({f"{rec['task']}.md"} if rec.get("task") else set())
    for n in sorted(names):
        try:
            with open(os.path.join(root, "notes", n), encoding="utf-8", errors="replace") as f:
                out += [(f"notes/{n}", l.strip()) for l in f if ask_line(l)]
        except OSError:
            continue
    seen = set()
    return [(w, l) for w, l in out if not (l in seen or seen.add(l))]


def filed_texts(root):
    """Texts of every ask ever logged (add event in asks-log.jsonl) plus every open ask in asks.json."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import asks
    store = asks.Store(root)
    out = {e.get("text", "") for e in store.logged() if e.get("event") == "add"}
    out |= {a.get("text", "") for a in store.asks()}
    return out


def unfiled(root, rec, have=None):
    """Only questions that asks.py would still accept need filing."""
    own = report_asks(rec)
    if not own:
        return []
    have = filed_texts(root) if have is None else have
    import asks
    store = asks.Store(root)
    missing = []
    for line in own:
        body = _ask_body(line)
        if not any(body in h for h in have) and not asks.asked_before(store, _ask_title(body, rec), body):
            missing.append(line)
    return missing


def unfiled_refusal(root, recs):
    """'' if every report in recs has all its Ask Anita lines filed, else one refusal message naming the fix."""
    have = None
    missing = []
    for rec in recs:
        if have is None and report_asks(rec):
            have = filed_texts(root)
        bad = unfiled(root, rec, have)
        if bad:
            missing.append((rec, bad))
    if not missing:
        return ""
    lines = ["unfiled Ask Anita line(s) — file them before marking read:"]
    for rec, bad in missing:
        lines.append(f"  {rec['id']} ({rec.get('task') or rec.get('name') or '?'}):")
        for l in bad:
            lines.append(f"    {l[:220]}")
        lines.append(f"    fix: venv\\Scripts\\python.exe trainworld/tools/reports.py show {rec['id']} --file-asks --by <you>")
    lines.append('  (already answered in chat or settled from her words: file it, then asks.py answer <id> --note "<her words or who settled it>")')
    return "\n".join(lines)


def file_asks(root, rec, by, refused=None):
    """Files each unfiled report-own Ask Anita line of rec through asks.py (skipping any already logged or open).
    Appends (title, body, refusal_text) to refused when provided. -> ids added."""
    own = report_asks(rec)
    if not own:
        return []
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import asks
    store = asks.Store(root)
    have = filed_texts(root)
    added = []
    for l in own:
        body = _ask_body(l)
        if any(body in h for h in have):
            continue
        # The source task would make every later question in this report look like a repeat.
        source = f" (from {rec['id']} {rec.get('task') or rec.get('name') or ''}, report)"
        title = _ask_title(body, rec)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if asks.cmd_add(store, argparse.Namespace(title=title, text=body, by=by, new=None), source):
                if refused is not None:
                    refused.append((title, body, buf.getvalue().strip()))
                continue
        added.append(buf.getvalue().split(":")[0].strip())
        have.add(body)
    return added


def print_asks(root, rec):
    """The loud lines `list` and `show` print under a report; returns how many."""
    found = anita_asks(root, rec)
    for where, l in found:
        print(f"    ASK ANITA ({where}): {l[:220]}")
    return len(found)


# --- reading a subagent transcript -------------------------------------------------------------------------
def entries(path):
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue                     # a line still being written
                if isinstance(e, dict):
                    out.append(e)
    except OSError:
        pass
    return out


def is_prompt(e):
    """A turn the agent was given: its brief, or a message that resumed it (not a tool result)."""
    if e.get("type") != "user":
        return False
    c = (e.get("message") or {}).get("content")
    if isinstance(c, str):
        return bool(c.strip())
    return any(isinstance(x, dict) and x.get("type") == "text" for x in (c or []))


def first_prompt_text(es):
    for e in es:
        if is_prompt(e):
            c = e["message"]["content"]
            return c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    return ""


def delivery_kind(name, inp):
    if name == "SubagentHandback":
        return "handback"
    if name == "SendMessage" and str(inp.get("to", "")).lower() == "main":
        return "message"


def deliveries(seg, include_pending=False):
    """What a transcript sent to its caller: successful SubagentHandback calls (a refused repeat or hook error is not
    one) and SendMessage to main, in order. With include_pending, calls with no tool_result yet count too (SubagentStop
    runs before the harness appends the result). Returns [(kind, timestamp, text, tool_use_id)] and the last assistant text."""
    results = {}
    for e in seg:
        if e.get("type") == "user":
            for x in (e.get("message") or {}).get("content") or []:
                if isinstance(x, dict) and x.get("type") == "tool_result":
                    results[x.get("tool_use_id")] = (
                        bool(x.get("is_error")),
                        json.dumps(x.get("content"), ensure_ascii=False),
                    )
    out, last_text = [], ""
    for e in seg:
        if e.get("type") != "assistant":
            continue
        for x in (e.get("message") or {}).get("content") or []:
            if not isinstance(x, dict):
                continue
            if x.get("type") == "text" and x.get("text", "").strip():
                last_text = x["text"]
            if x.get("type") != "tool_use":
                continue
            inp = x.get("input") or {}
            kind = delivery_kind(x.get("name"), inp)
            if not kind:
                continue
            res = results.get(x.get("id"))
            if res is None:
                ok = include_pending
            else:
                is_err, body = res
                ok = not is_err and (kind != "handback" or '\\"success\\":true' in body.replace(" ", ""))
            if ok:
                out.append((kind, e.get("timestamp"), inp.get("message", ""), x.get("id")))
    return out, last_text


def mentions_handback(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        return "delivered through SubagentHandback" in text or '"name":"SubagentHandback"' in text
    except OSError:
        return False


def meta_for(transcript):
    p = re.sub(r"\.jsonl$", ".meta.json", transcript)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def record(box, session, agent_id, meta, es, kind, ts, text):
    desc = meta.get("description", "")
    task = (TASK.search(desc) or TASK.search(first_prompt_text(es)[:400]) or [None])[0]
    name = box.board_name(task)
    if not name:
        m = AGENT_NAME.search(first_prompt_text(es)[:2000])
        name = m.group(1) if m else None
    rid = "r-" + hashlib.sha1(f"{agent_id}\0{kind}\0{text}".encode("utf-8")).hexdigest()[:8]
    return {"id": rid, "at": ts or now_iso(), "session": session, "agent_id": agent_id, "name": name or desc[:40],
            "task": task, "description": desc, "model": meta.get("model"), "agent_type": meta.get("agentType"),
            "kind": kind, "text": text, "board": box.board_agents(task, desc, first_prompt_text(es))}


def is_compaction_summary(text):
    """The summary a compaction writes starts with an <analysis> or <summary> block (r-f11676a4)."""
    return re.match(r"\s*<(analysis|summary)>", text) is not None


def from_stop(box, data):
    """Records for one SubagentStop: what the agent's latest turn delivered."""
    sid = data.get("session_id") or ""
    path = data.get("agent_transcript_path") or ""
    agent_id = data.get("agent_id") or os.path.basename(path)[6:-6]
    if not sid or not box.accepts(sid):
        return []
    meta = meta_for(path)
    if int(meta.get("spawnDepth") or 1) > 1:
        return []                                # an agent's own helper reports to that agent, not to us
    es = entries(path)
    # Every delivery in the transcript: ids are content hashes, so ones already kept (or read) are skipped.
    sent, _ = deliveries(es, include_pending=True)
    if not sent:
        # An agent told to report through SubagentHandback (the harness reminds it in the transcript) that stops
        # without one is pausing on its own background work, not reporting. Agents without the tool (headless
        # sessions, and interactive ones as late as 2026-11-16) report by their last text.
        if mentions_handback(path):
            return []
        text = (data.get("last_assistant_message") or "").strip()
        if not text or not meta or is_compaction_summary(text):
            return []        # no .meta.json: not a spawned agent (an orchestrator's own tab), nothing to report
        sent = [("final-text", None, text, None)]
    return [record(box, sid, agent_id, meta, es, k, ts, t) for k, ts, t, _ in sent]


# Anita 12-05 (T-5502): reports of 10-30 lines, so a pass's trend and asks survive; briefs and worker prompts say REPORT_LINES.
REPORT_MAX_LINES = 40
REPORT_MAX_CHARS = 6000
REPORT_TARGET = 30
REPORT_LINES = f"10-{REPORT_TARGET} lines"
SHOW_LINES = REPORT_TARGET


def report_refusal(text):
    lines = len(text.splitlines())
    if len(text) > REPORT_MAX_CHARS or lines > REPORT_MAX_LINES:
        return (f"Report refused ({len(text)} characters, {lines} lines). Maximum {REPORT_MAX_CHARS:,} characters "
                f"and {REPORT_MAX_LINES} lines. Rewrite in {REPORT_LINES} and put detail in notes.")


def projects_dirs():
    return claude2.project_dirs()


def sweep(box, sessions, since):
    made = []
    for sid in sessions:
        for path in [p for d in projects_dirs() for p in glob.glob(os.path.join(d, "*", sid, "subagents", "agent-*.jsonl"))]:
            meta = meta_for(path)
            if int(meta.get("spawnDepth") or 1) > 1:
                continue
            if since and os.path.getmtime(path) < since.timestamp():
                continue
            es = entries(path)
            agent_id = os.path.basename(path)[6:-6]
            for k, ts, t, _ in deliveries(es)[0]:
                d = parse_t(ts)
                if since and d and d < since:
                    continue
                rec = record(box, sid, agent_id, meta, es, k, ts, t)
                if reason := report_refusal(t):
                    print(f"{rec['id']}: {reason}", file=sys.stderr)
                elif box.write(rec):
                    made.append(rec)
    return made


def first_line(r):
    return next((l.strip() for l in (r.get("text") or "").splitlines() if l.strip()), "")


def line(r, width=110):
    first = first_line(r)
    head = f"{r['id']} {r.get('name') or '?'} {r.get('task') or ''} ({r.get('kind')}, session {str(r.get('session'))[:8]}, {r.get('at', '')[5:16].replace('T', ' ')}Z)"
    room = max(20, width - len(head) - 2)
    return f"{head}: {first[:room]}{'...' if len(first) > room else ''}"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hook")
    l = sub.add_parser("list")
    l.add_argument("--all", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("keys", nargs="+")
    s.add_argument("--full", action="store_true", help=f"print every line, not the first {SHOW_LINES}")
    s.add_argument("--file-asks", action="store_true", help="file its Ask Anita lines as asks (asks.py add; needs --by)")
    s.add_argument("--by", help="who files the asks")
    r = sub.add_parser("read")
    r.add_argument("keys", nargs="*")
    r.add_argument("--tree", help="reports belonging to this landed tree, including its board agents")
    r.add_argument("--session", help="every unread report from this session (id or its first 8 characters)")
    r.add_argument("--by", required=True)
    r.add_argument("--note", default="")
    w = sub.add_parser("sweep")
    w.add_argument("--session", action="append")
    w.add_argument("--since", help="ISO time; default each session's registration, else 12 hours ago")
    g = sub.add_parser("register")
    g.add_argument("session")
    d = sub.add_parser("add")
    d.add_argument("--name", required=True)
    d.add_argument("--text-file", required=True)
    d.add_argument("--task")
    d.add_argument("--kind", default="gemini")
    d.add_argument("--model")
    a = ap.parse_args()
    box = Box(a.root)

    if a.cmd == "hook":
        try:
            data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") or "{}")
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import builder
            for rec in from_stop(box, data):
                if reason := report_refusal(rec["text"]):
                    if rec["kind"] == "final-text" and not data.get("stop_hook_active"):
                        print(json.dumps({"decision": "block", "reason": reason}))
                        return 0
                    print(reason, file=sys.stderr)
                    continue
                if box.write(rec):
                    if rec.get("agent_type") and rec["agent_type"] != builder.AGENT_TYPE:
                        if not unfiled(a.root, rec):
                            box.mark_read(rec, "hook", "delivered to the session that started it")
                    else:
                        box.announce(rec)
                box.release_from_board(rec.get("board"), keep_with_tree=True)
            try:
                import agent_tokens                  # tokens per finished agent (T-4600), notes/agent-tokens.jsonl
                agent_tokens.add_from_stop(box, data)
            except Exception as ex:
                with open(os.path.join(box.dir, "hook-errors.log"), "a", encoding="utf-8") as f:
                    f.write(f"{now_iso()} agent_tokens {type(ex).__name__}: {ex}\n")
        except Exception as ex:                  # never block or disturb an agent's stop
            try:
                os.makedirs(box.dir, exist_ok=True)
                with open(os.path.join(box.dir, "hook-errors.log"), "a", encoding="utf-8") as f:
                    f.write(f"{now_iso()} {type(ex).__name__}: {ex}\n")
            except OSError:
                pass
        return 0
    if a.cmd == "register":
        print("registered" if box.register(a.session) else "already registered")
        return 0
    if a.cmd == "add":
        with open(a.text_file, encoding="utf-8") as f:
            text = f.read().strip()
        if reason := report_refusal(text):
            print(reason)
            return 1
        rec = box.add(a.name, text, task=a.task, kind=a.kind, model=a.model)
        print("  " + line(rec))
        return 0
    if a.cmd == "list":
        rs = box.all() if a.all else box.unread()
        loud = 0
        for rec in rs:
            print(("  " if "read_by" not in rec else "  (read) ") + line(rec))
            loud += print_asks(a.root, rec)
        if not rs:
            print("  no unread agent reports" if not a.all else "  no agent reports")
        if loud:
            print(f"  {loud} ASK ANITA line(s) above: put them to her (and repeat until she answers), or file them: "
                  "reports.py show <id> --file-asks --by <you>")
        return 0
    if a.cmd in ("show", "read"):
        if a.cmd == "show":
            try:
                if HERE not in sys.path:
                    sys.path.insert(0, HERE)
                import inbox
                inbox.refresh(a.root)
            except Exception:  # noqa: BLE001 (must never fail reports.py show)
                pass
        pool = box.all() if a.cmd == "show" else box.unread()
        if getattr(a, "tree", None):
            names = {a.tree, *box.board_agents(None, a.tree, "")}
            hits = [rec for rec in pool if (rec["tree"] == a.tree if rec.get("tree") else
                    rec.get("name") in names or names.intersection(rec.get("board", [])))]
        else:
            hits = [rec for rec in pool if any(match(rec, k) for k in a.keys)
                    or (getattr(a, "session", None) and str(rec.get("session", "")).startswith(a.session))]
        if not hits:
            what = ", ".join(a.keys) or getattr(a, "tree", None) or f"session {getattr(a, 'session', '')}"
            print("no " + ("" if a.cmd == "show" else "unread ") + "report matches " + what)
            return 0 if a.cmd == "read" and not a.keys else 1
        if a.cmd == "read":
            err = unfiled_refusal(a.root, hits)
            if err:
                print(err)
                return 1
        for rec in hits:
            if a.cmd == "show":
                print(f"== {line(rec, 200).split(': ')[0]}" + (f"; read by {rec['read_by']}" if rec.get("read_by") else ""))
                print_asks(a.root, rec)
                if a.file_asks:
                    if not a.by:
                        print("--file-asks needs --by <you>")
                        return 2
                    refused = []
                    added = file_asks(a.root, rec, a.by, refused)
                    if added:
                        print(f"    filed {', '.join(added)}")
                    for title, body, msg in refused:
                        print(f"    refused ({title}): {body}")
                        for ml in msg.splitlines():
                            print(f"      {ml}")
                    if not added and not refused:
                        print("    no new asks to file (none, or already filed)")
                body = (rec.get("text", "") or "").splitlines()
                print("\n".join(body if a.full else body[:SHOW_LINES]))
                if not a.full and len(body) > SHOW_LINES:
                    print(f"... {len(body) - SHOW_LINES} more lines cut (--full shows all {len(body)})")
            else:
                box.mark_read(rec, a.by, a.note)
                print(f"read: {rec['id']} {rec.get('name')} {rec.get('task') or ''}")
        return 0
    if a.cmd == "sweep":
        reg = box.registered()
        sessions = a.session or list(reg)
        made = []
        for sid in sessions:
            since = parse_t(a.since) if a.since else (parse_t(reg.get(sid)) if reg.get(sid) else
                                                       datetime.now(timezone.utc) - timedelta(hours=12))
            made += sweep(box, [sid], since)
        for rec in made:
            print("  new " + line(rec))
        print(f"{len(made)} new report(s)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
