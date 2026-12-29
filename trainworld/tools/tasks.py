"""Task bookkeeping by command (T-3451 rec 3). Resolves the main tree's trainworld/ from anywhere (worktrees included):
  venv\Scripts\python.exe trainworld/tools/tasks.py start <ids...> --agent <name> [--model m] [--tree t]
  venv\Scripts\python.exe trainworld/tools/tasks.py done <id> --outcome "..." [--notes notes/T-x.md] [--rest T-y,T-z] [--tree <dir>] [--dry-run]
       [--close-check "<sentence>"]
  venv\Scripts\python.exe trainworld/tools/tasks.py close <id> --reason "..." [--notes notes/T-x.md] [--declined]
  venv\Scripts\python.exe trainworld/tools/tasks.py left <id> --context "..." [--title "..."] [--goal "..."] [--dry-run]
  venv\Scripts\python.exe trainworld/tools/tasks.py add <id> --line <slug> --title "..." --context "..." [--priority P3] [--goal "..."] [--need "..."] [--after "T-1 and T-2"] [--other "..."] [--section "..."] [--dry-run]
  venv\Scripts\python.exe trainworld/tools/tasks.py check
  venv\Scripts\python.exe trainworld/tools/tasks.py hold <id> "<what it waits for>" / unhold <id>
hold: a task that can't start for a reason the tools don't see (her word, a player's answer, set aside) gets
{waits:<text>} on its head line, so nothing offers to start it; unhold takes it off. Cores, a busy or quiet computer, a
speed run and a landing hold nothing and are refused. {waits:Anita} is set by --need and only her answer ends it.
The board watch's idle line (tools/startlist.py) names every Up next task that can start into a free slot, with its command. An agent whose
run ended, or that reported its code written and has logged nothing since, takes no slot.
add: files a new task with an id the brief gave you, from anywhere (an agent's tree too): written into the main tree's TASKS.md, beside the
line's other open tasks or under --section. Without a neighbour, P4 goes at the end of Someday and P1-P3 follow the line's area.
Builds the head line and fields in the format docs/orchestrator/tasks.md gives and refuses,
changing nothing, over the word limits, a title that breaks the rules, an id already open or archived, or a line not in LINES.md. --need adds
{waits:Anita}. --after takes open task ids, open ask ids and future releases in one tag. Priority defaults to P3.
A line marked done in LINES.md loses the mark.
left: a landing left the task open. Rewrites the main tree's TASKS.md from anywhere (an agent's tree too): the Context, and the
title and Goal when given, to what is left; priority, tags, taking mark and the other fields stay. Refuses over the word limits
(title 10, Need 30, Context 60, Goal 30), a task not open or a repeated {after:} or one naming anything
but tasks, asks or releases. agent-tree.mjs finish --left calls it.
upnext add <ids> [--at N] [--trivial "<why>"] / remove <ids> / list: the board's "Up next" queue (board-live.json "upnext"); start, done
and close drop their ids from it. Every reader orders it by chain_first: the task most open tasks wait on first, and --at places a
task only among those with as many waiting. add refuses a task with {waits:Anita}, a pending wait or an unfinished rebuild job,
and (T-5763) one with no checked plan. Set "Plan: <path>" in the task when several plans or designs share its id.
A plan never expires (her 12-08); add and launch print a caution over one older than PLAN_OLD_DAYS. --trivial "<why>"
passes a simple task.
A queued task is startable when `brief.py <id>` would not be refused now (startability; a --trivial reason is stored as
board-live.json "upnext_trivial" and goes in that command); list, the board and the watch show why another one waits, and
only startable ones count towards UPNEXT_MIN.
set --orchestrator "<id> (<name>)" / --build 8800=<hash>: the board header (the takeover and snap8800.py call it).
launch <name> [--task T-1,T-2 | --no-task "<why>"] [--tree t] [--files a,b#fn1#fn2] [--model m] [--trivial "<why>"] [--design | --review | --bench-only "<why>"] [--diagnosis "..."]: the orchestrator's one call when it
starts an agent: puts it on the board and takes all requested tasks unless --bench-only. Any {after:} must name tasks,
asks or releases. A writing launch with --tree is refused when
a task has no passing plan check (plan_problem, same rule as upnext add; --trivial "<why>" passes and is stored on the row) or its plan is not committed at HEAD (uncommitted_plan_error), or when
checks/overlap.mjs finds its --files (stored on the board row; code files must be `path#fn1#fn2` / `#use` or `path#*` for a whole file, no folders, other files as paths) meet another open tree's changed or declared parts or the main tree's
uncommitted files (T-5761, T-6061). A launch with no --task takes
the open task whose number its name or tree carries, else goes ahead untasked with a warning (--no-task "<why>" is stored on the row). The agent runs start only for another task it picks up. Each launch is a row in
notes/launches.jsonl; past RETRY_RUNS runs of a task or tree (tools/run_history.py) a launch is refused
without --diagnosis "<the premise the failed runs assumed + the observation that tested it + what changed>", and with one prints RECONSIDER WORKFLOW + NOTIFY ANITA lines. At HARD_RETRY_RUNS runs even
--diagnosis is refused unless --anita-ok "<her words>" is also given (hard ceiling, Anita 12-06). --design (a design round
that builds nothing), --review and --bench-only "<why>" (benchmarks without edits, no file claims or overlap check)
skip that gate, are never counted, and are stored as the row's and
the board entry's "readonly". A finished run that changed no source file isn't counted either, flagged or not. Runs whose tree landed, even with --left (notes/landings.jsonl, written by
agent-tree.mjs finish) don't count. A task's "Folds in" ids in TASKS.md count with it. --anita-ok is stored on the row. A task PIECES_WARN landings have left open gets a split-it warning; the launch goes ahead.
A launch or resume that would put more than MAX_AGENTS on the board is refused without --her-ok "<her words>".
release <name or tree> ...: takes the agent off the board and clears its taking marks. agent-tree.mjs finish/remove and the
reports hook call it when a tree is removed (after tasks are archived/left) or a treeless agent's report arrives.
start: refuses a task whose title is over 10 words; else adds "(taking, <date>, agent <name>)" to each head line and the agent to notes/board-live.json.
done / close: moves the task block to the top of ARCHIVE.md, drops the id from other open tasks' {after:...} tags (the tag
goes when no item is left), sets the line's done: in LINES.md when it was the
line's last open task, drops the agent from board-live.json when it has no other taken task, and marks the task's
agent reports read (tools/reports.py). Both first refuse, changing nothing, while any unread report for the task has an
unfiled Ask Anita line (reports.unfiled_refusal; runs before --dry-run too). done also refuses while the task's newest builder report says
"Fate: left" (an older one without a Fate line: a line starting "Not done") or notes/T-<id>.md or --notes (also in --tree's
trainworld/) has a heading saying "not done" (T-5839), unless --rest names open tasks holding the rest (the archive line
gets "Rest: T-y."); --dry-run runs only those guards, without the lock. close --declined (closed on her no) also dismisses the player-request groups whose
match is the task (board/requests.py dismiss), so a later report of the same ask joins that group instead of a new task.
check: badly formed task lines, repeated or invalid {after:} tags, ended task, ask or release waits,
tags naming a line not in LINES.md, taking marks with no agent on the board, duplicate
ids, an open task a commit did a part of ("T-1 part ...", "T-1 stage 2 ...") over a day ago whose lines in TASKS.md have not changed since, board agents whose task is not marked, board agents with no tree edit and no log write for 45 minutes, a long handoff.md or handoff-world.md, a DECISIONS.md entry over 50 words, or a DECISIONS.md entry dated on or after DECISIONS_SOURCE_FROM whose parenthesis names no source (ask/ack id or her words). Exit 1 when it finds
anything; older long DECISIONS.md entries are one uncounted line (DECISIONS_LEGACY_BEFORE), listed with check --all.
--root <dir> runs on another copy of trainworld/ (for testing)."""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
from filelock import FileLock
import asks  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import goals  # noqa: E402
import shared_lock  # noqa: E402
import twpaths  # noqa: E402

HEAD = re.compile(r"^- (T-\d+) \[(P\d)\] (.*)$")
TAKING = re.compile(r" \(taking, [^,)]*, agent ([^)]+)\)")
LTAG = re.compile(r"\{L:([^}]*)\}")
TAG_START = r"\{\s*(L|waits|after|goal)\s*:"
TAG_RE = re.compile(TAG_START + r"\s*([^}]*)\}\s*")
WAITS_TAG = re.compile(r"\{\s*waits\s*:([^}]*)\}\s*")
# What a hold may not give as its reason: none of these keeps an agent from starting (and braces would break the tag).
NO_HOLD = re.compile(r"[{}]|\b(cores?|busy|quiet|speed (run|test)s?|bench\w*|land(ing|ed|s)?)\b", re.I)
ARCHIVE_ANCHOR = "New entries go at the top, under this line."
DECISION_WORDS = 50  # a DECISIONS.md entry, counted after its "- " (T-4120)
# Long entries dated before this predate the check and stay as written (T-5500): `check` counts them on one line outside
# its exit status, so a new long entry still fails it; `check --all` lists them. A date, not a count, so shortening an old
# entry can't hide a new one.
DECISIONS_LEGACY_BEFORE = "2026-12-05"
# Entries dated on or after this must name their source (ask/ack id or her words) in the parenthesis after the date (T-6103).
DECISIONS_SOURCE_FROM = "2026-12-11"
DECISION_DATED = re.compile(r"^- (\d{4}-\d{2}-\d{2})\b(?:\s*\(([^)]*)\))?")
DECISION_SOURCE = re.compile(r"\b(?:a-\d{4}-\d{2}-\d{2}-\d+|her|anita)\b", re.I)
TITLE_WORDS = 10  # a task title, without its tags and taking mark; the board lays cards out for it
STALE_MIN = 45  # a board agent whose run log stays unchanged this many minutes is quiet (check, the board watch)
PARTIAL_SUBJECT = re.compile(r"^(T-\d+) (?:parts?|stages?)\b", re.I)   # a commit that did part of a task (T-4666)
PARTIAL_DAYS = 1  # check flags an open task whose partial landing is older than this and whose text was not edited since
# The agent count (at most 8 for now, hers 12-29; all eight are never a must): the board watch's idle line asks for another agent while fewer than TARGET_AGENTS
# run. Up next keeps UPNEXT_MIN startable tasks. These are the only copy; docs/orchestrator.md "Current settings" names them.
TARGET_AGENTS, MAX_AGENTS, UPNEXT_MIN = 6, 8, 4
# While more than BACKLOG_AT finished tasks can land now, the target drops to BACKLOG_TARGET (plans and reading only).
BACKLOG_AT, BACKLOG_TARGET = 5, 4
REASON_MIN_CHARS = 5
# The retry circuit-breaker (T-5502, Anita 12-05): a launch for a task or tree that already had RETRY_RUNS runs needs
# --diagnosis (the premise the failed runs assumed, the observation that tested it, what changed); it then tells the orchestrator to notify Anita, and is not held for her answer.
RETRY_RUNS, DIAGNOSIS_MIN_CHARS = 2, 40
# Hard ceiling (Anita 12-06): --diagnosis alone no longer opens the breaker at this point; her explicit words (--anita-ok) do.
HARD_RETRY_RUNS = 6
PIECES_WARN = 2   # launch warns once this many landings have left the task open
PLAN_OLD_DAYS = 2   # upnext add and launch caution over a plan older than this
HANDOFF_LINES = 70   # check flags a longer notes/handoff.md (Anita 12-16)
HANDOFF_WORLD_LINES = 60   # check flags a longer notes/handoff-world.md (Anita 12-10)
# The rule files agents and orchestrators load whole, and the most characters each (a pattern: its files together) may hold.
# A full file is cut before anything is added.
RULE_FILE_CHARS = (
    ("CLAUDE.md", 15000),
    ("docs/orchestrator.md", 22500),
    ("docs/orchestrator/*.md", 70000),
    ("docs/orchestrator-world.md", 13000),
)
FIELD_WORDS = {"Need from Anita": 30, "Context": 60, "Goal": 30}   # docs/orchestrator/tasks.md "Task fields"
# The lines whose tasks the world-data orchestrator owns (docs/orchestrator-world.md "What you own" names them)
WORLD_LINES = ("world-tooling", "world-rebuild", "new-countries", "borders")


def plain_title(rest):
    """A head line's title: the text after the priority without its {tags} and taking mark."""
    return TAG_RE.sub("", TAKING.sub("", rest)).strip()


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        s = f.read()
    eol = "\r\n" if "\r\n" in s else "\n"
    return s.replace("\r\n", "\n"), eol


def write(path, text, eol):
    shared_lock.write_atomic(path, text.replace("\n", eol).encode("utf-8"))


def title_problem(plain):
    """What is wrong with a task's plain title (no tags, no taking mark), or None."""
    words = len(plain.split())
    if words > TITLE_WORDS:
        return f"title is {words} words (at most {TITLE_WORDS})"
    if words < 2:
        return "title under 2 words"
    if plain.endswith((".", ":")) or ": " in plain:
        return "title has a full stop or colon"
    return None


def block_end(lines, i):
    """Index after the head line at i and its indented field lines."""
    j = i + 1
    while j < len(lines) and lines[j].startswith(" "):
        j += 1
    return j


def find_head(lines, tid):
    hits = [i for i, l in enumerate(lines) if l.startswith(f"- {tid} [")]
    return hits


class Root:
    def __init__(self, root):
        self.root = root
        self.tasks = os.path.join(root, "TASKS.md")
        self.archive = os.path.join(root, "ARCHIVE.md")
        self.lines = os.path.join(root, "LINES.md")
        self.live = os.path.join(root, "notes", "board-live.json")
        self.handoff = os.path.join(root, "notes", "handoff.md")
        self.handoff_world = os.path.join(root, "notes", "handoff-world.md")
        self.decisions = os.path.join(root, "DECISIONS.md")
        self.lock = os.path.join(root, "notes", "tasks.lock")

    def locked(self):
        return FileLock(self.lock, err=SystemExit, message=f"{self.lock} is held; if no tasks.py is running, delete it")

    def board(self):
        with open(self.live, encoding="utf-8") as f:
            return json.load(f)

    def save_board(self, b):
        b["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        shared_lock.write_atomic(self.live, (json.dumps(b, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    def taken_by(self, text):
        """agent name -> task ids marked taking in TASKS text."""
        out = {}
        for l in text.split("\n"):
            m = HEAD.match(l)
            if m:
                for a in TAKING.findall(m.group(3)):
                    out.setdefault(a.strip(), []).append(m.group(1))
        return out


def drop_upnext(b, ids):
    """Remove ids from the queue in board dict b; returns the ids that were there."""
    q = b.get("upnext") or []
    gone = [t for t in q if t in ids]
    if gone:
        b["upnext"] = [t for t in q if t not in ids]
        for t in gone:
            (b.get("upnext_trivial") or {}).pop(t, None)
    return gone


def open_heads(r):
    """Open task id -> the rest of its head line (priority first), in file order."""
    return heads_of(read(r.tasks)[0])


def heads_of(text):
    return {m.group(1): f"{m.group(2)} {m.group(3)}" for m in (HEAD.match(l) for l in text.split("\n")) if m}


AFTER_TAG = re.compile(r"\{\s*after\s*:([^}]*)\}\s*")
AFTER_SEP = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+")
PURE_ID = re.compile(r"T-\d+$")
WAIT_FORMS = "an open task (T-1), an open ask (a-2026-12-15-3) or a future release (v0.6)"


def release_number(item):
    if re.fullmatch(r"v\d+(?:\.\d+)+", item):
        return tuple(map(int, item[1:].split(".")))


def unfinished_jobs(queue_rows):
    if queue_rows == []:
        return {}
    import rebuildq

    jobs = {}
    try:
        if queue_rows is None:
            rows, _ = rebuildq.snapshot()
            queue_rows = (dict(job, status=status, why=why) for job, status, why in rows)
        for job in queue_rows:
            if job.get("task") and job["status"] not in rebuildq.FINISHED:
                jobs.setdefault(job["task"], []).append(dict(kind="job", item=job["id"], pending=True, why=job["why"]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Cannot read rebuild queue, ignoring job waits: {exc}", file=sys.stderr)
        return {}
    return jobs


def ends_of(r, queue_rows=None, *, heads=None, ask_rows=None):
    """Use the board's rows when supplied. Tag validation passes [] because jobs never go in a tag."""
    store = asks.Store(r.root)
    if ask_rows is None:
        ask_rows = store.asks()
    titles = {a["id"]: a.get("title") or a["id"] for a in ask_rows}
    versions = (release_number(p.stem) for p in Path(r.root, "changelog").glob("v*.json") if p.is_file())
    return dict(heads=open_heads(r) if heads is None else heads, asks=titles, jobs=unfinished_jobs(queue_rows),
                known_asks=set(titles) | {a.get("id") for a in store.logged()},
                published=max(filter(None, versions), default=()))


def wait_item(item, ends):
    if PURE_ID.fullmatch(item):
        return "task", item in ends["heads"]
    if asks.ID.fullmatch(item) and item in ends["known_asks"]:
        return "ask", item in ends["asks"]
    if version := release_number(item):
        return "release", version > ends["published"]
    return "phrase", True


def wait_items(tid, rest, ends):
    out = []
    for body in AFTER_TAG.findall(rest):
        for item in after_items(body) or [""]:
            kind, pending = wait_item(item, ends)
            out.append(dict(kind=kind, item=item, pending=pending))
    return out + ends["jobs"].get(tid, [])


def invalid_wait(item):
    return f"{item!r} names no task, ask or release; rewrite the tag with {WAIT_FORMS}"


def wait_problems(tid, rest, ends, *, ended=False, single=True):
    tags = AFTER_TAG.findall(rest)
    if single and len(tags) > 1:
        yield f"second {{after:{tags[1]}}} tag; use one tag naming {WAIT_FORMS}"
    for w in wait_items(tid, rest, ends):
        if w["kind"] == "phrase":
            yield invalid_wait(w["item"])
        elif ended and not w["pending"]:
            yield f"{{after:}} names {w['item']}, which is not open; take it out or use {WAIT_FORMS}"


def her_wait(body):
    """Whether a {waits:...} tag's body is her answer; any other body is a hold."""
    return body.strip().lower() == "anita"


def blocker(tid, rest, ends):
    if m := WAITS_TAG.search(rest):
        return f"waits for {m.group(1).strip()}"
    for w in wait_items(tid, rest, ends):
        if not w["pending"]:
            continue
        kind, item = w["kind"], w["item"]
        if kind == "phrase":
            return invalid_wait(item)
        if kind == "job":
            return f"its rebuild job {item} is in the queue: {w['why'] or 'pending'}"
        if kind == "ask":
            return f"waits for her answer to {item} ({ends['asks'][item]})"
        return f"waits for {item}" + (", still open" if kind == "task" else "")


def after_items(body):
    """The items of an {after:...} tag: "T-1, T-2 and v0.6" -> ["T-1", "T-2", "v0.6"]."""
    return [x.strip() for x in AFTER_SEP.split(body.strip()) if x.strip()]


def join_items(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 2 else " and ".join(items)


def drop_after_ids(rest, gone):
    """A head line's rest with the task ids in gone taken out of its {after:...}: the tag goes when nothing is left.
    Only an item that is a bare task id counts. Ask ids and releases stay."""
    m = AFTER_TAG.search(rest)
    if not m:
        return rest
    items = after_items(m.group(1))
    left = [x for x in items if not (PURE_ID.match(x) and x in gone)]
    if len(left) == len(items):
        return rest
    return rest[:m.start()] + (f"{{after:{join_items(left)}}} " if left else "") + rest[m.end():]


def waiting_counts(heads):
    """Open task id -> how many open tasks wait on it through {after:} tags, directly or down a chain."""
    named_by = {}
    for t, rest in heads.items():
        m = AFTER_TAG.search(rest)
        for dep in re.findall(r"T-\d+", m.group(1)) if m else []:
            named_by.setdefault(dep, []).append(t)
    out = {}
    for t in heads:
        seen, todo = {t}, [t]
        while todo:
            new = set(named_by.get(todo.pop(), [])) - seen
            seen |= new
            todo += new
        out[t] = len(seen) - 1
    return out


def chain_first(ids, heads):
    """The one order of Up next and the watch's lists (her 12-08): the head of the longest chain, the task most open tasks
    wait on, first; ties keep the order given."""
    n = waiting_counts(heads)
    return sorted(dict.fromkeys(ids), key=lambda t: -n.get(t, 0))


def start_candidates(r, ends=None):
    """(agents, upnext, others, titles) for the board watch, the one place that says what can be
    started: agents are the board's (notes/board-live.json); upnext the ready tasks of the queue and others the rest of
    the ready tasks, both in chain_first order (ties: queue order; priority then file order); titles id -> plain title. Ready: P1-P3, not
    taken, no blocker, no agent already on it, not already built (built_tasks)."""
    try:
        live = r.board()
    except (OSError, ValueError):
        live = {}
    agents = live.get("agents") or []
    onboard = {a.get("task") for a in agents}
    if ends is None:
        ends = ends_of(r)
    heads = ends["heads"]
    ranked = []
    for tid, rest in heads.items():
        pr, _, tail = rest.partition(" ")
        if pr in ("P1", "P2", "P3") and "(taking" not in tail and tid not in onboard and not blocker(tid, tail, ends):
            ranked.append((pr, len(ranked), tid))
    built = built_tasks(r, {t for _, _, t in ranked})
    ranked = [x for x in ranked if x[2] not in built]
    ready = {t for _, _, t in ranked}
    upnext = chain_first((t for t in live.get("upnext") or [] if t in ready), heads)
    others = chain_first((t for _, _, t in sorted(ranked) if t not in upnext), heads)
    titles = {t: plain_title(h.partition(" ")[2]) for t, h in heads.items()}
    return agents, upnext, others, titles


def built_tasks(r, ids):
    """Those of ids whose last build's tree is still there with a report from that build saying the code is written or
    done: waiting to land, so starting it again would build it twice. A failed run or a "Fate: left" one reports too."""
    launches = run_history.jsonl(Path(r.root) / run_history.LAUNCHES)
    last = {}
    for row in launches:
        if builder_launch(row):
            last.update((t, row) for t in row.get("tasks", []) if t in ids)
    trees = Path(r.root).parent / ".tw-trees"
    open_ = {t: at for t, row in last.items() if (trees / (row.get("tree") or task_tree(t))).is_dir()
             and (at := run_history.iso_epoch(row.get("t"))) is not None}
    if not open_:
        return set()
    recs = reports.Box(r.root).since(min(open_.values()))
    return {t for t, since in open_.items()
            if any(built and (at := run_history.iso_epoch(rec.get("at"))) is not None and at >= since
                   and (is_code_written(rec) or fate_done(str(rec.get("text", ""))))
                   for rec, built in task_reports(r, t, recs, launches=launches))}


PLAN_CALL = "**Call made mid-build, "
PLAN_VERDICT = re.compile(r"\A(?!.*simpler\s+exists).*VERDICT:\s*simplest", re.S | re.I)
PLAN_FIELD = re.compile(r"\bPlan: *(?!:)(\S+?)[.,;)]*(?=\s|$)")
PLAN_BLOCK = re.compile(r"^#+ [^\n]*production files[^\n]*\n(.*?)(?=^#|\Z)", re.S | re.M | re.I)
PLAN_PATH = re.compile(
    r"(?<![\w./#-])(?:(?:[A-Za-z]:)?/)?"
    r"(?:(?:[\w.-]+/)+[\w.-]*[\w-]|(?:[\w.-]+/)+|[\w.-]+\.[A-Za-z]\w*)"
    r"(?:#[\w$*]+(?:[.-][\w$]+)*)*(?![\w/-])"   # dots and hyphens: a message file's key
)


class PlanError(ValueError):
    pass


def plan_path(r, tid, block=None):
    """An explicit plan wins. Only a task with no candidates gets a new default on its first call."""
    root = Path(r.root)
    named = set(PLAN_FIELD.findall(task_block(r, tid) if block is None else block))
    if named:
        if len(named) != 1:
            raise PlanError(f"{tid}: keep one Plan: <path> in the task: {', '.join(sorted(named))}")
        name = named.pop()
        for base in (root, root.parent):
            try:
                path = base / name
                if path.exists() and path.resolve().is_relative_to(root.parent.resolve()):
                    return str(path)
            except (OSError, ValueError, RuntimeError):
                continue
        raise PlanError(f"{tid}: Plan: {name} not found in the project, correct the task's Plan: <path>")
    notes = root / "notes"
    candidates = sorted(p for p in notes.glob(f"{tid}-*")
                        if re.fullmatch(r"-plan\d*\.md|-design.*", p.name[len(tid):]))
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise PlanError(f"{tid}: multiple plans ({names}), add Plan: <path> to the task")
    return str(candidates[0] if candidates else notes / f"{tid}-plan.md")


def plan_check(plan):
    return plan.removesuffix(".md").removesuffix("-plan") + "-check.md"


PLAN_WAIT_SECONDS = 120


def add_plan_call(r, tid, line, msg, *, deadline=None):
    if not PURE_ID.fullmatch(tid):
        return f"plan: invalid task id {tid!r}"
    rel = tid
    written = False
    try:
        with FileLock(r.lock):
            path = plan_path(r, tid)
            if not path.endswith(".md") or os.path.isdir(path):
                return f"plan: {tid}: add Plan: <path> naming a Markdown file to the task, add the message by hand"
            rel = Path(os.path.relpath(path, r.root)).as_posix()
            text, eol = read(path) if os.path.exists(path) else (f"# {tid} plan\n", "\n")
            head = ""
            if text.startswith("# "):
                title, _, text = text.partition("\n")
                head = title + "\n\n"
            # A handwritten call can span several lines. Keep its paragraph intact.
            text = text.lstrip("\n")
            while text.startswith(PLAN_CALL):
                call, _, text = text.partition("\n\n")
                head += call + "\n\n"
                text = text.lstrip("\n")
            write(path, head + line + "\n\n" + text, eol)
            written = True
        if Path(r.root).resolve() != twpaths.main().resolve():
            raise RuntimeError("outside the main tree")
        wait = PLAN_WAIT_SECONDS if deadline is None else max(0, int(deadline - time.monotonic()))
        script = Path(HERE).parent / "checks" / "agent-tree.mjs"
        result = subprocess.run(["node", script, "commit", "--wait-seconds", str(wait), "-m", msg, "--", f"trainworld/{rel}"],
                                cwd=Path(r.root).parent, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=wait + 60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            why = (result.stderr or result.stdout).strip()[-300:]
            raise RuntimeError(f"note written but uncommitted ({why})")
        return f"plan: committed {rel}"
    except (OSError, RuntimeError, UnicodeError, PlanError, subprocess.SubprocessError) as exc:
        action = "commit it by hand" if written else "add the message by hand"
        return f"plan: {rel}: {' '.join(str(exc).splitlines())}, {action}"


def task_block(r, tid):
    """The head line and fields of open task tid, or ""."""
    if not os.path.exists(r.tasks):
        return ""
    lines = read(r.tasks)[0].split("\n")
    hits = find_head(lines, tid)
    return "\n".join(lines[hits[0]:block_end(lines, hits[0])]) if len(hits) == 1 else ""


def plan_files(r, tid, block):
    return files_for_plan(plan_path(r, tid, block))


def files_for_plan(plan):
    if os.path.isdir(plan):
        return [os.path.join(d, f) for d, _, fs in os.walk(plan) for f in fs]
    return [p for p in (plan, plan_check(plan)) if os.path.isfile(p)]


def production_blocks(tid, plans):
    """Collect every block so both launch paths check the entire plan."""
    blocks = {}
    for plan in plans:
        body = next(plan_texts([plan]), "")
        if sections := PLAN_BLOCK.findall(body):
            blocks[plan] = [PLAN_PATH.findall(section.replace("\\", "/")) for section in sections]
    outside = dict.fromkeys(path.partition("#")[0] for sections in blocks.values() for paths in sections
                            for path in paths if "shonei-server" in path.lower().split("/")[:-1])
    if outside:
        raise PlanError(f"{tid}: trainworld workers cannot write {', '.join(outside)}. "
                        "File the shonei-server part as its own task before launch.")
    return blocks


def plan_entries(tid, plans, override=None):
    """The plan's Production-file entries, or --files' when it has no block."""
    blocks = [block for sections in production_blocks(tid, plans).values() for block in sections]
    if len(blocks) > 1:
        raise PlanError(f"{tid} has {len(blocks)} Production files blocks, combine them into one")
    if blocks and override is not None:
        raise PlanError(f"{tid} already has a Production files block, remove --files")
    if not blocks and not (override or "").strip(" ,"):
        raise PlanError(f"{tid} needs a Production files block or --files (use --files none for no files)")
    return blocks[0] if blocks else ([] if override == "none" else override.split(","))


def refused_files_message(refused):
    return "name each file with its folder from trainworld/: " + ", ".join(refused)


def task_tree(tid):
    return "t" + tid[2:]


STARTABLE_SECONDS = 60


def overlap_answers(r, items):
    """checks/overlap.mjs startable's answer per {tree, entries} item, None for each when it can't run. Kept
    STARTABLE_SECONDS for the same items and board holders, so the watch and the board stay quick."""
    holders = [(a.get("tree"), a.get("files")) for a in r.board().get("agents") or []]
    key = hashlib.sha1(json.dumps([items, holders]).encode()).hexdigest()
    cache = Path(r.root) / "notes" / "startable-cache.json"
    now = time.time()
    try:
        kept = {k: v for k, v in json.loads(cache.read_text(encoding="utf-8")).items() if now - v[0] < STARTABLE_SECONDS}
    except (OSError, ValueError):
        kept = {}
    if key in kept:
        return kept[key][1]
    cmd = ["node", os.path.join(HERE, "..", "checks", "overlap.mjs"), "startable",
           "--maps", os.path.dirname(os.path.abspath(r.root))]
    try:
        p = subprocess.run(cmd, input=json.dumps(items), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        answers = json.loads(p.stdout) if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        answers = None
    if answers is None:
        return [None] * len(items)
    kept[key] = [now, answers]
    try:
        shared_lock.write_atomic(cache, json.dumps(kept))
    except OSError:
        pass
    return answers


def to_commit(problems):
    """What must be committed before a task with these launch_refusal problems starts: "" when nothing stands in the way,
    None when a commit alone would not start it (a failed git status names nothing to commit)."""
    if not problems:
        return ""
    if len(problems) == 1 and problems[0][0] == "commit":
        return problems[0][1].partition(": commit ")[2].removesuffix(" first") or None


def startability(r, ids, apart=False):
    """{tid: (problems, command)}: the command that starts each task and why it would be refused now, as
    launch_refusal's (kind, message) pairs; no problems starts it. apart: also refuse a task that meets the files of one
    before it in ids that can start, so all that pass can start together."""
    if not ids:
        return {}
    trivial = r.board().get("upnext_trivial") or {}
    found, items, plans = {}, {}, {}
    for t in ids:
        try:
            plans[t] = plan_files(r, t, task_block(r, t))
            items[t] = plan_entries(t, plans[t])
        except PlanError as exc:
            found[t] = [("plan", str(exc))]
    answers = dict(zip(items, overlap_answers(r, [{"tree": task_tree(t), "entries": e} for t, e in items.items()])))
    taken = set()
    ends = ends_of(r, [])
    dirty = uncommitted_plans(r.root, plans)
    again_possible = run_history.may_reach(r.root, {t: task_tree(t) for t in answers}, RETRY_RUNS)
    past = run_history.sources(r.root) if again_possible else None
    for t, ans in answers.items():
        if ans is None:
            found[t] = [("overlap", "the overlap check (checks/overlap.mjs) could not run")]
        elif ans["refused"]:
            found[t] = [("plan", refused_files_message(ans["refused"]))]
        else:
            blocked = "; ".join(f"waits for {b['owner']}: {b['what']}" if b.get("owner") else b["line"] for b in ans["blocks"])
            found[t] = launch_refusal(r, [t], task_tree(t), ans["files"], trivial=trivial.get(t), overlap=lambda *_: blocked,
                                      ends=ends, uncommitted=lambda *_, t=t: dirty.get(t))
            if t in again_possible and to_commit(found[t]) is not None:
                if again := retry_state(r, [t], task_tree(t), src=past)[0]:
                    found[t] = [("retry", again)]
            if apart and to_commit(found[t]) is not None:
                if first := taken.intersection(ans.get("meets", ())):
                    found[t] = [("overlap", f"waits for {', '.join(sorted(first))}, which would start with the same files")]
                else:
                    taken.add(task_tree(t))
    return {t: (found[t], f"brief.py {t}" + (f' --trivial "{trivial[t]}"' if trivial.get(t) else "")) for t in ids}


def startable_upnext(r, ids):
    """(the ids that can start now, {tid: why not} for the rest)."""
    found = startability(r, ids)
    waits = {t: re.sub(r"^Not launched: (T-\d+: )?", "", found[t][0][0][1]) for t in ids if found[t][0]}
    return [t for t in ids if t not in waits], waits


def plan_problem(r, tid):
    """Why tid has no checked plan, or None: a plan file, and VERDICT: simplest (without simpler exists) in one of them."""
    try:
        files = plan_files(r, tid, task_block(r, tid))
    except PlanError as exc:
        return str(exc)
    return plan_check_problem(tid, files)


def plan_check_problem(tid, files):
    if not files:
        return f"no plan (notes/{tid}-plan.md or \"Plan: <path>\" in its block)"
    if not any(PLAN_VERDICT.search(text) for text in plan_texts(files)):
        return 'plan not checked: no "VERDICT: simplest"'
    return None


def uncommitted_plan_error(root, paths):
    """Error naming any existing file in paths that is untracked or differs from HEAD in root's git repo, or None.
    Returns None when root is not inside a git repo (a --root test copy without git)."""
    return uncommitted_plans(root, {None: paths}).get(None)


def uncommitted_plans(root, plans):
    """{key: uncommitted_plan_error} for the keys of plans ({key: paths}) that have one, from one git status over all."""
    existing = {k: [os.path.abspath(p) for p in paths if os.path.exists(p)] for k, paths in plans.items()}
    if not any(existing.values()):
        return {}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        top_r = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                               capture_output=True, text=True, encoding="utf-8", timeout=15, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return {}
    if top_r.returncode != 0 or not top_r.stdout.strip():
        return {}
    top = Path(top_r.stdout.strip()).resolve()
    mine = {}
    for k, paths in existing.items():
        for p in paths:
            try:
                mine.setdefault(k, set()).add(Path(p).resolve().relative_to(top).as_posix())
            except ValueError:
                continue
    rels = sorted(set().union(*mine.values()))
    if not rels:
        return {}
    try:
        st = subprocess.run(["git", "-C", str(top), "status", "--porcelain", "-z", "--untracked-files=all", "--", *rels],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15, creationflags=flags)
    except (OSError, subprocess.SubprocessError) as e:
        return dict.fromkeys(mine, f"could not check git status of plan files: {e}")
    if st.returncode != 0:
        return dict.fromkeys(mine, f"could not check git status of plan files: {(st.stderr or st.stdout).strip()}")
    dirty = []
    parts = st.stdout.split("\0")
    i = 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if len(entry) < 4:
            continue
        if entry[0] in ("R", "C"):   # -z appends the original path as a second NUL-terminated field
            i += 1
        path = entry[3:]
        if path not in dirty:
            dirty.append(path)
    return {k: f"plan is not committed at HEAD: commit {', '.join(found)} first"
            for k, paths in mine.items() if (found := [p for p in dirty if p in paths])}


def warn_old_plan(r, ids):
    """A caution, never a refusal (her 12-08): a plan whose newest file was last saved over PLAN_OLD_DAYS ago may
    no longer fit the code."""
    for tid in ids:
        try:
            files = plan_files(r, tid, task_block(r, tid))
        except PlanError as exc:
            print(exc)
            continue
        days = (time.time() - max(map(os.path.getmtime, files))) / 86400 if files else 0
        if days > PLAN_OLD_DAYS:
            print(f"caution: {tid}'s plan is {days:.0f} days old; re-check it against the current code before launch")


def world_task(rest):
    """Whether a head line's tasks belong to the world-data orchestrator: every {L:} tag names one of WORLD_LINES."""
    tags = LTAG.findall(rest)
    return bool(tags) and all(t.strip() in WORLD_LINES for t in tags)


def plan_texts(files):
    """The text of each readable plan file."""
    for p in files:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                yield f.read()
        except OSError:
            continue


def option_reason(a, option, who):
    raw = getattr(a, option, None)
    if raw is None:
        return ""
    reason = " ".join(raw.split())
    if not reason and option == "trivial":
        return ""
    if len(reason) < REASON_MIN_CHARS:
        print(f"{who}: give --{option.replace('_', '-')} a real reason (at least {REASON_MIN_CHARS} characters)")
        return None
    return reason


def cmd_upnext(r, a):
    b = r.board()
    ends = ends_of(r)
    have = ends["heads"]
    q = chain_first(b.get("upnext") or [], have)   # --at counts places as listed
    if a.action == "list":
        waits = startable_upnext(r, start_candidates(r, ends)[1])[1]
        for i, t in enumerate(q, 1):
            why = blocker(t, have[t], ends) if t in have else None
            print(f"{i}. {t}" + (f"  (blocked: {why})" if why else f"  ({waits[t]})" if t in waits else ""))
        if not q:
            print("queue is empty")
        return 0
    ids = []
    for t in a.ids:
        t = t.strip()
        if t and t not in ids:
            ids.append(t)
    if a.action == "add":
        trivial = option_reason(a, "trivial", "upnext add")
        if trivial is None:
            return 2
        new = []
        for t in ids:
            if t not in have:
                print(f"{t}: not an open task, skipped")
            elif t in q:
                print(f"{t}: already queued, skipped")
            elif why := blocker(t, have[t], ends):
                print(f"{t}: {why}, so not queued (Up next holds tasks that can start)")
            elif not trivial and (why := plan_problem(r, t)):
                print(f"{t}: {why}, so not queued (Up next holds planned tasks; a simple one: --trivial \"<why>\")")
            else:
                new.append(t)
                if trivial and plan_problem(r, t):
                    b.setdefault("upnext_trivial", {})[t] = trivial
        if not new:
            return 1
        at = len(q) if a.at is None else max(0, min(len(q), a.at - 1))
        q[at:at] = new
        q = chain_first(q, have)
        print(f"queued {', '.join(f'{t} at {q.index(t) + 1}' for t in new)}")
        warn_old_plan(r, new)
    else:
        gone = [t for t in ids if t in q]
        for t in ids:
            if t not in q:
                print(f"{t}: not queued")
        if not gone:
            return 1
        b["upnext"] = q
        drop_upnext(b, gone)
        q = b["upnext"]
        print(f"removed {', '.join(gone)}")
    b["upnext"] = q
    r.save_board(b)
    return 0


def cmd_hold(r, a):
    """hold <id> "<what it waits for>" and unhold <id>: the {waits:} tag of a task only the orchestrator knows is held."""
    text, eol = read(r.tasks)
    lines = text.split("\n")
    hits = find_head(lines, a.id)
    if len(hits) != 1:
        print(f"{a.id}: {'not open in TASKS.md' if not hits else 'several head lines'}")
        return 1
    line = lines[hits[0]]
    held = WAITS_TAG.findall(line)
    if any(map(her_wait, held)):
        print(f"{a.id}: waits for her answer, which hold and unhold leave alone")
        return 1
    if a.cmd == "unhold":
        if not held:
            print(f"{a.id}: not held")
            return 1
        lines[hits[0]] = WAITS_TAG.sub("", line)
    else:
        reason = " ".join(a.reason.split())
        if len(reason) < REASON_MIN_CHARS or her_wait(reason):
            print(f"{a.id}: say what it waits for (at least {REASON_MIN_CHARS} characters; a question for her is add --need)")
            return 2
        if m := NO_HOLD.search(reason):
            print(f"{a.id}: not held: {m.group(0)!r}. Cores, a busy or quiet computer, a speed run and a landing keep no "
                  "task from starting.")
            return 2
        line = WAITS_TAG.sub("", line)
        start = HEAD.match(line).start(3)
        tags = TAG_RUN.match(line[start:])
        at = start + (tags.end() if tags else 0)
        lines[hits[0]] = f"{line[:at]}{{waits:{reason}}} {line[at:]}"
    write(r.tasks, "\n".join(lines), eol)
    print(lines[hits[0]])
    return 0


def mark_heads(lines, ids, agent):
    """Add the taking mark for agent to each id's head line in lines (edited in place). Returns (held, changed): the ids
    agent holds now (an id it already holds counts) and the ids whose lines changed."""
    today = date.today().isoformat()
    held, changed = [], []
    for tid in ids:
        hits = find_head(lines, tid)
        if len(hits) != 1:
            print(f"{tid}: {'not found' if not hits else 'several head lines'}, skipped")
            continue
        l = lines[hits[0]]
        hm = HEAD.match(l)
        n_words = len(plain_title(hm.group(3)).split()) if hm else 0
        if n_words > TITLE_WORDS:
            print(f"{tid}: title is {n_words} words (at most {TITLE_WORDS}); shorten it first, skipped")
            continue
        mark = TAKING.search(l)
        if mark:
            if mark.group(1).strip() == agent:
                held.append(tid)
                print(f"{tid}: already marked for {agent}")
            else:
                print(f"{tid}: already marked taking by {mark.group(1).strip()}, skipped")
            continue
        if l.endswith(" Open."):
            l = l[: -len(" Open.")]
        lines[hits[0]] = f"{l} (taking, {today}, agent {agent})"
        held.append(tid)
        changed.append(tid)
    return held, changed


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def put_on_board(b, agent, held, model=None, tree=None, no_task=None):
    """The board entry for agent, made if it is not there, with held added to its tasks."""
    mine = next((x for x in b["agents"] if x["name"] == agent), None)
    if mine is None:
        mine = {"name": agent, "task": "", "model": model or "", "started": utc_now()}   # board.js shows it as "N min"
        b["agents"].append(mine)
    have = [t.strip() for t in mine["task"].split(",") if t.strip()]
    mine["task"] = ", ".join(have + [t for t in held if t not in have])
    if model:
        mine["model"] = model
    if tree:
        mine["tree"] = tree
    mine.pop("what", None)
    if mine["task"]:
        mine.pop("no_task", None)
    elif no_task:
        mine["no_task"] = no_task
    return mine


def take(r, ids, agent, model=None, tree=None, launch=False, readonly=None, files=None, no_task=None):
    """A launch needs every requested claim. A start can pick up any available subset."""
    text, eol = read(r.tasks)
    lines = text.split("\n")
    held, changed = mark_heads(lines, ids, agent)
    required = len(ids) if launch else 1
    if len(held) < required:
        return 1
    if changed:
        write(r.tasks, "\n".join(lines), eol)
        for tid in changed:
            print(f"{tid}: marked")
    b = r.board()
    mine = put_on_board(b, agent, held, model=model, tree=tree, no_task=no_task)
    if launch:
        mine["started"] = utc_now()   # overlap.mjs: an earlier run's "Code written" says nothing about this one
        mine.pop("readonly", None)
        if readonly:
            mine["readonly"] = readonly
        mine.pop("files", None)
        if files:
            mine["files"] = files
    gone = drop_upnext(b, held)
    r.save_board(b)
    if gone:
        print(f"up next: dropped {', '.join(gone)}")
    print(f"board: {agent} on {mine['task'] or 'no task'}")
    return 0


def cmd_start(r, a):
    return take(r, a.ids, a.agent, model=a.model, tree=a.tree)


def retire_stale_on_tree(r, tree, exclude=None):
    """Release prior board rows on tree whose runner state.json is non-'running' or whose PID is dead."""
    b = r.board()
    others = [x for x in (b.get("agents") or []) if (x.get("tree") or x.get("name")) == tree and x.get("name") != exclude]
    stale = run_history.stale_runner_agents(r.root, others)
    if not stale:
        return []
    gone = release(r, stale, match_tree=False)
    if gone:
        print(f"board: retired stale on tree {tree}: {', '.join(gone)}")
    return gone


def launch_refusal(r, ids, tree, files, readonly=None, trivial=None, overlap=None, ends=None, uncommitted=None):
    """Ordered refusals shared by launch and the watch, which can suggest fixing a lone commit refusal."""
    problems = []
    if ids:
        ends = ends_of(r, []) if ends is None else ends
        for tid in ids:
            if why := next(wait_problems(tid, ends["heads"].get(tid, ""), ends, single=False), None):
                problems.append(("wait", f"Not launched: {tid}: {why}"))
    if not readonly:
        for t in ids:
            try:
                plans = plan_files(r, t, task_block(r, t))
                production_blocks(t, plans)
            except PlanError as exc:
                problems.append(("plan", f"Not launched: {exc}"))
                continue
            if tree and not trivial:
                if why := plan_check_problem(t, plans):
                    problems.append(("plan", f"Not launched: {t}: {why} (run the plan check first, or relaunch with --trivial \"<why>\" for a simple task)"))
                elif why := (uncommitted or uncommitted_plan_error)(r.root, plans):
                    problems.append(("commit", f"Not launched: {t}: {why}"))
        if tree and (why := (overlap or overlap_refusal)(r, tree, files)):
            problems.append(("overlap", why))
    return problems


def add_her_ok(parser):
    parser.add_argument("--her-ok", help=f"Anita's own words approving more than {MAX_AGENTS} agents at once")


def board_allows(board, names, args, replacing_tree=None):
    """Hold the tasks lock through the board write. Only launch retires another name on the same tree."""
    staying = {x["name"] for x in board["agents"]
               if x["name"] in names or not (replacing_tree and x.get("tree") == replacing_tree)}
    added = set(names) - staying
    if added and len(staying) + len(added) > MAX_AGENTS and not (getattr(args, "her_ok", None) or "").strip():
        print(f"Not launched: {len(staying)} agents are on the board and her max is {MAX_AGENTS}. Release a finished one, "
              "or ask her and relaunch with --her-ok \"<her words>\".")
        return False
    return True


def cmd_launch(r, a):
    """Record only accepted launches. Bench tasks identify the run without reserving the work."""
    ids = [t.strip() for t in (a.task or "").split(",") if t.strip()]
    if len(a.names) > 1 and (ids or a.tree):
        print("--task and --tree go with one agent name")
        return 2
    bench_only = option_reason(a, "bench_only", "Not launched")
    if bench_only is None:
        return 2
    readonly = "bench" if bench_only else next((k for k in ("design", "review") if getattr(a, k, False)), None)
    no_task = (getattr(a, "no_task", None) or "").strip()
    if not board_allows(r.board(), a.names, a, a.tree):
        return 2
    if readonly != "review" and not ids and not no_task:
        ids = task_in_names(r, a.names + [a.tree or ""]) if len(a.names) == 1 else []
        print(f"launch: --task {ids[0]}, from the name or tree" if ids else
              "warning: a launch with no task: writing runs count by tree only (--task, or --no-task \"<why>\" to say why)")
    trivial = option_reason(a, "trivial", "Not launched")
    if trivial is None:
        return 2
    files = [] if bench_only else [f.strip() for f in (getattr(a, "files", None) or "").split(",") if f.strip()]
    if problems := launch_refusal(r, ids, a.tree, files, readonly, trivial):
        print(problems[0][1])
        return 2
    if (ids or a.tree) and not readonly:
        warn_landed_in_pieces(r, ids)
        warn_old_plan(r, ids)
        if not retry_gate(r, ids, a.tree or a.names[0], a.diagnosis, getattr(a, "anita_ok", None)):
            return 2
    claims = [] if bench_only else ids
    for name in a.names:
        if a.tree:
            retire_stale_on_tree(r, a.tree, exclude=name)
        if not ids and any(x["name"] == name for x in r.board()["agents"]):
            print(f"board: {name} already there")
            continue
        code = take(r, claims, name, model=a.model, tree=a.tree, launch=True, readonly=readonly, files=files, no_task=no_task)
        if code:
            return code
        run_history.record_launch(r.root, name, ids, a.tree, a.diagnosis, readonly, getattr(a, "anita_ok", None),
                                  no_task, trivial, bench_only=bench_only)
    return 0


def overlap_refusal(r, tree, files):
    """checks/overlap.mjs launch's lines when the new writing tree would meet another owner's files, else ""; a check that
    can't run refuses too, so an overlap is never let through unchecked."""
    cmd = ["node", os.path.join(HERE, "..", "checks", "overlap.mjs"), "launch", tree,
           "--maps", os.path.dirname(os.path.abspath(r.root))] + (["--files", ",".join(files)] if files else [])
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as e:
        return f"launch refused: the overlap check (checks/overlap.mjs) could not run: {e}"
    if p.returncode == 0:
        return ""
    return (p.stdout + p.stderr).strip() or f"launch refused: the overlap check failed (exit {p.returncode})"


def task_in_names(r, names):
    """[the open task a name or tree carries the number of], or []."""
    named = next((m.group(1) for n in names if (m := re.search(r"(?<![a-z0-9])t-?(\d{3,})", n.lower()))), None)
    return [f"T-{named}"] if named and f"T-{named}" in open_heads(r) else []


def warn_landed_in_pieces(r, ids):
    for tid in ids:
        n = run_history.partial_landing_count(r.root, tid)
        if n >= PIECES_WARN:
            print(f"warning: {tid} has landed in pieces {n} times; split the rest into their own tasks "
                  "(docs/orchestrator/tasks.md Task-filing rules)")


def retry_gate(r, ids, tree, diagnosis, anita_ok=None):
    """False (launch refused) when this would be run RETRY_RUNS + 1 or later and no --diagnosis of DIAGNOSIS_MIN_CHARS or
    more is given; with one, RECONSIDER WORKFLOW + NOTIFY ANITA lines and True.
    At HARD_RETRY_RUNS runs, False even with a diagnosis unless anita_ok has her words."""
    why, what, past = retry_state(r, ids, tree, diagnosis, anita_ok)
    if why:
        print(why)
        return False
    if past:
        print(f"RECONSIDER WORKFLOW + NOTIFY ANITA: relaunching past the retry limit, {what}. Diagnosis: {diagnosis.strip()}\n"
              "RECONSIDER WORKFLOW + NOTIFY ANITA: reconsider whether a workflow/tooling change is needed, and report to Anita "
              "what triggered it, what workflow change to consider, and what was changed (repeat until she answers); the launch goes ahead.")
    return True


def retry_state(r, ids, tree, diagnosis=None, anita_ok=None, src=None):
    """(retry_gate's refusal or None, the run count in words, whether the task is past the retry limit)."""
    h = run_history.history(r.root, ids, tree, src=src, unlanded=True)
    if h["runs"] < RETRY_RUNS:
        return None, "", False
    what = f"{', '.join(ids) or 'no task'} / tree {tree}: {h['runs']} run(s) so far, {h['hours']:.1f} h of agent time"
    if h["runs"] >= HARD_RETRY_RUNS and not (anita_ok or "").strip():
        return (f"Not launched: {what}. A run past {HARD_RETRY_RUNS} needs Anita's go-ahead, and --diagnosis alone does not replace it.\n"
                f"Ask her first, then relaunch with --anita-ok \"<her words>\" (plus --diagnosis), "
                f"or split, re-scope or close the task."), what, True
    if len((diagnosis or "").strip()) < DIAGNOSIS_MIN_CHARS:
        return (f"Not launched: {what}. This task has had {RETRY_RUNS} runs already. A further run starts only with a short diagnosis "
                f"of why the earlier ones did not finish (--diagnosis \"<the premise every failed run assumed, in one sentence, the observation that tested it, what this brief changes>\", "
                f"{DIAGNOSIS_MIN_CHARS}+ characters), or split, re-scope or close the task."), what, True
    return None, what, True


def release_marks(text, names):
    """TASKS text with the taking marks of these agents taken off."""
    out = []
    for l in text.split("\n"):
        if HEAD.match(l):
            l = TAKING.sub(lambda m: "" if m.group(1).strip() in names else m.group(0), l)
        out.append(l)
    return "\n".join(out)


def release(r, keys, match_tree=True):
    """Take agents off the board and clear their taking marks (keys: board names, plus trees when match_tree=True).
    Call it inside the lock. Returns the names released."""
    b = r.board()
    names = {x["name"] for x in b["agents"] if x["name"] in keys or (match_tree and x.get("tree") in keys)}
    names |= {k for k in keys if k in r.taken_by(read(r.tasks)[0])}
    if not names:
        return []
    text, eol = read(r.tasks)
    new = release_marks(text, names)
    if new != text:
        write(r.tasks, new, eol)
    b["agents"] = [x for x in b["agents"] if x["name"] not in names]
    r.save_board(b)
    return sorted(names)


def refresh_board(root):
    """Fire-and-forget board/build.py refresh for the main tree; skips test roots."""
    if not twpaths.is_main(root):
        return False
    script = os.path.join(os.path.abspath(root), "board", "build.py")
    if not os.path.exists(script):
        return False
    try:
        subprocess.Popen(
            [sys.executable, script],
            cwd=os.path.dirname(os.path.abspath(root)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return True
    except OSError:
        return False


def cmd_release(r, a):
    gone = release(r, set(a.keys))
    print(f"released {', '.join(gone)}" if gone else f"nothing to release for {', '.join(a.keys)}")
    return 0


def cmd_set(r, a):
    """Board header fields the orchestrator and the 8800 rebuild keep current."""
    b = r.board()
    if a.orchestrator:
        b["orchestrator"] = a.orchestrator
    if a.build:
        k, _, v = a.build.partition("=")
        b.setdefault("builds", {})[k] = v
    r.save_board(b)
    print(f"board: orchestrator {b.get('orchestrator')}; builds {b.get('builds')}")
    return 0


FIELD_RE = re.compile(r"^  - (Need from Anita|Context|Goal):(.*)$")
TAG_RUN = re.compile(r"^(?:" + TAG_RE.pattern + ")+")


def rewrite_open(lines, tid, title, context, goal):
    """The block of open task tid with its title, Context and Goal replaced (None keeps one), or (None, message).
    Priority, tags, taking mark, Need from Anita, Other and any other line stay as they are. Word limits as in check."""
    hits = find_head(lines, tid)
    if len(hits) != 1:
        return None, f"{tid}: {'not open in TASKS.md (archived or never filed)' if not hits else 'several head lines'}"
    i = hits[0]
    j = block_end(lines, i)
    pri, rest = HEAD.match(lines[i]).group(2), HEAD.match(lines[i]).group(3)
    mark = TAKING.search(rest)
    tags = TAG_RUN.match(TAKING.sub("", rest))
    tagtext = tags.group(0).strip() + " " if tags else ""
    old_title = plain_title(rest)
    title = old_title if title is None else " ".join(title.split())
    problems = [p for p in [title_problem(title)] if p]
    kept, fields = [], {}
    for l in lines[i + 1:j]:
        m = FIELD_RE.match(l)
        if m and m.group(1) in ("Context", "Goal"):
            fields[m.group(1)] = m.group(2).strip()
        else:
            kept.append(l)
    if context is not None:
        fields["Context"] = " ".join(context.split())
    if goal is not None:
        fields["Goal"] = " ".join(goal.split())
    if not fields.get("Context"):
        problems.append("a Context is needed")
    for k, v in fields.items():
        if len(v.split()) > FIELD_WORDS[k]:
            problems.append(f"{k} is {len(v.split())} words (at most {FIELD_WORDS[k]}); detail goes in notes/{tid}.md")
    if problems:
        return None, f"{tid}: " + "; ".join(problems)
    need = [l for l in kept if l.startswith("  - Need from Anita:")]
    other = [l for l in kept if l not in need]
    block = [f"- {tid} [{pri}] {tagtext}{title}{mark.group(0) if mark else ''}"] + need + [f"  - Context: {fields['Context']}"]
    if fields.get("Goal"):
        block.append(f"  - Goal: {fields['Goal']}")
    return (i, j, block + other), None


def section_bounds(lines):
    """Heading, start, end without trailing blanks, and whether the heading is in Someday."""
    heads = [(i, len(m.group(1)), m.group(2).strip()) for i, l in enumerate(lines) if (m := re.match(r"^(##+) (.*)$", l))]
    out, someday = [], False
    for n, (i, depth, name) in enumerate(heads):
        if depth == 2:
            someday = name.lower() == "someday"
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        out.append((name, i, end, someday))
    return out


def automatic_position(lines, bounds, areas, a):
    parked = a.priority == "P4"
    neighbour = best = None
    most = 0
    fallback = len(lines)
    for _, start, end, someday in bounds or [("", -1, len(lines), False)]:
        if someday != parked:
            continue
        fallback = end
        count = 0
        for i in range(start + 1, end):
            if (head := HEAD.match(lines[i])) and (tag := LTAG.search(head[3])):
                if tag[1] == a.line:
                    neighbour = block_end(lines, i)
                if areas[a.line] and areas.get(tag[1]) == areas[a.line]:
                    count += 1
        if count > most and not parked:
            best, most = end, count
    return neighbour or best or fallback


def line_areas(ltext):
    slugs = {}
    area = None
    for line in ltext.splitlines():
        if line.startswith("## "):
            match = re.search(r"\{area:([^}]+)\}", line)
            area = match[1] if match else None
        elif line.startswith("- ") and " | " in line:
            slugs[line[2:].split(" |")[0].strip()] = area
    return slugs


def build_task(lines, bounds, ltext, atexts, a, tw=None):
    """(insert index, block lines, notes) for a new task, or (None, None, message). Reads only."""
    tid = a.id
    if not re.fullmatch(r"T-\d+", tid):
        return None, None, f"{tid}: an id looks like T-4880 (the one your brief gives you)"
    if find_head(lines, tid) or any(re.search(rf"^- {tid} \[", t, re.M) for t in atexts):
        return None, None, f"{tid}: already open in TASKS.md or archived in ARCHIVE.md; a new task needs an id nobody has used"
    areas = line_areas(ltext)
    if a.line not in areas:
        return None, None, f"{tid}: line '{a.line}' is not in LINES.md (a new task joins an existing line or adds one there first)"
    title = " ".join(a.title.split())
    fields = {"Need from Anita": a.need, "Context": a.context, "Goal": a.goal}
    fields = {k: " ".join(v.split()) for k, v in fields.items() if v}
    problems = [p for p in [title_problem(title)] if p]
    if re.search(TAG_START, title):
        problems.append("title carries a tag; give --line, --serves, --after and --need instead")
    serves = []
    if getattr(a, "serves", None) is not None:
        serves = goals.split_ids(a.serves)
        try:
            goals.validate(goals.read_goals(tw or twpaths.main()), serves)
        except ValueError as exc:
            problems.append(str(exc))
    for k, v in fields.items():
        if len(v.split()) > FIELD_WORDS[k]:
            problems.append(f"{k} is {len(v.split())} words (at most {FIELD_WORDS[k]}); detail goes in notes/{tid}.md")
    if "Context" not in fields:
        problems.append("a Context is needed")
    after = " ".join(a.after.split()) if a.after is not None else None
    if after is not None:
        if "{" in after or "}" in after:
            problems.append(invalid_wait(after))
        else:
            ends = ends_of(Root(tw or twpaths.main()), [], heads=heads_of("\n".join(lines)))
            problems.extend(wait_problems(tid, f"{{after:{after}}}", ends, ended=True))
    if problems:
        return None, None, f"{tid}: " + "; ".join(problems)
    tags = f"{{L:{a.line}}}" + (" {waits:Anita}" if "Need from Anita" in fields else "") + (f" {{after:{after}}}" if after else "")
    if serves:
        tags += f" {{goal:{','.join(serves)}}}"
    block = [f"- {tid} [{a.priority}] {tags} {title}"]
    for k in ("Need from Anita", "Context", "Goal"):
        if k in fields:
            block.append(f"  - {k}: {fields[k]}")
    if a.other:
        block.append(f"  - Other: {' '.join(a.other.split())}")
    if a.section:
        want = a.section.strip().lower()
        hit = [b for b in bounds if b[0].lower() == want] or [b for b in bounds if b[0].lower().startswith(want)]
        if not hit or len({b[0].lower() for b in hit}) > 1:
            return None, None, f"{tid}: --section '{a.section}' matches {len(hit)} headings; headings: " + "; ".join(b[0] for b in bounds)
        name, s, e, someday = hit[0]
        if someday and a.priority != "P4":
            return None, None, f"{tid}: Someday holds P4 tasks only"
        return e, block, f"{tid}: using first '{name}' heading at line {s + 1}" if len(hit) > 1 else None
    return automatic_position(lines, bounds, areas, a), block, None


def next_id(r, texts):
    """The first id past the highest filed task that no task list mentions and no notes/ file or folder is named for."""
    filed = [int(n) for t in texts for n in re.findall(r"^- T-(\d+)\b", t, re.M)]
    used = {int(n) for t in texts for n in re.findall(r"\bT-(\d+)", t)}
    used |= {int(m.group(1)) for p in Path(r.root, "notes").rglob("T-*") if (m := re.match(r"T-(\d+)", p.name))}
    n = max(filed, default=0) + 1
    while n in used:
        n += 1
    return f"T-{n}"


def cmd_add(r, a):
    """File a new task in the main tree's TASKS.md under the format and word limits (docs/orchestrator/tasks.md "Task fields")."""
    text, eol = read(r.tasks)
    lines = text.split("\n")
    ltext, leol = read(r.lines)
    atexts = [read(p)[0] for p in [r.archive] + sorted(glob.glob(os.path.join(r.root, "ARCHIVE-to-*.md")))]
    if a.id == "next":
        a.id = next_id(r, [text, *atexts])
    at, block, message = build_task(lines, section_bounds(lines), ltext, atexts, a, r.root)
    if message:
        print(message)
    if block is None:
        return 1
    if a.dry_run:
        print(f"{a.id}: would be filed after line {at}:\n" + "\n".join(block))
        return 0
    lines[at:at] = block
    write(r.tasks, "\n".join(lines), eol)
    print(f"{a.id}: filed in {r.tasks}:\n" + "\n".join(block))
    ll = ltext.split("\n")
    for n, l in enumerate(ll):
        if l.startswith(f"- {a.line} |") and "| done:" in l:
            ll[n] = re.sub(r"\s*\| done:[^|]*", "", l)
            write(r.lines, "\n".join(ll), leol)
            print(f"line {a.line}: done mark taken off (it has an open task again)")
    return 0


def cmd_left(r, a):
    """A landing left the task open: rewrite its title, Context and Goal to the part that is left (docs/orchestrator/tasks.md "Task fields")."""
    text, eol = read(r.tasks)
    lines = text.split("\n")
    res, err = rewrite_open(lines, a.id, a.title, a.context, a.goal)
    if err:
        print(err)
        return 1
    i, j, block = res
    ends = ends_of(r, [], heads=heads_of(text))
    for head in {lines[i], block[0]}:
        if why := next(wait_problems(a.id, head, ends), None):
            print(f"{a.id}: {why}")
            return 1
    if a.dry_run:
        print(f"{a.id}: would become\n" + "\n".join(block))
        return 0
    lines[i:j] = block
    write(r.tasks, "\n".join(lines), eol)
    print(f"{a.id}: still open, now\n" + "\n".join(block))
    return 0


def bare(line):
    """A report or notes line without its markdown (bold, code, heading, list marks), lower case."""
    return re.sub(r"[*`]", "", line).lstrip("#->  \t").strip().lower()


WORKER_KINDS = {kind for kind, _ in run_history.RUNNER_DIRS}


def is_code_written(rec):
    return bare(reports.first_line(rec)).startswith("code written")


def task_launches(root, tid):
    return [row for row in run_history.jsonl(Path(root) / run_history.LAUNCHES) if tid in row.get("tasks", [])]


def builder_launch(row):
    return not (run_history.readonly_kind(row) or row.get("bench_only"))


def task_reports(r, tid, recs=None, launches=None):
    """Task reports in time order (all of them, or those among recs), paired with whether they came from a builder."""
    import builder
    rows = task_launches(r.root, tid) if launches is None else [row for row in launches if tid in row.get("tasks", [])]
    by_name = {row["name"]: row for row in rows}
    for rec in reports.Box(r.root).all() if recs is None else recs:
        kind = rec.get("kind")
        tids = [x.strip() for x in str(rec.get("task") or "").split(",")]
        if tid not in tids or kind == "message":
            continue
        worker = kind in WORKER_KINDS or (rec.get("agent_type") == builder.AGENT_TYPE and kind in ("handback", "final-text"))
        yield rec, worker and builder_launch(by_name.get(rec.get("name"), {}))


def closing_reports(r, tid):
    """Newest completed builder report and later supporting reports, each with its relative path."""
    box = reports.Box(r.root)

    def located(rec):
        name = rec["id"] + ".json"
        path = os.path.join(box.dir, name)
        if not os.path.exists(path):
            path = os.path.join(box.readdir, name)
        return rec, os.path.relpath(path, r.root)

    later = []
    for rec, built in reversed(list(task_reports(r, tid))):
        if is_code_written(rec):
            continue
        if built:
            return located(rec), later[::-1]
        later.append(located(rec))
    return (None, None), later[::-1]


def newest_report(r, tid):
    worker, _ = closing_reports(r, tid)
    return worker


def fate_of(text):
    """Last Fate line with its one-based report line number."""
    lines = text.split("\n")
    for n in range(len(lines), 0, -1):
        line = bare(lines[n - 1])
        if line.startswith("fate:"):
            return n, line


def fate_done(text):
    fate = fate_of(text)
    return fate is not None and fate[1][5:].strip() == "done"


def open_work(r, tid, notes=None, tree=None):
    """Why task tid is not done, one reason per finding with its file and line; [] when nothing says so. Reads the newest
    builder report for the task (its Fate line; an older report without one: a line starting "Not done") and the headings
    of notes/T-<id>.md and the --notes file (in the main tree, and in tree's trainworld/ when given)."""
    rec, where = newest_report(r, tid)
    out = []
    if rec:
        text = str(rec.get("text", ""))
        if fate := fate_of(text):
            n, l = fate
            if l[5:].strip().startswith("left"):
                out.append(f"the newest report ({where}, report line {n}) says {l!r}")
        else:
            out += [f"the newest report ({where}, report line {n}) says {l[:80]!r}"
                    for n, l in enumerate(map(bare, text.split("\n")), 1) if l.startswith("not done")]
    names = {os.path.join("notes", f"{tid}.md")} | ({os.path.normpath(notes)} if notes else set())
    roots = [r.root] + ([os.path.join(tree, "trainworld")] if tree else [])
    for p in sorted({os.path.normpath(os.path.join(root, nm)) for root in roots for nm in names}):
        try:
            text = read(p)[0]
        except OSError:
            continue
        out += [f"{p}:{n} has the heading {l.strip()!r}" for n, l in enumerate(text.split("\n"), 1)
                if l.startswith("##") and "not done" in l.lower()]
    return out


def done_refusal(r, a, lines):
    """The message refusing tasks.py done, or '': a task is archived as done only when its report and notes don't say
    part is left, unless --rest names the open tasks holding that part (T-5839)."""
    rest = [t.strip() for t in (getattr(a, "rest", None) or "").split(",") if t.strip()]
    bad = [t for t in rest if t == a.id or len(find_head(lines, t)) != 1]
    if bad:
        return f"{a.id}: --rest {', '.join(bad)}: not an open task in TASKS.md (the rest goes in another open task)"
    if rest:
        return ""
    why = open_work(r, a.id, a.notes, getattr(a, "tree", None))
    if not why:
        return ""
    return (f"{a.id} is not done: " + "; ".join(why) + f". Land with --left {a.id} \"<what is left>\" to keep it open, "
            f"or file the rest and pass --rest T-y.")


def finish(r, a, how):
    text, eol = read(r.tasks)
    lines = text.split("\n")
    hits = find_head(lines, a.id)
    if len(hits) != 1:
        print(f"{a.id}: {'not found in TASKS.md' if not hits else 'several head lines'}")
        return 1
    unread = [rec for rec in reports.Box(r.root).unread() if rec.get("task") == a.id]
    err = reports.unfiled_refusal(r.root, unread)
    if err:
        print(err)
        return 1
    if jobs := unfinished_jobs(None).get(a.id):
        ids = " ".join(j["item"] for j in jobs)
        print(f"{a.id} has unfinished jobs {ids}. Use rebuildq.py drop {ids} or rebuildq.py set <id> task "
              '"T-..." to move each to an open task.')
        return 1
    if how == "done":
        err = done_refusal(r, a, lines)
        if err:
            print(err)
            return 1
        if getattr(a, "dry_run", False):
            print(f"{a.id}: may be archived as done")
            return 0
    i = hits[0]
    j = block_end(lines, i)
    head = lines[i]
    m = HEAD.match(head)
    pri, rest = m.group(2), m.group(3)
    agents = [x.strip() for x in TAKING.findall(rest)]
    rest = TAKING.sub("", rest)
    rest = re.sub(r"\{(waits|after):[^}]*\}\s*", "", rest)
    slug = (LTAG.search(rest) or [None, None])[1]
    # a head line carrying its whole old-shape text keeps only what precedes the first sentence end
    today = date.today().isoformat()
    body = (a.outcome if how == "done" else f"closed without code: {a.reason}").strip()
    if not body.endswith((".", ")")):
        body += "."
    entry = f"- {a.id} [{pri}] {rest.strip()} ({today}): {body}"
    if a.notes:
        entry += f" {a.notes}."
    if getattr(a, "rest", None):
        entry += f" Rest: {', '.join(t.strip() for t in a.rest.split(',') if t.strip())}."
    if getattr(a, "close_check", None):
        entry += " " + a.close_check.strip().rstrip(".") + "."
    # archive first: a failure between the two writes leaves the task in both files, never in neither
    atext, aeol = read(r.archive)
    k = atext.find(ARCHIVE_ANCHOR)
    if k < 0:
        print("ARCHIVE.md: anchor line not found; nothing changed. Entry:\n" + entry)
        return 1
    k = atext.index("\n", k) + 1
    write(r.archive, atext[:k] + entry + "\n" + atext[k:], aeol)
    del lines[i:j]
    freed = []
    mentions = []
    closed_id = re.compile(rf"\b{re.escape(a.id)}\b")
    for n, l in enumerate(lines):
        hm = HEAD.match(l)
        if hm:
            new = drop_after_ids(hm.group(3), {a.id})
            if new != hm.group(3):
                lines[n] = f"- {hm.group(1)} [{hm.group(2)}] {new}"
                freed.append(hm.group(1))
            if closed_id.search(new) or any(closed_id.search(field) for field in lines[n + 1:block_end(lines, n)]):
                mentions.append(hm.group(1))
    write(r.tasks, "\n".join(lines), eol)
    print(f"{a.id}: archived")
    if freed:
        print(f"{{after:{a.id}}} dropped from {', '.join(freed)}")
    if mentions:
        print(f"Open tasks mentioning {a.id}: {', '.join(mentions)}")

    if slug:
        still = [l for l in lines if HEAD.match(l) and LTAG.search(l) and LTAG.search(l).group(1) == slug]
        if not still:
            ltext, leol = read(r.lines)
            ll = ltext.split("\n")
            for n, l in enumerate(ll):
                if l.startswith(f"- {slug} |"):
                    if "| done:" in l:
                        print(f"line {slug}: already done")
                    else:
                        ll[n] = f"{l} | done:{today}"
                        write(r.lines, "\n".join(ll), leol)
                        print(f"line {slug}: done:{today} (it was the last open task)")
                    break
            else:
                print(f"line {slug}: not in LINES.md")
    else:
        print("no {L:} tag on the task; LINES.md untouched")

    taken = r.taken_by("\n".join(lines))
    b = r.board()
    for ag in agents:
        mine = next((x for x in b["agents"] if x["name"] == ag), None)
        if mine is None:
            continue
        left = taken.get(ag, [])
        if left:
            mine["task"] = ", ".join(left)
            print(f"board: {ag} still on {mine['task']}")
        else:
            b["agents"].remove(mine)
            print(f"board: {ag} dropped")
    gone = drop_upnext(b, {a.id})
    if gone:
        print("up next: dropped " + a.id)
    if agents or gone:
        r.save_board(b)
    sys.path.insert(0, HERE)
    n = reports.Box(r.root).read_task(a.id, f"tasks.py {how}")
    if n:
        print(f"agent reports: {n} for {a.id} marked read")
    if getattr(a, "declined", False):
        spec = importlib.util.spec_from_file_location("tw_requests", os.path.join(os.path.dirname(HERE), "board", "requests.py"))
        req = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(req)
        hit = req.dismiss(os.path.join(r.root, "notes", "board-requests.json"), f"Anita declined {a.id}: {a.reason}", task=a.id)
        print(f"player requests: {', '.join(hit)} dismissed" if hit else f"player requests: no group matched to {a.id}")
    print("Still to do by hand: close a parent whose last stage this was; "
          "name other open tasks it also did; DECISIONS.md if a choice was made.")
    return 0


def agent_keys(desc, prompt=""):
    """Candidate board agent names/trees for a transcript from its .meta.json description and (optional) first prompt:
      - description before ':' ("<name>: ..."), its first token ("<name> T-1 ..."), or after "in-flight:" / "T-1"
      - prompt's --agent <name>, .tw-trees/<tree> (or .tw-trees\\<tree>), or 'You are [the] [Gemini] agent `<name>`'."""
    keys = set()
    s = (desc or "").strip()
    if s:
        if s.lower().startswith("in-flight:"):
            s = s[len("in-flight:"):].strip()
        if ":" in s:
            head = s.split(":", 1)[0].strip()
            if head:
                keys.add(head)
        parts = [p for p in re.split(r"[\s:()]+", s) if p]
        if parts:
            keys.add(parts[0])
            if len(parts) > 1 and re.fullmatch(r"T-\d+", parts[0]):
                keys.add(parts[1])
    if prompt:
        for rx in (r"--agent ([\w.-]+)", r"\.tw-trees[/\\]([\w.-]+)",
                   r'You are (?:the )?(?:Gemini )?agent [`"]([\w.-]+)[`"]'):
            m = re.search(rx, prompt[:6000])
            if m:
                keys.add(m.group(1).rstrip("."))
    return keys


# The session's and runner's own logs that show an agent at work (not agy-cli.log, which is agy's own service log).
RUN_LOGS = ((("gemini", "agents"), ("agy.log", "runner.txt")),
            (("claude", "agents"), ("claude.json", "runner.txt")),
            (("codex", "agents"), ("codex.jsonl", "runner.txt")),
            (("claude", "builders"), ("guard.log",)))


def run_log_mtime(r, ag):
    """Newest write time (epoch s) of a board agent's run logs (RUN_LOGS, under artifacts/trainworld/), or None."""
    seen = [m for where, logs in RUN_LOGS for m in (_runs_mtime(r, ag, where, logs),) if m is not None]
    return max(seen, default=None)


def _runs_mtime(r, ag, where, logs):
    name = ag.get("name") or ""
    tree = ag.get("tree") or ""
    if not name and not tree:
        return None
    runs_dir = os.path.join(os.path.dirname(r.root), "artifacts", "trainworld", *where)
    if not os.path.isdir(runs_dir):
        return None
    prefixes = tuple(x + "-" for x in (name, tree) if x)
    newest = None
    try:
        entries = os.listdir(runs_dir)
    except OSError:
        return None
    for entry in entries:
        if not entry.startswith(prefixes):
            continue
        run_dir = os.path.join(runs_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        matched = False
        st_path = os.path.join(run_dir, "state.json")
        if os.path.exists(st_path):
            try:
                with open(st_path, encoding="utf-8") as f:
                    st = json.load(f)
                matched = (bool(name) and st.get("name") == name) or (bool(tree) and st.get("tree") == tree)
            except (OSError, ValueError):
                pass
        else:
            matched = any(re.fullmatch(re.escape(x) + r"-\d{8}-\d{4,6}", entry) for x in (name, tree) if x)
        if not matched:
            continue
        for fn in logs:
            try:
                m = os.path.getmtime(os.path.join(run_dir, fn))
            except OSError:
                continue
            if newest is None or m > newest:
                newest = m
    return newest


def quiet_minutes(r, ag):
    """Minutes since the newer of a board agent's board start and its own run log (RUN_LOGS), or None when neither reads."""
    try:
        started = datetime.strptime(ag.get("started", ""), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        started = None
    seen = [x for x in (started, run_log_mtime(r, ag)) if x is not None]
    return (time.time() - max(seen)) / 60 if seen else None


def git_out(cwd, *args):
    """stdout of a git call in cwd, or "" when git or the repository is not there (a --root copy)."""
    try:
        return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, encoding="utf-8", timeout=60,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def partial_landings(r, lines, seen):
    """Problems for open tasks a commit did a part of ("T-1 part ...", "T-1 stage 2 ...") more than PARTIAL_DAYS ago
    while the task's lines in TASKS.md have not changed since: the landing left the task as it was. Two git calls:
    one log, one blame of TASKS.md (its newest line time per task block; uncommitted lines count as now)."""
    cwd = os.path.dirname(r.tasks)
    newest = {}   # task id -> (commit time, subject) of its newest partial commit
    for l in git_out(cwd, "log", "-i", "-E", "--grep", "^T-[0-9]+ (parts?|stages?)\\b", "-n", "400", "--format=%ct%x09%s").split("\n"):
        ts, _, subject = l.partition("\t")
        m = PARTIAL_SUBJECT.match(subject)
        if m and ts.isdigit() and m.group(1) in seen and int(ts) > newest.get(m.group(1), (0,))[0]:
            newest[m.group(1)] = (int(ts), subject)
    if not newest:
        return []
    times = [int(l.split()[1]) for l in git_out(cwd, "blame", "--line-porcelain", "--", os.path.basename(r.tasks)).split("\n")
             if l.startswith("committer-time ")]
    if len(times) != len(lines) - (lines[-1] == ""):   # blame disagrees with the file read (edited in between, or no repository)
        return []
    now = time.time()
    problems = []
    for tid, (ts, subject) in newest.items():
        i = seen[tid] - 1
        edited = max(times[i:block_end(lines, i)])
        if now - ts > PARTIAL_DAYS * 86400 and edited <= ts:
            problems.append(f"TASKS.md:{seen[tid]} {tid}: landed '{subject[:60]}' {int((now - ts) // 86400)} day(s) ago and its text has not changed since; "
                            f"tasks.py left {tid} --context \"...\" (or done)")
    return problems


def cmd_check(r, a):
    problems = []
    text, _ = read(r.tasks)
    lines = text.split("\n")
    ltext, _ = read(r.lines)
    slugs = line_areas(ltext)
    try:
        catalog = goals.read_goals(r.root)
        goals.list_goals(r.root, gaps_only=True, catalog=catalog)
    except ValueError as exc:
        catalog = None
        problems.append(str(exc))
    try:
        agents = {x["name"]: x for x in r.board()["agents"]}
    except Exception as e:
        agents, _e = {}, problems.append(f"board-live.json: {e}")
    seen = {}
    taken = {}
    for n, l in enumerate(lines, 1):
        m = HEAD.match(l)
        if not m:
            if l.startswith("- T-"):
                problems.append(f"TASKS.md:{n}: head line not 'T-id [P#] ...': {l[:70]}")
            continue
        tid, pri, rest = m.groups()
        where = f"TASKS.md:{n} {tid}"
        if tid in seen:
            problems.append(f"{where}: duplicate id (also line {seen[tid]})")
        seen[tid] = n
        for ag in (x.strip() for x in TAKING.findall(rest)):
            taken.setdefault(ag, []).append(tid)
            if ag not in agents:
                problems.append(f"{where}: taking mark for agent '{ag}' who is not in board-live.json")
        title = TAKING.sub("", rest)
        lm = LTAG.search(title)
        if not lm:
            problems.append(f"{where}: no {{L:slug}} tag")
        elif lm.group(1) not in slugs:
            problems.append(f"{where}: line '{lm.group(1)}' is not in LINES.md")
        elif not title.startswith(lm.group(0)):
            problems.append(f"{where}: {{L:}} tag is not right after the priority")
        ids = goals.goal_ids(title)
        if catalog is not None:
            try:
                goals.validate(catalog, ids)
            except ValueError as exc:
                problems.append(f"{where}: {exc}")
        if pri in goals.OPEN and lm and slugs.get(lm[1]) == "track" and not ids:
            print(f"{where}: open track task without a goal tag")
        plain = plain_title(rest)
        if title_problem(plain):
            problems.append(f"{where}: {title_problem(plain)}")
        j = block_end(lines, n - 1)
        fields = [re.match(r"^  - ([A-Za-z ]+):", x) for x in lines[n:j]]
        names = [f.group(1) for f in fields if f]
        if len(plain.split()) <= 14:
            order = ["Need from Anita", "Context", "Goal", "Other"]
            # Goal is optional when the title already says what done is (Anita, 2026-11-18)
            if "Context" not in names:
                problems.append(f"{where}: missing Context field")
            for x in lines[n:j]:
                fm = re.match(r"^  - (Need from Anita|Context|Goal):(.*)$", x)
                if fm and len(fm.group(2).split()) > FIELD_WORDS[fm.group(1)]:
                    problems.append(f"{where}: {fm.group(1)} is {len(fm.group(2).split())} words (at most {FIELD_WORDS[fm.group(1)]})")
            bad = [x for x in names if x not in order]
            if bad:
                problems.append(f"{where}: unknown field {bad[0]}")
            elif names != sorted(names, key=order.index):
                problems.append(f"{where}: fields out of order {names}")
            if "{waits:Anita}" in title and "Need from Anita" not in names:
                problems.append(f"{where}: {{waits:Anita}} without a Need from Anita field")
            if "Need from Anita" in names and "{waits:Anita}" not in title:
                problems.append(f"{where}: Need from Anita field without {{waits:Anita}}")
    ends = ends_of(r, [], heads=seen)
    for n, l in enumerate(lines, 1):
        if hm := HEAD.match(l):
            for why in wait_problems(hm[1], hm[3], ends, ended=True):
                problems.append(f"TASKS.md:{n} {hm[1]}: {why}")
    problems += partial_landings(r, lines, seen)
    atext, _ = read(r.archive)
    for tid in seen:
        if re.search(rf"^- {tid} \[", atext, re.M):
            problems.append(f"{tid}: open in TASKS.md and archived in ARCHIVE.md")
    for name, ag in agents.items():
        if ag.get("task") and not taken.get(name):   # a launched agent may have no task
            problems.append(f"board-live.json: agent '{name}' ({ag.get('task')}) has no task marked taking")
    for name, ag in agents.items():
        quiet = quiet_minutes(r, ag)
        if quiet is not None and quiet > STALE_MIN:
            problems.append(f"board-live.json: agent '{name}' wrote nothing to its run log for {int(quiet)} min; if it has finished, tasks.py release {name}")
    for name, path, cap in (
        ("notes/handoff.md", r.handoff, HANDOFF_LINES),
        ("notes/handoff-world.md", r.handoff_world, HANDOFF_WORLD_LINES),
    ):
        if os.path.exists(path):
            n = len(read(path)[0].split("\n"))
            if n > cap:
                problems.append(f"{name} is {n} lines (keep it to at most {cap})")
    for pattern, cap in RULE_FILE_CHARS:
        n = sum(len(read(p)[0].replace("\r\n", "\n")) for p in glob.glob(os.path.join(r.root, pattern)))
        if n > cap:
            problems.append(f"{pattern}: {n} characters, over its {cap}. Cut before adding: drop a rule a tool enforces or another "
                            "file states, merge two, or move a story, date or quote to notes/rule-history.md")
    legacy = 0
    if os.path.exists(r.decisions):
        for n, l in enumerate(read(r.decisions)[0].split("\n"), 1):
            words = len(l[2:].split())
            if l.startswith("- ") and words > DECISION_WORDS:
                if l[2:12] < DECISIONS_LEGACY_BEFORE and not getattr(a, "all", False):
                    legacy += 1
                else:
                    problems.append(f"DECISIONS.md:{n}: {words} words (an entry is one or two sentences, at most {DECISION_WORDS})")
            dm = DECISION_DATED.match(l)
            if dm and dm.group(1) >= DECISIONS_SOURCE_FROM and not DECISION_SOURCE.search(dm.group(2) or ""):
                problems.append(
                    f'DECISIONS.md:{n}: names no source; put the ask or ack id in the parenthesis after the date, '
                    f'"(T-1, ack a-2026-12-11-3)" (file the ack first: asks.py add --title "ack: ..."), '
                    f'or her words, "(her 12-11: "...")"'
                )
    for p in problems:
        print(p)
    if legacy:
        print(f"{legacy} DECISIONS.md entries dated before {DECISIONS_LEGACY_BEFORE} are over {DECISION_WORDS} words "
              "(not counted; check --all lists them)")
    print(f"{len(problems)} problem(s), {len(seen)} open tasks")
    return 1 if problems else 0


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="another copy of trainworld/ (default: the main tree's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("ids", nargs="+")
    s.add_argument("--agent", required=True)
    s.add_argument("--model")
    s.add_argument("--tree")
    d = sub.add_parser("done")
    d.add_argument("id")
    d.add_argument("--outcome", required=True)
    d.add_argument("--notes")
    d.add_argument("--rest", help="open task ids that hold what is left, comma-separated: passes the not-done guard")
    d.add_argument("--tree", help="a worktree's folder whose trainworld/ notes the guard also reads (finish's check before landing)")
    d.add_argument("--dry-run", action="store_true", help="run the not-done guard and the --rest check only; change nothing")
    d.add_argument("--close-check", help="close_check.py's sentence, ending the archive line (agent-tree.mjs finish)")
    c = sub.add_parser("close")
    c.add_argument("id")
    c.add_argument("--reason", required=True)
    c.add_argument("--notes")
    c.add_argument("--declined", action="store_true",
                   help="closed on Anita's no: dismisses the player-request groups matched to the task")
    u = sub.add_parser("upnext")
    u.add_argument("action", choices=["add", "remove", "list"])
    u.add_argument("ids", nargs="*")
    u.add_argument("--at", type=int, help="1-based place as listed (default: the end); a task more open tasks wait on still goes first")
    u.add_argument("--trivial", help="add: why the task is simple enough to start without a plan")
    h = sub.add_parser("hold")
    h.add_argument("id")
    h.add_argument("reason", help="what it waits for")
    sub.add_parser("unhold").add_argument("id")
    l = sub.add_parser("launch")
    l.add_argument("names", nargs="+")
    l.add_argument("--task", help="task ids to mark for the agent, comma-separated")
    l.add_argument("--tree", help="the agent's worktree folder name under .tw-trees")
    l.add_argument("--model")
    l.add_argument("--no-task", help="why a working launch has no --task (tooling, bookkeeping); stored on the launch row")
    l.add_argument("--trivial", help="why a writing launch's task is simple enough to start without a checked plan; stored on the launch row")
    l.add_argument("--files", help="the files the tree will change, comma-separated (code files as path#fn1#fn2 or path#* for a whole file; no folders), from trainworld/; "
                                   "checked by checks/overlap.mjs and stored on the board row")
    ro = l.add_mutually_exclusive_group()
    ro.add_argument("--bench-only", metavar="WHY", help="run benchmarks without edits or file claims, never counted. Stores the reason on the launch row")
    ro.add_argument("--review", action="store_true", help="a read-only review run: needs no --diagnosis and is never counted")
    ro.add_argument("--design", action="store_true", help="a design round that builds nothing: needs no --diagnosis and is "
                                                          "never counted; its build is a new launch")
    l.add_argument("--diagnosis", help=f"required past {RETRY_RUNS} runs on the task or tree: "
                                       "the premise the failed runs assumed, the observation that tested it, what changed")
    add_her_ok(l)
    l.add_argument("--anita-ok", help=f"Anita's own words approving a launch at {HARD_RETRY_RUNS} runs "
                                      "on the task or tree (the hard ceiling); --diagnosis is still needed too")
    x = sub.add_parser("release")
    x.add_argument("keys", nargs="+", help="agent names or trees")
    t = sub.add_parser("set")
    t.add_argument("--orchestrator", help='"<session id short> (<name>)", shown on the board')
    t.add_argument("--build", help='"8800=<hash>" or "master=<hash>"')
    lf = sub.add_parser("left")
    lf.add_argument("id")
    lf.add_argument("--context", required=True, help="where things stand: what is done, what is left")
    lf.add_argument("--title", help="new title for the part that is left (default: unchanged)")
    lf.add_argument("--goal", help="new Goal (default: unchanged)")
    lf.add_argument("--dry-run", action="store_true", help="check the words and print the result; change nothing")
    ad = sub.add_parser("add")
    ad.add_argument("id", help="next (takes the next free id and prints it), or the id your brief gives you, T-4880")
    ad.add_argument("--line", required=True, help="slug from LINES.md")
    ad.add_argument("--serves", help="goal ids from GOALS.md, e.g. T5,L2")
    ad.add_argument("--title", required=True)
    ad.add_argument("--context", required=True)
    ad.add_argument("--priority", default="P3", choices=["P1", "P2", "P3", "P4"], help="default P3; Anita sets it on the board")
    ad.add_argument("--goal")
    ad.add_argument("--need", help="what Anita must answer (adds {waits:Anita})")
    ad.add_argument("--after", help=f"wait for {WAIT_FORMS}, joining multiple items with 'and'")
    ad.add_argument("--other", help="notes link last")
    ad.add_argument("--section", help="heading in TASKS.md; default: beside the line's other open tasks")
    ad.add_argument("--dry-run", action="store_true", help="check and print; change nothing")
    sub.add_parser("check").add_argument("--all", action="store_true",
                                         help=f"also list DECISIONS.md entries dated before {DECISIONS_LEGACY_BEFORE} over {DECISION_WORDS} words")
    a = ap.parse_args()
    r = Root(a.root or str(twpaths.main()))
    cmds = {"start": lambda: cmd_start(r, a), "done": lambda: finish(r, a, "done"),
            "close": lambda: finish(r, a, "close"), "check": lambda: cmd_check(r, a), "upnext": lambda: cmd_upnext(r, a),
            "set": lambda: cmd_set(r, a), "launch": lambda: cmd_launch(r, a),
            "release": lambda: cmd_release(r, a), "left": lambda: cmd_left(r, a), "add": lambda: cmd_add(r, a),
            "hold": lambda: cmd_hold(r, a), "unhold": lambda: cmd_hold(r, a)}
    writes = a.cmd in ("start", "close", "set", "launch", "release", "hold", "unhold") or (a.cmd in ("done", "left", "add") and not a.dry_run) or (a.cmd == "upnext" and a.action != "list")
    if writes:
        with r.locked():
            code = cmds[a.cmd]()
        if code == 0:
            refresh_board(r.root)
    else:
        code = cmds[a.cmd]()
    sys.exit(code)


if __name__ == "__main__":
    main()
