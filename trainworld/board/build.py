"""Writes trainworld/board/data.json for the board page (twboard on 8800).

Reads TASKS.md, LINES.md, notes/board-live.json, tools/feedback-inbox/builds.json, the core ledger, the rebuild queue (tools/rebuildq.py) and git HEAD. The format and the
status rules are in notes/T-3389.md "Format (decided)"; notes/T-3391.md says what is where.

    venv\\Scripts\\python.exe trainworld/board/build.py [--tasks F] [--lines F] [--live F] [--out F]

The flags exist for testing against fixtures; serve.py runs it with none, cwd = the maps root.
"""
import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TW = HERE.parent
sys.path.insert(0, str(TW / "tools"))
sys.path.insert(0, str(TW / "tools" / "release"))
sys.path.insert(0, str(TW / "pipeline"))

import builds as builds_table  # noqa: E402
import handoff  # noqa: E402
import helpers as board_helpers  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import shared_lock  # noqa: E402
import startlist  # noqa: E402
import tasks as task_tool  # noqa: E402
import twpaths  # noqa: E402

AREAS = [
    ("track", "Track and stations"),
    ("schedule", "Scheduling and fares"),
    ("demand", "Demand and world data"),
    ("schematic", "Schematic"),
    ("community", "Community and accounts"),
    ("interface", "Interface"),
    ("performance", "Performance"),
    ("ops", "Ops and code health"),
]
# Board order of columns; a line takes the first of these that any of its open tasks has, except
# that "done" is only for lines with no open tasks.
COLUMNS = [
    ("progress", "In progress"),   # tasks with something running, as cards like Up next
    ("waiting", "Waiting to land"),   # taken tasks with nothing running, plus built unlanded tasks
    ("upnext", "Up next"),         # the queue in board-live.json; no line takes it as its column
    ("you", "Waiting on you"),
    ("ready", "Ready"),            # one pool; lines sort inside a cell by their best task's priority (board.js)
    ("after", "Waiting on another task"),
    ("done", "Done this week"),
]
LINE_ORDER = ["you", "ready", "after"]   # the other columns list tasks, not lines
UPDATES = {"track-stations": "Track and stations update", "scheduling-fares": "Scheduling and fares update"}
UNSORTED = "not-sorted"
DONE_DAYS = 7
TRACK_LINES = ("track-rework", "track-simplify")   # the track rework view (T-5782)
TRACK_SINCE = "2026-12-07"   # the split plan; closed track tasks from then on show as done
TRACK_COLS = 7               # 200 px cards: fits a 1600 px window
CLOSED_RE = re.compile(r"^(.*?)\s*\((\d{4}-\d\d-\d\d)\):\s*(.*)$")   # an ARCHIVE.md entry: title (day): outcome

TASK_RE = re.compile(r"^- (T-\d+)\b\s*(.*)$")
PRI_RE = re.compile(r"^\[(P\d)\]\s*")
TAG_RE = task_tool.TAG_RE
HEAD_RE = re.compile(r"^(#{2,6})\s+(.*?)\s*$")
AREA_HEAD_RE = re.compile(r"\{area:([a-z-]+)\}")
FIELD_RE = re.compile(r"^\s+- (Need from Anita|Context|Goal|Other):\s*(.*?)\s*$")
FIELD_KEYS = {"Need from Anita": "need", "Context": "context", "Goal": "goal", "Other": "other"}
TAKING_RE = re.compile(r"\s*\(taking, ([^,)]*), agent ([^)]+)\)")   # tasks.py start adds it to the head line; the board shows it apart from the title


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def parse_tasks(text, ends=None):
    """Every task line: id, priority, tags, the text without tags, its section, Someday or not."""
    tasks, heads = [], {}
    for raw in text.splitlines():
        f = FIELD_RE.match(raw)
        if f and tasks:                       # an indented field line belongs to the task above it
            tasks[-1].setdefault("fields", {})[FIELD_KEYS[f.group(1)]] = f.group(2)
            continue
        h = HEAD_RE.match(raw)
        if h:
            level = len(h.group(1))
            heads = {k: v for k, v in heads.items() if k < level}
            heads[level] = h.group(2)
            continue
        m = TASK_RE.match(raw)
        if not m:
            continue
        tid, rest = m.groups()
        pri = None
        p = PRI_RE.match(rest)
        if p:
            pri, rest = p.group(1), rest[p.end():]
        lines, waits, after = [], [], []
        # tags sit at the front, but take them from anywhere so a misplaced one still counts
        for kind, val in TAG_RE.findall(rest):
            val = val.strip()
            if kind == "L":
                lines.append(val)
            elif kind == "waits":
                waits.append(val)
            elif kind == "after":
                after.append(val)
        body = TAG_RE.sub("", rest).strip()
        mark = TAKING_RE.search(body)
        body = TAKING_RE.sub("", body).strip()
        if pri is None:                      # a priority written after the tags
            p = PRI_RE.match(body)
            if p:
                pri, body = p.group(1), body[p.end():]
        section = " / ".join(heads[k] for k in sorted(heads))
        tasks.append({
            "id": tid, "pri": pri, "text": body, "section": section,
            "someday": heads.get(2, "").strip().lower() == "someday",
            "lines": lines, "waits": waits, "after": after,
            "taking": bool(mark), "taken": mark.group(1).strip() if mark else None,
            "taker": mark.group(2).strip() if mark else None,
        })
        if ends is not None:
            tasks[-1]["wait_items"] = task_tool.wait_items(tid, rest, ends)
    return tasks


def parse_lines(text):
    """LINES.md: one entry per line, under the heading of its area."""
    out, area, warnings = [], None, []
    for raw in (text or "").splitlines():
        h = HEAD_RE.match(raw)
        if h:
            a = AREA_HEAD_RE.search(h.group(2))
            area = a.group(1) if a else None
            continue
        if not raw.startswith("- ") or "|" not in raw:
            continue
        parts = [p.strip() for p in raw[2:].split("|")]
        if len(parts) < 3:
            warnings.append(f"LINES.md: too few fields: {raw[:60]}")
            continue
        entry = {"slug": parts[0], "name": parts[1], "about": parts[2], "area": area,
                 "update": None, "done": None}
        for extra in parts[3:]:
            k, _, v = extra.partition(":")
            k, v = k.strip(), v.strip()
            if k == "update":
                entry["update"] = v
            elif k == "done":
                entry["done"] = v
            elif extra:
                warnings.append(f"LINES.md {parts[0]}: unknown field {extra}")
        if area not in dict(AREAS):
            warnings.append(f"LINES.md {parts[0]}: not under a known area heading")
            entry["area"] = "ops"
        out.append(entry)
    return out, warnings


def read_asks(path, warnings):
    """notes/asks.json: [{id, title, text, since, by}], the orchestrator's asks that are not tasks; oldest first.
    title is the card's few words (like a task name); text is the whole question, shown in the panel."""
    text = read(path)
    if not text:
        return []
    try:
        raw = json.loads(text)
        if not isinstance(raw, list):
            raise ValueError("not a list")
    except ValueError:
        warnings.append("asks.json does not parse")
        return []
    out, seen = [], set()
    for a in raw:
        if not isinstance(a, dict) or not a.get("id") or not a.get("text") or a["id"] in seen:
            warnings.append(f"asks.json: skipped an entry with no id or text, or a repeated id: {str(a)[:60]}")
            continue
        seen.add(a["id"])
        out.append({"id": str(a["id"]), "title": str(a.get("title") or ""), "text": str(a["text"]),
                    "since": str(a.get("since") or ""), "by": str(a.get("by") or "")})
    return sorted(out, key=lambda a: a["since"] or "9")


def wait_status(t, ends):
    if any(map(task_tool.her_wait, t["waits"])):
        return "you"
    if t["waits"]:
        return "after"
    if ends is None:
        return "after" if t["after"] else "ready"
    items = t.get("wait_items")
    if items is None:
        rest = " ".join(f"{{after:{body}}}" for body in t["after"])
        items = task_tool.wait_items(t["id"], rest, ends)
    pending = {w["kind"] for w in items if w["pending"]}
    if "ask" in pending:
        return "you"
    return "after" if pending else "ready"


def _hold_reason(t, ends):
    """Why a built/taken task is held (non-Anita {waits:}, open {after:}, or unfinished rebuild job), or None."""
    if any(map(task_tool.her_wait, t["waits"])):
        return None
    if t["waits"]:
        return t["waits"][0]
    if ends is not None:
        rest = " ".join(f"{{after:{body}}}" for body in t["after"])
        return task_tool.blocker(t["id"], rest, ends)
    return f"after {', '.join(t['after'])}" if t["after"] else None


def task_status(t, busy, ends=None, built=()):
    """busy: the ids something is running on; built: open ids that can land now."""
    if t["id"] in busy:
        return "progress"
    status = wait_status(t, ends)
    return "waiting" if (t["taking"] or t["id"] in built) and status == "ready" else status


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def cores():
    """The ledger as `cores.py list` prints it: claims, claimed, cap, machine."""
    try:
        maps = twpaths.maps()
        out = subprocess.run([sys.executable, str(maps / "cores.py"), "list"], cwd=maps,
                             capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    res = {"claims": [], "claimed": None, "cap": None, "machine": None}
    for ln in out.splitlines():
        s = re.match(r"claimed (\d+) of cap (\d+) \(machine (\d+)\)", ln)
        if s:
            res["claimed"], res["cap"], res["machine"] = map(int, s.groups())
            continue
        c = re.match(r"(\S+)\s+(\d+) cores?\s+(?:pid (\d+)|no pid)\s+(\S+)\s*(.*)$", ln)
        if c:
            res["claims"].append({"name": c.group(1), "cores": int(c.group(2)),
                                  "pid": int(c.group(3)) if c.group(3) else None,
                                  "age": c.group(4), "note": c.group(5).strip()})
    return res


def rebuild_queue():
    """The rebuild queue as `rebuildq.py status --json` gives it (running, queued, waits, last), or None."""
    try:
        out = subprocess.run([sys.executable, str(TW / "tools" / "rebuildq.py"), "status", "--json"], cwd=twpaths.maps(),
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                             creationflags=_NO_WINDOW).stdout
        return json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def git_head():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "master"], cwd=twpaths.maps(),
                             capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def filter_live_agents(agents, root=TW, alive_fn=None, runs=None):
    """Drop board agents whose run is not running: a runner by its state.json and PID, a builder by its open session."""
    if not agents:
        return []
    if runs is None:
        runs = run_history.runner_runs(str(root), run_history.ALL_RUN_DIRS)
    stale = run_history.stale_runner_agents(str(root), agents, alive_fn=alive_fn, runs=runs)
    return [a for a in agents if a.get("name") not in stale]


# The running stages (notes/T-6008.md), ordered from highest to lowest precedence.
STAGES = (
    ("landing", "Landing"),
    ("measuring", "Measuring"),
    ("review", "Under review"),
    ("building", "Building"),
    ("diagnosis", "Diagnosis or design"),
    ("planning", "Planning"),
    ("helper", "Helper"),
)
STAGE_LABEL = dict(STAGES)
STAGE_RANK = {k: i for i, (k, _) in enumerate(STAGES)}
TASK_TOKEN_RE = re.compile(r"\bT-\d+\b")


def process_lines():
    """Lower-cased '<pid> <command line>' lines, delegating to handoff.process_lines()."""
    return handoff.process_lines()


def _local_to_iso(s):
    ts = run_history.local_epoch(s)
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts else ""


def _names_by_task(rows):
    """{task id: the name of the first row on it}."""
    out = {}
    for row in rows:
        for tid in TASK_TOKEN_RE.findall(str(row.get("task") or "")):
            out.setdefault(tid, row.get("name"))
    return out


def _task_for_tree(tree, raw_agents, tasks_by_id, launch_trees=None):
    tl = (tree or "").lower()
    if not tl:
        return ""
    for a in raw_agents or []:
        if (a.get("tree") or a.get("name") or "").lower() == tl and a.get("task"):
            return str(a["task"])
    if launch_trees and (tid := launch_trees.get(tl)):
        return tid
    m = re.match(r"^t(\d+)\b", tl)
    if m and f"T-{m.group(1)}" in tasks_by_id:
        return f"T-{m.group(1)}"
    return ""


LANDING_CMD_RE = re.compile(
    r'^(?:"(?:[^"]*/)?node(?:\.exe)?"|(?:\S*/)?node(?:\.exe)?)\s+'
    r'(?:"(?:[^"]*/)?agent-tree\.mjs"|(?:\S*/)?agent-tree\.mjs)\s+(finish|land)\s+'
)


def _landing_trees(cmd):
    """Trees named by a node agent-tree.mjs finish/land command line (every --and <tree> outside quotes); empty on --dry-run."""
    m = LANDING_CMD_RE.search(cmd)
    if not m:
        return []
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|\S+', cmd[m.end():])
    if "--dry-run" in tokens:
        return []
    trees, want = [], True
    for tok in tokens:
        if tok.startswith('"'):
            want = False
            continue
        if m.group(1) == "finish" and tok == "--and":
            want = True
            continue
        if want and not tok.startswith("-"):
            trees.append(tok)
        want = False
    return trees


def _landing_items(root, procs, raw_agents, tasks_by_id, launch_trees=None):
    lock_path = Path(root) / "data" / "work" / "landing.lock"
    lock, lock_pid, lock_since = None, "", ""
    try:
        cand = json.loads(lock_path.read_text(encoding="utf-8"))
        if isinstance(cand, dict) and not cand.get("until") and run_history.lock_owner_alive(lock_path, cand.get("pid")):
            lock = cand
            lock_pid = str(cand.get("pid") or "")
            lock_since = str(cand.get("since") or "")
    except (OSError, ValueError):
        pass
    by_tree = {}

    def add(tree, started=""):
        tl = tree.lower()
        if tl in by_tree:
            if started and not by_tree[tl]["started"]:
                by_tree[tl]["started"] = started
            return
        task = _task_for_tree(tree, raw_agents, tasks_by_id, launch_trees)
        by_tree[tl] = {
            "name": f"landing-{tree}",
            "task": task,
            "tree": tree,
            "stage": "landing",
            "stage_label": STAGE_LABEL["landing"],
            "doing": _agent_doing({"task": task}, tasks_by_id) or "landing",
            "started": started,
        }

    if lock and (lt := str(lock.get("tree") or "").strip()):
        add(lt, lock_since)
    for line in procs or []:
        pid, _, cmd = line.partition(" ")
        started = lock_since if lock and pid == lock_pid else ""
        for tree in _landing_trees(cmd):
            add(tree, started)
    return list(by_tree.values())


def _review_items(procs, raw_agents, tasks_by_id):
    """Stage 3 (Under review): read live close_check.py and handoff.AUDITS from the process list."""
    if not procs:
        return []
    out = []
    for script, label in (("close_check.py", "close check"), *handoff.AUDITS):
        groups = {}
        for p in procs:
            pid, _, cmd = p.partition(" ")
            if script in cmd and pid.isdigit() and "handoff.py" not in cmd:
                groups.setdefault(cmd[cmd.index(script):], []).append(pid)
        for cmd, pids in groups.items():
            m_tree = run_history.COMMAND_TREE.search(cmd)
            tree = m_tree.group(1) if m_tree else ""
            m_tid = re.search(r"\bt-(\d+)\b", cmd)
            task = f"T-{m_tid.group(1)}" if m_tid else _task_for_tree(tree, raw_agents, tasks_by_id)
            out.append({
                "name": f"{script[:-3]}-{pids[0]}",
                "task": task,
                "tree": tree,
                "stage": "review",
                "stage_label": STAGE_LABEL["review"],
                "doing": "code review" if script == "close_check.py" and "--review" in cmd.split() else label,
                "started": "",
            })
    return out


def _measuring_items(cores_data, procs, open_trees, raw_agents, tasks_by_id):
    out = []
    for c in (cores_data or {}).get("claims") or []:
        cname = str(c.get("name") or "")
        note = str(c.get("note") or "")
        nl, cl = note.lower(), cname.lower()
        is_measure = (
            nl.startswith("bench hold:") or cl == "benchhold"
            or nl.startswith("edit_bench") or cl.startswith("editbench")
            or nl.startswith("perf_bench") or cl.startswith("perfbench")
        )
        if not is_measure:
            continue
        tree = ""
        hay = f"{cname} {note}"
        for pat in (r"--label\s+([\w.-]+)", r"--build\s+([\w.-]+)", r"\.tw-trees[/\\]([\w.-]+)"):
            m = re.search(pat, hay)
            if m:
                tree = m.group(1)
                break
        if not tree:
            for tl, tn in open_trees.items():
                if re.search(rf"(?<![\w-]){re.escape(tl)}(?![\w-])", hay.lower()):
                    tree = tn
                    break
        if not tree:
            m = re.search(r"\b(t\d{3,})\b", hay.lower())
            if m:
                tree = m.group(1)
        m_tid = TASK_TOKEN_RE.search(hay)
        task = m_tid.group(0) if m_tid else _task_for_tree(tree, raw_agents, tasks_by_id)
        out.append({
            "name": cname or "measure",
            "task": task,
            "tree": tree,
            "stage": "measuring",
            "stage_label": STAGE_LABEL["measuring"],
            "doing": note or cname,
            "age": str(c.get("age") or ""),
        })
        # bench_hold.ps1 notes the whole command; the row names the test, the hover keeps the command
        if m := re.match(r"bench hold: .*?([\w-]+)\.(?:mjs|js|py|ps1)\b\"?( [a-z][a-z-]*(?!\S))?", note):
            out[-1].update(doing=f"speed test: {m.group(1)}{m.group(2) or ''}", full=note)
    # Figure diffs run via agent_cargo.py figures (no edit to agent_cargo.py needed)
    if procs:
        seen_cmds = set()
        for p in procs:
            pid, _, cmd = p.partition(" ")
            if not pid.isdigit() or "agent_cargo.py" not in cmd or not re.search(r"\bfigures\b", cmd):
                continue
            tail = cmd[cmd.index("agent_cargo.py"):]
            if tail in seen_cmds:
                continue
            seen_cmds.add(tail)
            m_tree = run_history.COMMAND_TREE.search(cmd)
            tree = m_tree.group(1) if m_tree else ""
            m_tid = re.search(r"\bt-(\d+)\b", cmd)
            task = f"T-{m_tid.group(1)}" if m_tid else _task_for_tree(tree, raw_agents, tasks_by_id)
            out.append({
                "name": f"figures-{tree or pid}",
                "task": task,
                "tree": tree,
                "stage": "measuring",
                "stage_label": STAGE_LABEL["measuring"],
                "doing": "figure diff",
                "started": "",
            })
    return out


def _helper_items(root, tasks_by_id):
    out = []
    for h in board_helpers.load(root):
        stage = h["stage"]
        task = str(h.get("task") or "")
        topic = str(h.get("topic") or "")
        doing = str(h.get("doing") or "")
        tids = TASK_TOKEN_RE.findall(task)
        closed = bool(tids) and not any(tid in tasks_by_id for tid in tids)
        if stage == "helper":
            # a general helper outlives the task it names; one on an open task counts as running it
            task = "" if closed or not tids else task
            topic = topic or doing or h["name"]
            if task:
                doing = doing or topic
        elif closed:
            continue
        out.append({
            "name": h["name"],
            "task": task,
            "topic": topic,
            "tree": str(h.get("tree") or ""),
            "stage": stage,
            "stage_label": STAGE_LABEL[stage],
            "doing": doing,
            "started": str(h.get("started") or ""),
        })
    return out


def _agent_doing(a, tasks_by_id):
    """Board row text for a board-live agent: the task's own title from TASKS.md, or --no-task for untasked launches."""
    tids = TASK_TOKEN_RE.findall(str(a.get("task") or ""))
    if tids:
        return "; ".join(tasks_by_id[tid]["text"] for tid in tids if tid in tasks_by_id and tasks_by_id[tid].get("text"))
    return str(a.get("no_task") or "")


ROW_CHARS = 60


def short(text):
    """A Running now row's text on one line: paths as their file names, no coded arguments, cut at a word."""
    words = []
    for w in str(text or "").split():
        if "\\" in w or w.count("/") > 1 or re.search(r"/.*\.[A-Za-z]\w{0,4}\W*$", w):
            w = re.split(r"[\\/]", w.rstrip("\\/"))[-1]
        if len(w) <= 32:
            words.append(w)
    s = " ".join(words)
    if len(s) <= ROW_CHARS:
        return s
    return s[:ROW_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:.(") + "…"


def _resumed_builder_items(root, live_agents, raw_agents, tasks_by_id, runs, launch_trees):
    fresh, bnames = startlist.fresh_builders(str(root))
    if not fresh:
        return []
    if runs is None:
        runs = run_history.runner_runs(str(root), run_history.ALL_RUN_DIRS, names=bnames)
    out = []
    for run in startlist.resumed_builder_runs(runs, live_agents, fresh):
        tree = str(run.get("tree") or run.get("name") or "")
        task = str(run.get("task") or _task_for_tree(tree, raw_agents, tasks_by_id, launch_trees))
        out.append({
            "name": str(run.get("name") or tree),
            "task": task,
            "tree": tree,
            "stage": "building",
            "stage_label": STAGE_LABEL["building"],
            "doing": _agent_doing({"task": task}, tasks_by_id),
            "started": _local_to_iso(run.get("started")),
        })
    return out


def _built_unlanded(root, tasks_by_id, open_trees, launches, ends=None, runs=None, busy_trees=None):
    """{tid: (item, info)} from startlist.built_unlanded — the single can-land rule."""
    if not open_trees or not launches:
        return {}
    r = task_tool.Root(str(root))
    if ends is None:
        ends = task_tool.ends_of(r, [])
    found = startlist.built_unlanded(r, ends, open_trees=open_trees, launches=launches, runs=runs, busy=busy_trees)
    return {
        tid: ({
            "name": str(info["report"].get("name") or info["launch"].get("name") or ""),
            "task": tid,
            "tree": info["tree"],
            "stage": "waiting",
            "stage_label": "Written",
            "doing": _agent_doing({"task": tid}, tasks_by_id),
            "started": str(info["launch"].get("t") or ""),
            "reported": str(info["report"].get("at") or ""),
        }, info)
        for tid, info in found.items()
        if tid in tasks_by_id
    }


def _waiting_items(root, live_names, raw_agents, tasks_by_id, busy, runs, ends, built_waiting=None):
    """Waiting to land shows only what can land (info['can_land']); held/unreviewed/unfinished items go under Held."""
    stopped = [a for a in (raw_agents or []) if a.get("name") not in live_names]
    built_waiting = built_waiting or {}
    out, seen_tids = [], set()
    if stopped:
        if runs is None:
            runs = run_history.runner_runs(str(root), run_history.ALL_RUN_DIRS)
        reports_by_name = reports.Box(str(root)).latest_by_name(stopped)
        for a in stopped:
            tids = TASK_TOKEN_RE.findall(str(a.get("task") or ""))
            if not tids:
                continue
            latest = run_history._latest_runner(a, runs)
            report = reports_by_name.get(a.get("name")) or {}
            reported = report.get("at") or _local_to_iso((latest or {}).get("ended"))
            awaiting_review = bool(report) and task_tool.is_code_written(report)
            fate = task_tool.fate_of(str(report.get("text") or "")) if report else None
            for tid in tids:
                if tid not in tasks_by_id or tid in busy or tid in seen_tids:
                    continue
                t = tasks_by_id[tid]
                if wait_status(t, ends) == "you":
                    continue
                if tid in built_waiting:
                    item, info = built_waiting[tid]
                    if info["busy"]:
                        continue
                    seen_tids.add(tid)
                    if info["can_land"]:
                        out.append(item)
                    else:
                        out.append({**item, "stage": "held", "stage_label": "Held",
                                    "reason": info["hold"] or _hold_reason(t, ends) or "not finished"})
                    continue
                if not t["taking"]:
                    continue
                seen_tids.add(tid)
                why = (_hold_reason(t, ends)
                       or ("awaiting review" if awaiting_review else None)
                       or ("work left" if fate and fate[1][5:].strip() != "done" else "stopped"))
                out.append({
                    "name": str(a.get("name") or ""),
                    "task": tid,
                    "tree": str(a.get("tree") or ""),
                    "stage": "held",
                    "stage_label": "Held",
                    "reason": why,
                    "doing": _agent_doing({**a, "task": tid}, tasks_by_id),
                    "started": str(a.get("started") or ""),
                    "reported": reported,
                })
    for tid, (item, info) in built_waiting.items():
        if tid in seen_tids or tid in busy or info["busy"]:
            continue
        t = tasks_by_id[tid]
        if wait_status(t, ends) == "you":
            continue
        if info["can_land"]:
            out.append(item)
        else:
            out.append({**item, "stage": "held", "stage_label": "Held",
                        "reason": info["hold"] or _hold_reason(t, ends) or "held"})
    return sorted(out, key=lambda it: (it["started"] or it["reported"], it["name"]))


def build_running(live_agents, raw_agents, tasks_by_id, worktrees_list, cores_data, root=TW, procs=None,
                  runs=None, ends=None):
    """Display-only rows: everything running (T-6008), then, with stage "waiting", stopped holds and built unlanded tasks."""
    if procs is None:
        procs = process_lines() or []
    open_trees = {
        w["name"].lower(): w["name"]
        for w in (worktrees_list or [])
        if w.get("name") and not w.get("main")
    }
    launches = run_history.jsonl(Path(root) / run_history.LAUNCHES)
    launch_trees = {}
    for row in launches:
        if task_tool.builder_launch(row) and (tk := str(row.get("tree") or "").strip().lower()):
            tids = [tid for tid in row.get("tasks") or [] if tid in tasks_by_id]
            if tids:
                launch_trees[tk] = ", ".join(tids)

    items = []
    items.extend(_landing_items(root, procs, raw_agents, tasks_by_id, launch_trees))
    items.extend(_measuring_items(cores_data, procs, open_trees, raw_agents, tasks_by_id))
    items.extend(_review_items(procs, raw_agents, tasks_by_id))
    items.extend(_helper_items(root, tasks_by_id))
    items.extend(_resumed_builder_items(root, live_agents, raw_agents, tasks_by_id, runs, launch_trees))

    # Stage 1 (Building) from live board agents
    live_names = set()
    for a in live_agents or []:
        live_names.add(a.get("name"))
        ro = a.get("readonly")
        stage = "review" if ro == "review" else ("diagnosis" if ro == "design" else "building")
        item = {
            "name": str(a.get("name") or ""),
            "task": str(a.get("task") or ""),
            "tree": str(a.get("tree") or ""),
            "stage": stage,
            "stage_label": STAGE_LABEL[stage],
            "doing": _agent_doing(a, tasks_by_id),
            "started": str(a.get("started") or ""),
        }
        if ro:
            item["readonly"] = ro
        items.append(item)

    # Deduplicate by task/tree, keeping the highest-precedence stage per work unit
    by_key = {}
    for it in items:
        tids = TASK_TOKEN_RE.findall(it.get("task") or "")
        if it["stage"] == "helper" and not tids:
            key = ("helper", it["name"])
        elif tids:
            key = ("task", tids[0])
        elif it.get("tree"):
            key = ("tree", it["tree"].lower())
        else:
            key = ("name", it["name"])
        by_key.setdefault(key, []).append(it)

    out = []
    for group in by_key.values():
        best_rank = min(STAGE_RANK[it["stage"]] for it in group)
        fallback_tree = next((it.get("tree") for it in group if it.get("tree")), "")
        best_items = [it for it in group if STAGE_RANK[it["stage"]] == best_rank]
        if best_items[0]["stage"] != "building":
            best_items = [best_items[0]]
        seen_names = set()
        for it in best_items:
            sig = (it["stage"], it["name"])
            if sig in seen_names:
                continue
            seen_names.add(sig)
            if not it.get("tree") and fallback_tree:
                it = {**it, "tree": fallback_tree}
            out.append(it)

    out.sort(key=lambda it: (STAGE_RANK[it["stage"]], it.get("started") or "", it["name"]))
    busy_trees = {k for it in (*(live_agents or []), *out) if (k := run_history._tree_key(it))}
    out.extend(_waiting_items(root, live_names, raw_agents, tasks_by_id, _names_by_task([*(live_agents or []), *out]),
                              runs, ends, _built_unlanded(root, tasks_by_id, open_trees, launches, ends=ends,
                                                          runs=runs, busy_trees=busy_trees)))
    for it in out:
        for key in ("doing", "topic"):
            if (whole := it.get(key)) and (cut := short(whole)) != whole:
                it[key], it["full"] = cut, whole
    return out


def worktrees():
    """git worktrees: [{name (folder), branch, date (last commit, ISO), main}]; [] if git fails."""
    maps = twpaths.maps()
    entries = handoff._worktrees_mod().list_worktrees(maps)
    heads = {e["HEAD"] for e in entries if e.get("HEAD") and e["HEAD"].strip("0")}
    log = handoff.git(maps, "log", "--no-walk", "--format=%H %cI", *heads) if heads else ""
    dates = dict(line.split() for line in (log or "").splitlines())
    res = []
    for entry in entries:
        path = Path(entry["worktree"])
        branch = "detached" if "detached" in entry else entry.get("branch", "").removeprefix("refs/heads/")
        date = dates.get(entry.get("HEAD"), "") if path.is_dir() else ""
        res.append({"name": path.name, "branch": branch, "date": date, "main": not res})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(TW / "TASKS.md"))
    ap.add_argument("--lines", default=str(TW / "LINES.md"))
    ap.add_argument("--live", default=str(TW / "notes" / "board-live.json"))
    ap.add_argument("--asks", default=str(TW / "notes" / "asks.json"))
    ap.add_argument("--out", default=str(HERE / "data.json"))
    args = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)

    tasks_text = read(args.tasks)
    if tasks_text is None:
        sys.exit(f"no {args.tasks}")
    lines_text = read(args.lines)
    lines, warnings = parse_lines(lines_text)
    if lines_text is None:
        warnings.append("LINES.md is missing: every task is in Not sorted yet")

    try:
        live = json.loads(read(args.live) or "{}")
    except ValueError:
        live = {}
        warnings.append("board-live.json does not parse")
    live_path = Path(args.live).resolve()
    live_root = live_path.parents[1] if live_path.parent.name == "notes" else live_path.parent
    raw_agents = live.get("agents") or []
    run_sources = run_history.sources(str(live_root))
    runs = run_history.runner_runs(str(live_root), run_history.ALL_RUN_DIRS)
    agents = filter_live_agents(raw_agents, root=live_root, runs=runs)
    wt = worktrees()
    co = cores()
    queue = rebuild_queue()
    asks = read_asks(args.asks, warnings)
    heads = task_tool.heads_of(tasks_text)
    ends = task_tool.ends_of(task_tool.Root(Path(args.tasks).resolve().parent), queue["jobs"] if queue else None,
                             heads=heads, ask_rows=asks)
    tasks = parse_tasks(tasks_text, ends)
    tasks_by_id = {t["id"]: t for t in tasks}
    rows = build_running(agents, raw_agents, tasks_by_id, wt, co, root=live_root, runs=runs, ends=ends)
    running = [r for r in rows if r["stage"] not in ("waiting", "held")]
    waiting = [r for r in rows if r["stage"] == "waiting"]
    held = [r for r in rows if r["stage"] == "held"]
    busy = _names_by_task([*agents, *running])
    built_ids = {tid for it in waiting for tid in TASK_TOKEN_RE.findall(it["task"])}
    task_stage = {}
    for it in rows:
        for tid in TASK_TOKEN_RE.findall(it["task"]):
            task_stage.setdefault(tid, (it["stage"], it["stage_label"]))

    by_slug = {}
    for ln in lines:
        if ln["slug"] in by_slug:
            warnings.append(f"LINES.md: {ln['slug']} twice")
            continue
        ln["tasks"] = []
        by_slug[ln["slug"]] = ln
    unsorted = {"slug": UNSORTED, "name": "Not sorted yet", "about": "Tasks with no line yet.",
                "area": "ops", "update": None, "done": None, "tasks": []}

    notes_index = index_notes()
    seen, task_out = set(), {}
    for t in tasks:
        if t["id"] in seen:
            warnings.append(f"{t['id']} is in TASKS.md twice")
            continue
        seen.add(t["id"])
        t["status"] = task_status(t, busy, ends, built_ids)
        # a P4 task nobody is on and nobody waits on is parked: it is left out of the open counts
        t["p4"] = t["pri"] == "P4" and t["status"] in ("ready", "after")
        t["agent"] = busy.get(t["id"]) or t["taker"]
        if t["status"] == "waiting":
            t["stage"], t["stage_label"] = task_stage.get(t["id"], ("waiting", "Waiting"))
        elif t["status"] == "progress" and t["id"] in task_stage:
            t["stage"], t["stage_label"] = task_stage[t["id"]]
        h = run_history.history(str(live_root), [t["id"]], src=run_sources)
        if h["runs"]:
            t["runs"], t["hours"] = h["runs"], h["hours"]
        if h["all_launches"]:
            t["launches"] = h["all_launches"]
        if h["first_launch"]:
            t["first_launch"] = h["first_launch"]
        if h["readonly"]:
            t["readonly"] = h["readonly"]
        slug = t["lines"][0] if t["lines"] else None
        if len(t["lines"]) > 1:
            warnings.append(f"{t['id']} has {len(t['lines'])} line tags")
        if slug and slug not in by_slug:
            warnings.append(f"{t['id']} names a line that LINES.md does not have: {slug}")
            slug = None
        (by_slug[slug] if slug else unsorted)["tasks"].append(t["id"])
        t["line"] = slug or UNSORTED
        del t["lines"], t["taking"], t["taker"]
        t["notes"] = task_notes(t["id"], t["text"] + " " + (t.get("fields") or {}).get("other", ""), notes_index)
        task_out[t["id"]] = t

    out_lines = []
    for ln in list(by_slug.values()) + ([unsorted] if unsorted["tasks"] else []):
        counts = {k: 0 for k, _ in COLUMNS}
        for tid in ln["tasks"]:
            if not task_out[tid]["p4"]:       # P4 (Someday) is not open; the page counts it back in on request
                counts[task_out[tid]["status"]] += 1
        ln["counts"] = counts
        ln["open"] = sum(counts.values())
        ln["done_recent"] = recent(ln["done"], now)
        status = next((k for k in LINE_ORDER if counts[k]), None)
        if status is None:
            status = "done" if ln["done_recent"] else None
        ln["status"] = status          # None: an old done line, or one with no tasks; not shown
        out_lines.append(ln)

    r = task_tool.Root(Path(args.tasks).resolve().parent)
    target, _ = startlist.agent_target(task_tool.Root(str(live_root)), ends, ready=sorted(built_ids))
    for tid, why in task_tool.startable_upnext(r, task_tool.start_candidates(r, ends)[1])[1].items():
        if tid in task_out:
            task_out[tid]["blocked_by"] = why

    head = git_head()
    builds = dict(live.get("builds") or {})
    builds.pop("live", None)
    live_ver = builds_table.live(live_root / "tools" / "feedback-inbox" / "builds.json")
    if live_ver:
        builds["live"] = live_ver
    if head:
        builds["master"] = head
    data = {
        "built": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "head": head,
        "areas": [{"slug": s, "name": n} for s, n in AREAS],
        "columns": [{"key": k, "name": n} for k, n in COLUMNS],
        "updates": [{"key": k, "name": n} for k, n in UPDATES.items()],
        "lines": out_lines,
        "tasks": task_out,
        "upnext": [i for i in task_tool.chain_first(live.get("upnext") or [], heads) if i in task_out],
        "live": {"updated": live.get("updated"), "orchestrator": live.get("orchestrator"),
                 "builds": builds, "agents": agents, "running": running, "waiting": waiting, "held": held,
                 "target": target, "target_base": task_tool.TARGET_AGENTS,
                 "runs": live.get("runs") or []},
        "cores": co,
        "rebuildq": queue,
        "worktrees": wt,
        "asks": asks,
        "track": track_view(task_out, Path(args.tasks).resolve().parent),
        "warnings": warnings,
    }
    archive = archive_entries(notes_index)
    data["archived"] = sorted(int(k[2:]) for k in archive if k not in task_out)
    data["notes_index"] = notes_index
    req = requests_data(now, warnings)
    write_json(args.out, data)
    write_json(str(Path(args.out).with_name("requests.json")), req)
    write_json(str(Path(args.out).with_name("archive.json")), archive)
    shown = sum(1 for ln in out_lines if ln["status"])
    print(f"{len(task_out)} tasks, {len(out_lines)} lines ({shown} shown), "
          f"{len(unsorted['tasks'])} not sorted, {len(req['groups'])} request groups, {len(warnings)} warnings")


NOTES = TW / "notes"
NOTES_MENTION = re.compile(r"notes/(?:archive/[\w-]+/)?([\w.-]+?\.md|T-\d+/)")


def index_notes():
    """Notes the board can show, by name as tasks cite them: "T-3390.md", "someday.md", or "T-1114/" (a folder:
    its .md files). Values are paths under notes/ (served as twnotes); a current note wins over an archived one."""
    index = {}
    places = [NOTES] + sorted(p for p in (NOTES / "archive").glob("*") if p.is_dir())
    for place in reversed(places):              # current last, so it overwrites
        for p in place.iterdir():
            rel = p.relative_to(NOTES).as_posix()
            if p.is_file() and p.suffix == ".md":
                index[p.name] = rel
            elif p.is_dir() and re.fullmatch(r"T-\d+", p.name):
                files = sorted(f.relative_to(NOTES).as_posix() for f in p.rglob("*.md"))
                if files:
                    index[p.name + "/"] = files
    return index


def task_notes(tid, text, index):
    """The task's notes: its own file if the text cites it (T-<id>.md, T-<id>-*.md or the T-<id>/ folder), else the
    first notes file it cites (another task's, someday.md), else T-<id>.md if one exists."""
    cited = [m for m in NOTES_MENTION.findall(text) if m in index]
    own = [m for m in cited if re.match(re.escape(tid) + r"(\.md|/|-)", m)]
    for name in own + cited + [f"{tid}.md", f"{tid}/"]:
        if name in index:
            return name
    return None


def archive_entries(index):
    """Closed tasks from ARCHIVE.md and ARCHIVE-to-2026-10-19.md, newest file first: {id: {text, file, notes}}."""
    out = {}
    for name in ("ARCHIVE.md", "ARCHIVE-to-2026-10-19.md"):
        for raw in (read(TW / name) or "").splitlines():
            m = TASK_RE.match(raw)
            if m and m.group(1) not in out:
                tid, text = m.group(1), raw[2:].strip()
                out[tid] = {"text": text, "file": name, "notes": task_notes(tid, text, index)}
    return out


def track_layout(task_out):
    """Lays out open track tasks in a TRACK_COLS-wide grid ({id: {row, col, after}}), with tasks that have no
    arrows first and every waiting task placed below its open prerequisites."""
    opened = {tid: t for tid, t in task_out.items() if t["line"] in TRACK_LINES}

    def num(tid):
        return int(tid[2:])

    after = {
        tid: sorted({i for a in t["after"] for i in re.findall(r"T-\d+", a) if i in opened and i != tid}, key=num)
        for tid, t in opened.items()
    }

    depth = {}

    def depth_of(tid, seen):
        if tid not in depth:
            if tid in seen:      # a cycle in the tags: break it rather than hang
                return 0
            seen.add(tid)
            depth[tid] = max((depth_of(p, seen) + 1 for p in after[tid]), default=0)
        return depth[tid]

    for tid in opened:
        depth_of(tid, set())
    arrowed = {tid for tid in opened if after[tid]} | {p for deps in after.values() for p in deps}

    layout, used = {}, set()
    # tasks with no arrows first, then prerequisites before the tasks that wait on them
    for tid in sorted(opened, key=lambda i: (i in arrowed, depth[i], TRACK_LINES.index(opened[i]["line"]),
                                             opened[i]["pri"] or "P9", num(i))):
        above = [layout[p] for p in after[tid] if p in layout]
        row = max((e["row"] + 1 for e in above), default=0)
        want = max(above, key=lambda e: e["row"])["col"] if above else 0
        while all((row, c) in used for c in range(TRACK_COLS)):
            row += 1
        col = min((c for c in range(TRACK_COLS) if (row, c) not in used), key=lambda c: (abs(c - want), c))
        used.add((row, col))
        layout[tid] = {"row": row, "col": col, "after": after[tid]}
    return layout


def track_view(task_out, root):
    """The track rework tab: its lines, the open ones with a plan (tasks.py's own check), those closed since
    TRACK_SINCE, oldest first, and the grid layout for open tasks."""
    layout = track_layout(task_out)
    r = task_tool.Root(str(root))
    planned = [tid for tid, t in task_out.items() if t["line"] in TRACK_LINES and not task_tool.plan_problem(r, tid)]
    done, seen = [], set()
    for t in parse_tasks(read(root / "ARCHIVE.md") or ""):
        m = CLOSED_RE.match(t["text"])
        line = next((s for s in t["lines"] if s in TRACK_LINES), None)
        if t["id"] in seen or t["id"] in task_out or not m or m.group(2) < TRACK_SINCE or not line:
            continue
        seen.add(t["id"])
        done.append({"id": t["id"], "pri": t["pri"], "line": line, "text": m.group(1),
                     "day": m.group(2), "outcome": m.group(3)})
    return {"lines": list(TRACK_LINES), "since": TRACK_SINCE, "planned": planned, "done": done[::-1], "layout": layout}


def write_json(path, obj):
    shared_lock.write_atomic(path, json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def jsonl(path):
    out = []
    for line in (read(path) or "").splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def requests_data(now, warnings):
    """Player requests (T-3393), kept out of data.json: the groups, the reports they hold, and pasted items
    by inbox id (a paste stays readable here after the orchestrator marks it handled)."""
    try:
        doc = json.loads(read(TW / "notes" / "board-requests.json") or "{}")
    except ValueError:
        doc = {}
        warnings.append("board-requests.json does not parse")
    reports = {r["id"]: r for r in jsonl(TW / "notes" / "board-reports.jsonl") if "id" in r}
    pastes = {r["id"]: r for r in jsonl(TW / "notes" / "board-inbox.jsonl")
              if r.get("type") == "paste" and "id" in r}
    groups = doc.get("groups") or []
    for g in groups:
        for rid in g.get("reports", []):
            if rid not in reports:
                warnings.append(f"request group {g.get('id')} names a report not fetched: {rid}")
    grouped = {rid for g in groups for rid in g.get("reports", [])}
    return {
        "built": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sorted_at": doc.get("sorted_at"),
        "groups": groups,
        "reports": reports,
        "pastes": pastes,
        "unsorted_reports": [rid for rid in reports if rid not in grouped],
    }


def recent(day, now):
    if not day:
        return False
    try:
        d = dt.date.fromisoformat(day)
    except ValueError:
        return False
    return (now.date() - d).days <= DONE_DAYS


if __name__ == "__main__":
    main()
