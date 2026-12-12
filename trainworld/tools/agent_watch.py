"""Watch what a worker agent is doing, one plain line per step (Anita's ask 12-07: "i'd like to watch one more
closely"). Prints only; opens no window.

    venv/Scripts/python.exe trainworld/tools/agent_watch.py <agent name or run folder> [--follow] [--summary] [--all]

Finds the agent's latest run under artifacts/trainworld/{claude,gemini}/agents/ and reads its transcript (Claude: the
session file under ~/.claude-2/projects/, named in the run's state.json; Gemini: the run's agy.log). Each line: local
clock time, minutes since the run started, seconds the step took, what it did. "thinking" lines are the model's own
time between a result and its next step (shown when 20 s or more; --all shows every step and narration line).
--follow keeps printing as the run goes on, until it ends. --summary ends with minutes per kind of work.
Gemini logs carry no clock per step: its times are added up from each step's own duration, so they are close, not exact.
"""
import glob
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import run_history  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))          # maps root, or a tree's root
if os.path.basename(os.path.dirname(ROOT)) == ".tw-trees":
    ROOT = os.path.dirname(os.path.dirname(ROOT))
AGENTS = os.path.join(ROOT, "artifacts", "trainworld")

KINDS = [  # (key, plain name) in the order --summary prints them
    ("rules", "reading rules, brief, task notes and docs"),
    ("code", "reading code"),
    ("think", "model thinking and writing"),
    ("edit", "editing code"),
    ("rust", "Rust compile + tests"),
    ("wasm", "WASM builds"),
    ("game", "game runs, screenshots, figure diffs"),
    ("gates", "gates and typecheck"),
    ("wait", "waiting (locks, cores, waits) and refused commands"),
    ("notes", "notes, docs, task files and the report"),
    ("other", "git and other commands"),
    ("wrapup", "end-of-run write-up after a stop"),
]
NAMES = dict(KINDS)
DOC_RE = re.compile(r"(^|/)(CLAUDE|SPEC|TASKS|DECISIONS|LINES|README|brief|AGENTS)\.md\b|(^|/)ARCHIVE|(^|/)(docs|wiki|notes|research)/"
                    r"|artifacts/|\.claude/", re.I)
BACKGROUND = {}   # log path a background command writes -> (kind, plain words), for the waits on it
REFUSED_RE = re.compile(r"requires approval|^Not run|^Not launched|permission (was )?denied|was refused|does not start", re.I)


def rel(p):
    p = str(p or "").replace("\\", "/")
    m = re.search(r"\.tw-trees/[^/]+/(.*)$", p) or re.search(r"projects/maps/(.*)$", p)
    p = m.group(1) if m else p
    return p[len("trainworld/"):] if p.startswith("trainworld/") else p


def mins(s):
    return "%d s" % s if s < 90 else "%.1f min" % (s / 60)


def rust_result(out):
    """(test seconds, plain outcome) from agent_cargo / cargo test output."""
    test_s = sum(float(x) for x in re.findall(r"finished in ([\d.]+)s", out))
    passed = sum(int(x) for x in re.findall(r"(\d+) passed", out))
    failed = sum(int(x) for x in re.findall(r"(\d+) failed", out))
    if REFUSED_RE.search(out) or "refuse" in out.lower() and "test result" not in out:
        what = "refused by agent_cargo"
    elif re.search(r"error(\[E\d+\])?:", out) and "test result" not in out:
        what = "did not compile"
    elif failed:
        what = "%d failed" % failed
    elif passed:
        what = "%d passed" % passed
    else:
        what = "ok" if "test result: ok" in out or "Finished" in out else "no result line"
    return test_s, what


def command(cmd, out, dur):
    """(kind, plain words, test seconds) for one shell command."""
    c = " ".join(str(cmd).split())
    runs_cargo = re.search(r"agent_cargo\.py\S*\s+(--tree \S+\s+)?(test|check|wasm|figures|cargo)\b|\bcargo (test|build|check)\b", c)
    if not runs_cargo and re.search(r"^(grep|rg|ls|wc|cat|head|tail|sed -n|find|Select-String|Get-Content|Get-ChildItem|dir)\b", c):
        return ("rules" if DOC_RE.search(c.replace("\\", "/")) else "code"), "looked: " + c[:70], 0
    if not runs_cargo and re.search(r"^git\b", c):
        return "other", c[:70], 0
    if runs_cargo:
        if " wasm" in c:
            return "wasm", "built the tree's WASM", 0
        if " figures" in c:
            return "game", "ran the NYC figure diff", 0
        if re.search(r" check\b", c):
            return "rust", "Rust compile check (%s)" % rust_result(out)[1], 0
        if " test" in c:
            test_s, what = rust_result(out)
            m = re.search(r" test\s+(?:--lib\s+)?([A-Za-z0-9_:]+)", c)
            filt = " (only %s)" % m.group(1) if m and m.group(1) not in ("2", "--demand") else " (full)"
            comp = max(0.0, dur - test_s)
            return "rust", "ran Rust tests%s: %s, %s (%s compiling)" % (filt, what, mins(dur), mins(comp)), min(test_s, dur)
        return "rust", "cargo: " + c[:70], 0
    if "gates.mjs" in c:
        return "gates", "ran the gates: " + (out.strip().splitlines() or ["?"])[-1][:80], 0
    if "npm run check" in c or re.search(r"\btsc\b", c):
        return "gates", "typecheck", 0
    if re.search(r"agent-tree\.mjs\s+wasm|npm run wasm", c):
        return "wasm", "built WASM", 0
    if "wait.mjs" in c:
        target = c.split("wait.mjs", 1)[1].strip().strip("'\"").split()[0].strip("'\"").replace("\\", "/")
        kind, words = BACKGROUND.get(target) or BACKGROUND.get(os.path.basename(target)) or (
            ("rust", "Rust build/tests") if re.search(r"test|cargo|check|build", target) else
            ("game", "figure diff") if re.search(r"figure|demand_mem", target) else
            ("wasm", "WASM build") if "wasm" in target else ("wait", os.path.basename(target)))
        test_s, what = rust_result(out) if kind == "rust" else (0, "")
        done = "timed out" not in out and "moved to the background" not in out
        return kind, "waited on %s%s" % (words, (": " + what) if done and what else " (still going)"), test_s
    if re.search(r"play\.mjs|claude_play|dev-nowatch|perf_bench|edit_bench|screenshot|playwright", c):
        return "game", "game: " + c[:70], 0
    if re.search(r"\bcores\.py\b|^sleep\b|Start-Sleep", c):
        return "wait", c[:70], 0
    if re.search(r"changelog\.py|tasks\.py|asks\.py", c):
        return "notes", c[:70], 0
    if re.search(r"^(git|cd [^;&]+&&\s*git)\b", c):
        return "other", c[:70], 0
    if re.search(r"^(grep|rg|ls|wc|cat|head|tail|sed -n|find|Select-String|Get-Content|Get-ChildItem|dir)\b", c):
        return ("rules" if DOC_RE.search(c.replace("\\", "/")) else "code"), "looked: " + c[:70], 0
    if re.search(r"python[^|]*\s-\s*<<|open\(.*write|\.write_text", c):
        return "edit", "edited files with a script", 0
    return "other", "ran " + c[:70], 0


class Book:
    """Splits wall-clock time into kinds of work: every second goes to exactly one kind."""

    def __init__(self, out, follow, every):
        self.out, self.follow, self.every = out, follow, every
        self.t0 = self.cursor = None
        self.by = {k: 0.0 for k, _ in KINDS}
        self.between = self.test_s = 0.0
        self.counts = {"rust runs": 0, "refused": 0, "edits": 0, "reads": 0, "sessions": 0}
        self.wrapup = False
        self.live = False   # set once --follow has caught up; then steps also print when they start

    def line(self, t, dur, words):
        if t is None:
            return
        local = datetime.fromtimestamp(t).strftime("%H:%M:%S")
        self.out("%s  +%5.1fm  %5ds  %s" % (local, (t - self.t0) / 60, round(dur), words))

    def start(self, t, words):
        if self.t0 is None:
            self.t0 = self.cursor = t
            self.line(t, 0, words)
        else:
            gap = max(0.0, t - self.cursor)
            self.between += gap
            self.cursor = t
            if gap < 60:
                words = words.replace("resumed by the orchestrator", "message from the orchestrator")
            self.line(t, gap, words + ("" if gap < 60 else " (after %s between sessions)" % mins(gap)))
            if gap < 60:
                return
        self.counts["sessions"] += 1

    def think(self, t, kind="think", words="thinking"):
        gap = max(0.0, t - self.cursor)
        self.by["wrapup" if self.wrapup else kind] += gap
        self.cursor = max(self.cursor, t)
        if gap >= 20 or (self.every and gap >= 1):
            self.line(t, gap, words)

    def step(self, t0, t1, kind, words, test_s=0.0):
        dur = max(0.0, t1 - max(t0, self.cursor))
        self.by["wrapup" if self.wrapup else kind] += dur
        self.test_s += test_s if kind == "rust" and not self.wrapup else 0
        self.cursor = max(self.cursor, t1)
        self.line(t0, t1 - t0, words)

    def summary(self):
        run = sum(self.by.values())
        self.out("")
        self.out("run time %s over %d session(s)%s" % (mins(run), self.counts["sessions"],
                 "; %s between sessions not counted" % mins(self.between) if self.between >= 30 else ""))
        for k, name in KINDS:
            if self.by[k] >= 1:
                extra = ""
                if k == "rust":
                    extra = " (tests running %s; compiling, linking and core waits %s)" % (
                        mins(min(self.test_s, self.by[k])), mins(max(0.0, self.by[k] - self.test_s)))
                self.out("  %6.1f min  %3d%%  %s%s" % (self.by[k] / 60, 100 * self.by[k] / max(run, 1), name, extra))
        self.out("  " + ", ".join("%s %d" % kv for kv in self.counts.items() if kv[0] != "sessions"))


def ts(s):
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp() + float("0" + s[19:23])


def claude_tool(book, use, res, t1):
    name, inp = use["name"], use["input"]
    content = res.get("content")
    out = content if isinstance(content, str) else "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict))
    if REFUSED_RE.search(out[:300]):
        book.counts["refused"] += 1
        what = inp.get("command") or inp.get("file_path") or inp.get("pattern") or ""
        return book.step(use["t"], t1, "wait", "refused: " + " ".join(str(what).split())[:80])
    if name == "Read":
        p = rel(inp.get("file_path"))
        n = ((use.get("result") or {}).get("file") or {}).get("numLines") or inp.get("limit") or "?"
        book.counts["reads"] += 1
        return book.step(use["t"], t1, "rules" if DOC_RE.search(p) else "code", "read %s (%s lines)" % (p, n))
    if name in ("Edit", "MultiEdit", "Write", "NotebookEdit"):
        p = rel(inp.get("file_path") or inp.get("notebook_path"))
        book.counts["edits"] += 1
        return book.step(use["t"], t1, "notes" if DOC_RE.search(p) or p.endswith(".json") and "changelog" in p else "edit",
                         ("wrote " if name == "Write" else "edited ") + p)
    if name in ("Grep", "Glob"):
        p = rel(inp.get("path") or "")
        return book.step(use["t"], t1, "rules" if DOC_RE.search(p + " " + inp.get("pattern", "")) else "code",
                         "searched %s for %s" % (p or "the tree", inp.get("pattern", "")[:50]))
    if name in ("Bash", "PowerShell"):
        kind, words, test_s = command(inp.get("command", ""), out, t1 - use["t"])
        m = re.search(r">\s*(\S+\.(?:log|txt|out))", inp.get("command", ""))
        moved = "moved to the background" in out[:400] and "wait.mjs" not in inp.get("command", "")
        label = re.sub(r"^ran ", "", words.split(":")[0])
        if m and (inp.get("run_in_background") or moved):
            BACKGROUND[m.group(1).strip("'\"").replace("\\", "/")] = (kind, label)
        if (use.get("result") or {}).get("backgroundTaskId"):
            BACKGROUND[use["result"]["backgroundTaskId"] + ".output"] = (kind, label)
        if inp.get("run_in_background"):
            words = "started in the background: " + label
        elif moved:
            words = "%s: still going after %s, moved to the background" % (words.split(":")[0], mins(t1 - use["t"]))
        book.counts["rust runs"] += words.startswith(("ran Rust tests", "started in the background: Rust tests"))
        if "wait.mjs" in inp.get("command", "") and "moved to the background" in out[:400]:
            words += ", then moved to the background"
        if kind == "edit":
            book.counts["edits"] += 1
        return book.step(use["t"], t1, kind, words, test_s)
    if name == "TodoWrite":
        return book.step(use["t"], t1, "notes", "updated its to-do list")
    return book.step(use["t"], t1, "other", name)


def claude_feed(book, rec, pending):
    if rec.get("isSidechain") or "timestamp" not in rec:
        return
    t, typ = ts(rec["timestamp"]), rec.get("type")
    msg = rec.get("message") or {}
    content = msg.get("content")
    if typ == "user" and (isinstance(content, str) or content and all(c.get("type") == "text" for c in content)):
        text = content if isinstance(content, str) else " ".join(c.get("text", "") for c in content)
        if book.t0 is None:
            return book.start(t, "started with its brief (%d chars)" % len(text))
        if text.startswith("The runner has stopped your work"):
            book.wrapup = True
            return book.start(t, "stopped by the runner; writing up notes only")
        if text.startswith("The orchestrator has cleared") or text.lstrip().startswith("You stopped") or len(text) > 200:
            book.wrapup = False
            return book.start(t, "resumed by the orchestrator: " + " ".join(text.split())[:90])
        return
    if typ == "assistant":
        for c in content or []:
            if c.get("type") == "tool_use":
                book.think(t)
                pending[c["id"]] = {"name": c["name"], "input": c.get("input") or {}, "t": t}
                if book.live:
                    book.out("          ..  started %s" % (c.get("input", {}).get("description") or c["name"]))
            elif c.get("type") == "text" and c.get("text", "").strip():
                report = len(c["text"]) > 600
                book.think(t, "notes" if report else "think", "wrote the report" if report else "thinking")
                if book.every or report or book.live:
                    book.out("          ..  says: " + " ".join(c["text"].split())[:110])
    elif typ == "user" and isinstance(content, list):
        for c in content:
            if c.get("type") == "tool_result" and c.get("tool_use_id") in pending:
                use = pending.pop(c["tool_use_id"])
                use["result"] = rec.get("toolUseResult") if isinstance(rec.get("toolUseResult"), dict) else {}
                claude_tool(book, use, c, t)


GEMINI_EDIT = ("edit_file", "write_file", "replace_file_content", "multi_replace_file_content", "write_to_file", "sed_file")


def gemini_feed(book, line, clock):
    """One agy.log line. clock[0] is the running time: '## <time> start' sets it, each step adds its own duration."""
    m = re.match(r"## (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (start|user message|closed)", line)
    if m:
        t = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
        if m.group(2) == "start":
            clock[0] = max(clock[0] or 0, t)
            book.start(clock[0] if book.t0 is not None else t, "started (Gemini)" if book.t0 is None else "resumed")
            clock[0] = book.cursor
        return
    if not line.startswith("{") or book.t0 is None:
        return
    try:
        s = json.loads(line).get("step_update") or {}
    except ValueError:
        return
    if s.get("state") != "DONE" or not s.get("duration_seconds"):
        return
    d = float(s["duration_seconds"])
    t0 = clock[0]
    clock[0] += d
    if s.get("step_type") == "agent_response":
        book.think(clock[0])
        if book.every and s.get("text_delta"):
            book.out("          ..  says: " + " ".join(s["text_delta"].split())[:110])
        return
    if s.get("step_type") != "tool":
        return book.think(clock[0], "other", s.get("step_type", "step"))
    info = s.get("tool_info") or {}
    p, name = info.get("parameters") or {}, s.get("tool_name", "")
    out = str(info.get("output", ""))
    path = rel(p.get("Path") or p.get("AbsolutePath") or p.get("TargetFile") or p.get("SearchPath") or p.get("DirectoryPath") or "")
    if REFUSED_RE.search(out[:300]):
        book.counts["refused"] += 1
        return book.step(t0, clock[0], "wait", "refused: " + (p.get("CommandLine") or path)[:80])
    if name == "run_command":
        kind, words, test_s = command(p.get("CommandLine", ""), out, d)
        book.counts["rust runs"] += "ran Rust tests" in words
        return book.step(t0, clock[0], kind, words, test_s)
    if name in GEMINI_EDIT:
        book.counts["edits"] += 1
        return book.step(t0, clock[0], "notes" if DOC_RE.search(path) else "edit", "edited " + path)
    if name in ("read_file", "view_file", "grep_search", "find_by_name", "list_dir"):
        book.counts["reads"] += name in ("read_file", "view_file")
        n = re.match(r"(\d+) lines", out)
        words = "read %s (%s lines)" % (path, n.group(1) if n else "?") if "file" in name else "%s %s %s" % (
            name.replace("_", " "), path, p.get("Query") or p.get("Pattern") or "")
        return book.step(t0, clock[0], "rules" if DOC_RE.search(path) else "code", words)
    if name in ("command_status", "wait", "wait_5_seconds", "manage_task"):
        return book.step(t0, clock[0], "wait", "waited on a running command")
    return book.step(t0, clock[0], "other", name)


def find_run(name):
    if os.path.isdir(name):
        return os.path.abspath(name)
    runs = []
    for kind, sub in run_history.RUNNER_DIRS:
        for d in glob.glob(os.path.join(AGENTS, kind, sub, glob.escape(name) + "-*")):
            m = re.match(re.escape(name) + r"-(\d{8})-(\d{4,6})$", os.path.basename(d))
            if m or os.path.basename(d) == name:
                runs.append(((m.group(1) + m.group(2).ljust(6, "0")) if m else "", d))
        exact = os.path.join(AGENTS, kind, sub, name)
        if os.path.isdir(exact):
            runs.append(("~", exact))
    if not runs:
        kinds = ",".join(k for k, _ in run_history.RUNNER_DIRS)
        sys.exit("No run found for %r under %s" % (name, os.path.join(AGENTS, "{%s}" % kinds, "agents")))
    return max(runs)[1]


def transcript(run, state):
    sid = state.get("session_id")
    if not sid:
        return None
    home = os.path.expanduser("~")
    cfg = os.path.join(home, ".claude-2" if state.get("account", 2) == 2 else ".claude")
    tree = os.path.join(ROOT, ".tw-trees", state.get("tree") or "")
    p = os.path.join(cfg, "projects", re.sub(r"[^A-Za-z0-9]", "-", tree), sid + ".jsonl")
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(home, ".claude*", "projects", "*", sid + ".jsonl"))
    return hits[0] if hits else p


def read_state(run):
    try:
        with open(os.path.join(run, "state.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    follow, every, summary = "--follow" in argv, "--all" in argv, "--summary" in argv
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except AttributeError:
        pass
    run = find_run(args[0])
    state = read_state(run)
    gemini = os.path.exists(os.path.join(run, "agy.log")) or "gemini" in run.replace("\\", "/").split("/agents/")[0]
    path = os.path.join(run, "agy.log") if gemini else transcript(run, state)
    print("%s  (%s, %s, task %s, %s)" % (os.path.basename(run), "Gemini" if gemini else "Claude", state.get("model", "?"),
                                         state.get("task") or "-", state.get("status", "?")))
    print("transcript: %s" % path)
    print("clock     since    took  what")
    book = Book(print, follow, every)
    pending, clock, pos, buf = {}, [None], 0, ""
    quiet_since = time.time()
    while True:
        try:
            with open(path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
                pos += len(chunk)
        except OSError:
            chunk = b""
        buf += chunk.decode("utf-8", errors="replace")
        *done, buf = buf.split("\n")
        for ln in done:
            ln = ln.strip()
            if gemini:
                gemini_feed(book, ln, clock)
            elif ln.startswith("{"):
                try:
                    claude_feed(book, json.loads(ln), pending)
                except (ValueError, KeyError, TypeError, AttributeError):
                    pass
        if done:
            quiet_since = time.time()
        if not follow:
            break
        if not book.live:
            book.live = True
            print("---- caught up; following (Ctrl+C stops watching, not the agent) ----")
        if read_state(run).get("status", "running") != "running" and time.time() - quiet_since > 10:
            print("run ended: %s" % read_state(run).get("status"))
            break
        time.sleep(3)
    for use in pending.values():
        print("          ..  still running: %s (%s so far)" % (use["input"].get("description") or use["name"],
                                                             mins(time.time() - use["t"])))
    if summary or not follow:
        book.summary()


if __name__ == "__main__":
    main(sys.argv[1:])
