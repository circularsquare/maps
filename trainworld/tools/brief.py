"""The orchestrator's brief for a code agent, about 15 lines, from where the facts already live (T-4421). Run from the maps root:
  venv\Scripts\python.exe trainworld/tools/brief.py <task id> --kind <row> --model <m> --tree <name> --port <n> --ids <ids>
      [--decisions "..."] [--todo "<text in the TODO.md short-term item>"] [--change <c>] [--out <file>]
--change: what you will land with, for the brief's gates line (--kind tooling implies --change tooling).
--kind: a row of the measuring budget table in trainworld/CLAUDE.md (ui, logic, edit, sim, loading, or any part of the row's
name), quoted exactly; "tooling" for work with no game runs. --ids: task ids the agent may file ("none"). --decisions may
repeat. --todo copies the matching short-term item of TODO.md word for word, its indented lines too.
Reads TASKS.md, notes, TODO.md and the board from the main tree (a worktree has no board); pastes no task block.
Prints the orchestrator's launch line (tasks.py launch <tree> --task <id> ...) to stderr; the brief tells the agent its task is already marked.
--root <dir> reads another copy of trainworld/ (for testing)."""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twpaths  # noqa: E402
from reports import REPORT_LINES  # noqa: E402
from worker_allowlist import scratch_dir  # noqa: E402
CHANGES = ("fix", "feature", "delete", "refactor", "docs", "tooling")   # checks/gates.mjs's; test_brief.py holds them equal
KINDS = {"ui": "UI, text, CSS", "logic": "App logic", "edit": "Edit speed", "sim": "Trip figures, sim", "loading": "Loading, memory"}
# her 12-07: a check compiles in seconds where a test build takes minutes (T-5738)
TEST_LINE = ("Get the code compiling with python trainworld/tools/agent_cargo.py check first, then build and run tests: "
             "agent_cargo.py test for sim/, a tools/ test on its own root from testroot.make().")


def text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().replace("\r\n", "\n")
    except OSError:
        return ""


def budget_row(root, kind):
    if kind.lower() == "tooling":
        return "Tooling", "no game runs, no benchmarks"
    rows = []
    for l in text(os.path.join(root, "CLAUDE.md")).split("\n"):
        l = l.strip()
        cells = [c.strip() for c in l.strip("|").split("|")]
        if l.startswith("|") and len(cells) == 2 and not set(l) <= set("|- ") and cells[0] != "Kind of change":
            rows.append(cells)
    k = KINDS.get(kind.lower(), kind).lower()
    hit = [r for r in rows if k in r[0].lower()]
    if len(hit) != 1:
        sys.exit(f"--kind {kind!r} matches {len(hit)} budget rows; rows: " + "; ".join(r[0] for r in rows) + "; or tooling")
    return hit[0]


def task_info(live, tid, out_root):
    title, other = "", ""
    for l in text(os.path.join(live, "TASKS.md")).split("\n"):
        if l.startswith(f"- {tid} ["):
            title = re.sub(r"\{[^}]*\}\s*|\(taking[^)]*\)\s*", "", l.split("] ", 1)[1]).strip()
            i = l and text(os.path.join(live, "TASKS.md")).split("\n").index(l) + 1
            for m in text(os.path.join(live, "TASKS.md")).split("\n")[i:]:
                if not m.startswith(" "):
                    break
                if m.strip().startswith("- Other:"):
                    other = m
            break
    if not title:
        sys.exit(f"{tid} is not in TASKS.md")
    own = f"notes/{tid}.md"
    if os.path.exists(os.path.join(live, own)):
        return title, own
    m = re.search(r"notes/[\w.-]+\.md", other)
    return title, (m.group(0) if m else f"{own} (create if needed)")


def todo_item(live, needle):
    lines = text(os.path.join(live, "TODO.md")).split("\n")
    start = next((i for i, l in enumerate(lines) if "short term" in l.lower()), None)
    if start is None:
        sys.exit("TODO.md has no short term section")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("-----")), len(lines))
    items, cur = [], []
    for l in lines[start + 1:end]:
        if l.strip() and not l.startswith((" ", "\t")) and cur:
            items.append(cur)
            cur = []
        if l.strip() or cur:
            cur.append(l)
    if cur:
        items.append(cur)
    hit = [i for i in items if needle.lower() in "\n".join(i).lower()]
    if len(hit) != 1:
        sys.exit(f"--todo {needle!r} matches {len(hit)} short-term items")
    return "\n".join(hit[0]).rstrip()


def others(live, me):
    """Other agents on the board, with the dirty files of their trees."""
    try:
        board = json.loads(text(os.path.join(live, "notes", "board-live.json")))
    except ValueError:
        board = {}
    main = os.path.dirname(live)
    out = []
    for a in board.get("agents") or []:
        if a.get("tree") == me or a["name"] == me:
            continue
        tree = a.get("tree")
        s = f"{a['name']} {a.get('task', '')}"
        if tree:
            s += f" (tree {tree}"
            try:
                st = subprocess.run(["git", "-C", os.path.join(main, ".tw-trees", tree), "status", "--porcelain", "-uno"],
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8).stdout
                files = [l[3:].strip('"') for l in st.split("\n") if l.strip()]
                if files:
                    s += ": " + ", ".join(files[:6]) + (f" and {len(files) - 6} more" if len(files) > 6 else "")
            except (OSError, subprocess.SubprocessError):
                pass
            s += ")"
        out.append(s)
    return out


def similar(live, kind, tid):
    """One line on what finished agents of the same budget row (and the task's LINES line, if 3+ share it) used, from
    notes/agent-tokens.jsonl (T-4600; her 11-28: 200-500k tokens an agent, a note at 400k)."""
    recs = []
    for l in text(os.path.join(live, "notes", "agent-tokens.jsonl")).split("\n"):
        try:
            recs.append(json.loads(l))
        except ValueError:
            pass
    pool = [r for r in recs if r.get("kind") == kind and r.get("task") != tid]
    line = ""
    m = re.search(r"\{L:([\w-]+)\}", next((l for l in text(os.path.join(live, "TASKS.md")).split("\n") if l.startswith(f"- {tid} [")), ""))
    if m and len([r for r in pool if r.get("line") == m.group(1)]) >= 3:
        pool = [r for r in pool if r.get("line") == m.group(1)]
        line = f" on line {m.group(1)}"
    if len(pool) < 3:
        return f"Size: {len(pool)} finished {kind} agent(s) on record, too few for a figure; aim for one context, at most 500k tokens."
    v = sorted(r["tokens"] for r in pool)
    over = sum(x > 500_000 for x in v)
    med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) // 2
    s = (f"Size: {len(v)} finished {kind} agents{line} used a median {med // 1000}k tokens, highest {v[-1] // 1000}k"
         f" (target at most 500k; you get a note at 400k).")
    return s + (f" {over} of {len(v)} ran past 500k: split it." if over * 3 >= len(v) else "")


PATH = re.compile(r"[\w./\\-]+\.(?:tsx|ts|rs|py|mjs|js|css)\b")


def task_block(live, tid):
    """The task's TASKS.md entry: its line and the indented lines under it."""
    lines = text(os.path.join(live, "TASKS.md")).split("\n")
    i = next((i for i, l in enumerate(lines) if l.startswith(f"- {tid} [")), None)
    if i is None:
        return ""
    j = i + 1
    while j < len(lines) and lines[j].startswith(" "):
        j += 1
    return "\n".join(lines[i:j])


def line_limit_warning(root, sources):
    """One line per file named in `sources` (the task entry, its note, --decisions, --todo) that is over or near the
    landing gate's line limit (T-5552). The gate's rules and limit stay in checks/line-limit.mjs, which does the matching."""
    names = sorted({m.group(0) for s in sources for m in PATH.finditer(s)})
    script = os.path.join(root, "checks", "line-limit.mjs")
    if not names or not os.path.exists(script):
        return []
    try:
        r = subprocess.run(["node", script, "--near", *names], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=30)
        hits = json.loads(r.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    out = []
    for h in hits:
        name, n, limit = h["file"].removeprefix("trainworld/"), h["lines"], h["limit"]
        if n > limit:
            out.append(f"{name} is {n:,} lines, over the {limit:,}-line limit: a landing can't add net lines to it; "
                       "simplify in the same file if you must add.")
        else:
            out.append(f"{name} is {n:,} lines, {limit - n} short of the {limit:,}-line limit: a landing fails if it ends over.")
    return out


def gate_line(a, kind):
    """The landing's source gates as the worker's own command, with the --change the orchestrator will land with when known."""
    change = a.change or ("tooling" if kind == "Tooling" else None)
    cmd = f"node trainworld/checks/gates.mjs --change {change or '<kind>'}"
    which = "" if change else f" <kind> is what the work is: {', '.join(CHANGES[:-1])} or {CHANGES[-1]}."
    return f"Before you report, run the landing's source gates and fix what they refuse: {cmd}{which}"


def build(a, root):
    live = str(twpaths.main())   # where TASKS.md, TODO.md and the board are current
    title, notes = task_info(live, a.task, root)
    kind, row = budget_row(root, a.kind)
    tree_path = f"C:/Users/anita/projects/maps/.tw-trees/{a.tree}"
    L = [f"Task {a.task}: {title}. Grep trainworld/TASKS.md for {a.task}; notes: {notes}.",
         f"Kind: {kind}. Budget, from the table in trainworld/CLAUDE.md: {kind} | {row}. Add no measuring beyond it.",
         "Start from the code (CLAUDE.md \"Read before you run\"): state the general rule/invariant before editing, grep for EVERY caller, reader, and sibling of the field, rule, or action you are changing (list them in your plan so none stay on the old rule), and unify/simplify instead of stacking special-case branches. If you delete, rename, or move an exported symbol or file, grep trainworld/docs/ and trainworld/wiki/ to update references before reporting. Read trainworld/CLAUDE.md first; it has the rules, which this brief doesn't repeat."]
    plan, check = f"notes/{a.task}-plan.md", f"notes/{a.task}-check.md"
    if os.path.exists(os.path.join(live, plan)):   # the approved plan is newer than the task text (T-5836 built its own fix without it)
        L.append(f"Plan: build trainworld/{plan} as written; it is approved and newer than the task text. Where the code disagrees with it, "
                 "stop and report rather than build a fix of your own."
                 + (f" Fix every gap its check lists (trainworld/{check})." if os.path.exists(os.path.join(live, check)) else ""))
    if a.invariant:
        L.append("INVARIANT FIX (Anita keyword): (1) state the underlying invariant from the code before editing, "
                 "(2) unify/delete overlapping special-case branches instead of stacking another if, and "
                 "(3) add one test on the reported case, built from a library scene (sim/src/track/wasm/tests/scenes.rs, docs/test-scenes.md), "
                 "and run the scene tests so the rule checks pass on every library layout. Use library scenes for setups; if none fits, "
                 "stop and report the shape you need instead of building your own.")
    if kind in (KINDS["sim"], KINDS["loading"]):
        L.append(TEST_LINE)
    L.append(similar(live, kind, a.task))
    for d in a.decisions or []:
        L.append(f"Decision: {d}")
    if a.todo:
        L.append("From TODO.md, verbatim:\n" + todo_item(live, a.todo))
    notes_file = notes.split(" ")[0]
    L += line_limit_warning(root, [task_block(live, a.task), text(os.path.join(live, notes_file)), *(a.decisions or []),
                                   todo_item(live, a.todo) if a.todo else ""])
    if kind in (KINDS["sim"], KINDS["loading"]):   # the rows with Rust tests: the review lands before the full test loop
        L.append("Code written first: once your change compiles (agent_cargo.py check) and one filtered test of your own case "
                 "passes, stop before agent_cargo.py test and end your run with a short report whose first line is \"Code written\" "
                 "(what you changed, the test you ran), ending with the usual last line. The orchestrator reviews your tree's "
                 "diff at once and resumes you with the findings; then fix them, run agent_cargo.py test (the tests of the modules "
                 "you changed; the landing runs them all) and the gates, and report.")
    L.append(gate_line(a, kind))
    L.append(f"Work only in the worktree {tree_path} (run everything from it).")
    o = others(live, a.tree)
    L.append("Other agents are working at the same time; leave their trees and files alone: " + ("; ".join(o) if o else "none") + ".")
    L.append(f"Your scratch folder, for screenshots and other files you write: {scratch_dir(a.tree)}. To reproduce a failing build step on real data, write a read-only script directly in it and run it with venv/Scripts/python.exe -I <that folder>/<name>.py (by that full path); it writes only in that folder. Vite port {a.port}: node trainworld/checks/dev-nowatch.mjs {a.port}.")
    filing = "" if a.ids.strip().lower() == "none" else (" To file one, give its line, title, context and goal in your report; "
                                                         "the orchestrator files it.")
    L.append(f"Task ids you may file: {a.ids}.{filing} The orchestrator's launch already marked {a.task} on the board for you, and it marks {a.task} "
             f"done or left from your report: end it (before any END OF REPORT line) with one line, `Fate: done` or `Fate: left: <what is left, one line>`. "
             f"If any gate or test you ran fails, or a planned step didn't land, it is `Fate: left`. Don't run tasks.py, and don't commit.")
    L.append("If a command you need is refused, please don't work around it (another spelling, a helper script): stop and tell me which command and why you need it; I'll either allow it or suggest another way, then resume you where you were.")
    L.append("In your report, one short line each: the ways your change adds complexity (a new special case, stored value, step after edits, rule, exception or copy of a rule) and the ways it removes some, then the net.")
    L.append(f"Report in {REPORT_LINES}, any question for Anita on a line starting \"Ask Anita:\"; detail goes in notes/{a.task}.md. Stop your Vite and any background command before your final report.")
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--decisions", action="append")
    ap.add_argument("--invariant", action="store_true")
    ap.add_argument("--todo")
    ap.add_argument("--change", choices=CHANGES)
    ap.add_argument("--out")
    ap.add_argument("--root", default=os.path.dirname(HERE))
    a = ap.parse_args()
    brief = build(a, a.root)
    # the orchestrator's launch line, not the agent's: one call puts the agent on the board and marks its task
    launch = f"venv\\Scripts\\python.exe trainworld/tools/tasks.py launch {a.tree} --task {a.task} --tree {a.tree} --model {a.model}"
    print("launch line (yours, run it when you start the agent): " + launch, file=sys.stderr)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(brief)
        print(f"{a.out}: {len(brief)} characters, {len(brief.splitlines())} lines, for {a.model}")
    else:
        print(brief, end="")


if __name__ == "__main__":
    main()
