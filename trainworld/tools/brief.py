r"""Write a task brief, launch on the board and start its worker from the maps root:
  venv\Scripts\python.exe trainworld/tools/brief.py T-123 [--kind sim] [--model neon] [--tree t123]
      [--decisions "..."] [--her-words "..."] [--todo "<text in the TODO.md short-term item>"] [--invariant]
      [--files a,b#fn | --files none] [--trivial "..."] [--diagnosis "..."] [--anita-ok "..."] [--her-ok "..."] [--no-start]
  venv/Scripts/python.exe trainworld/tools/brief.py <task id> --closing --tree <name>
--files is required only without a Production files block, and refused with one.
--no-start writes the brief and prints its path and files. Use it for --kind translate and Antigravity.
--kind overrides the measuring budget (ui, logic, edit, sim, loading, tooling, translate).
--decisions and --her-words may repeat. --todo copies the matching short-term item verbatim.
Reads TASKS.md, LINES.md, notes, TODO.md and the board from the main tree (a worktree has no board); opens with the task's Context, Goal, line/chain and her words.
Collects what is filed under the task id (T-5845), so no path has to be retyped: its plan (approved only with a passing
check, else "draft plan" and a warning on stderr; refused if uncommitted), plans its entry names or its {after:} task has, earlier reviews and
diagnoses in artifacts/trainworld/, its notes/repeats.md entry, and her words on it in notes/handoff.md.
--root <dir> reads another copy of trainworld/ (for testing)."""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import goals  # noqa: E402
import twpaths  # noqa: E402
import worker_models  # noqa: E402
from reports import REPORT_LINES  # noqa: E402
from tasks import (AFTER_TAG, HEAD, LTAG, PLAN_VERDICT, PlanError, Root, plan_check, plan_files, plan_path,  # noqa: E402
                   files_for_plan, production_blocks, task_block as read_task_block, uncommitted_plan_error)
from worker_allowlist import L10N_BATCH, scratch_dir  # noqa: E402
KINDS = {"ui": "UI, text, CSS", "logic": "App logic", "edit": "Edit speed", "sim": "Trip figures, sim", "loading": "Loading, memory"}
# her 12-07: a check compiles in seconds where a test build takes minutes (T-5738)
TEST_LINE = ("For sim/, run python trainworld/tools/agent_cargo.py test while you work (it checks what it builds first). "
             "Run agent_cargo.py check once before reporting a sim/ change (the report is held until it passes). "
             "Run a tools/ test on its own root from testroot.make().")
EDIT_TIME_ROWS = (KINDS["sim"], KINDS["edit"], KINDS["logic"])
PLAN_CHECK_DOC = "docs/orchestrator/plan-check.md"
# the plan check's edit-time question in PLAN_CHECK_DOC, read so the wording has one copy
EDIT_TIME_ASK = re.compile(r"no plan is approved that does\): (.*?)\? \"edit time ok\"")
FILED_CAP = 5   # entries per collected list, newest first: the brief stays about 15-25 lines
FINDINGS = (("review", "*"), ("gemini", "*review*.md"), ("claude-reviews", "*"))   # under artifacts/trainworld/
VERDICT = re.compile(r"^\W*VERDICT\b")


def warn(msg):
    print(f"warning: {msg}", file=sys.stderr)


def names(tid, s):
    """Whether s names task tid, as T-5127 or as a tree or file name's t5127."""
    return re.search(rf"(?<![A-Za-z0-9])[tT]-?{tid[2:]}(?!\d)", s) is not None


def text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().replace("\r\n", "\n")
    except OSError:
        return ""


def budget_row(root, kind):
    if kind.lower() == "translate":
        return "Translate", "typecheck and translation review only, no game runs or benchmarks"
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


def master_path(path):
    """Absolute forward-slash path to a file on master, so workers don't open a stale worktree copy."""
    return os.path.abspath(path).replace(os.sep, "/")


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
    return title, (master_path(os.path.join(live, m.group(0))) if m else f"{own} (create if needed)")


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
    return read_task_block(Root(live), tid)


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


def line_title(live, slug):
    for l in text(os.path.join(live, "LINES.md")).split("\n"):
        if l.startswith(f"- {slug} |"):
            parts = [p.strip() for p in l[2:].split("|")]
            if len(parts) >= 2 and parts[1]:
                return f"{slug} ({parts[1]})"
    return slug


def waiting_on(live, tid):
    """Open task ids whose {after:...} tag names tid, in TASKS.md order."""
    out = []
    for l in text(os.path.join(live, "TASKS.md")).split("\n"):
        hm = HEAD.match(l)
        if not hm or hm.group(1) == tid:
            continue
        am = AFTER_TAG.search(hm.group(3))
        if am and tid in re.findall(r"T-\d+", am.group(1)):
            out.append(hm.group(1))
    return out


def purpose_lines(live, tid, block):
    """Context, Goal, and place in the chain (line and waiting tasks) from TASKS.md/LINES.md."""
    lines = block.split("\n")
    head = lines[0] if lines else ""
    out = []
    for l in lines[1:]:
        s = l.strip()
        if s.startswith(("- Context:", "- Goal:")):
            out.append(s[2:])
    for gid, sentence in goals.sentences(goals.read_goals(live), head).items():
        out.append(f"Serves goal {gid}: {sentence} Your report says what of {gid} is still untrue after your change.")
    parts = []
    if m := LTAG.search(head):
        parts.append(f"line {line_title(live, m.group(1).strip())}")
    if deps := waiting_on(live, tid):
        shown = ", ".join(deps[:FILED_CAP]) + (f" (+{len(deps) - FILED_CAP} more)" if len(deps) > FILED_CAP else "")
        parts.append(f"waited on by {shown}")
    if parts:
        out.append("Part of: " + "; ".join(parts) + ".")
    return out


def plan_checked(path):
    return PLAN_VERDICT.search(text(plan_check(path))) is not None


def plan_lines(live, tid, block):
    """Its own plan (approved only when its check passed: T-5835's rejected first plan sat at the same path), then the
    plans its TASKS entry names and its {after:} tasks' plans (stage tasks share another task's plan)."""
    root = Root(live)
    try:
        path = plan_path(root, tid, block)
        production_blocks(tid, files_for_plan(path))
    except PlanError as exc:
        sys.exit(str(exc))

    plan, check = master_path(path), master_path(plan_check(path))
    after = [t for m in AFTER_TAG.finditer(block) for t in re.findall(r"T-\d+", m.group(1))]
    shared = {}
    for pid in dict.fromkeys(re.findall(r"notes/(T-\d+)-(?:plan\d*|design[\w.-]*)\.md", block) + after):
        if pid == tid or len(shared) >= FILED_CAP:
            continue
        try:
            other = plan_path(root, pid)
        except PlanError as exc:
            warn(f"omitting shared plan: {exc}")
            continue
        if other != path and os.path.exists(other):
            shared[other] = pid
    cited = [f for p in (path, *shared) for f in (p, plan_check(p))]
    if why := uncommitted_plan_error(live, cited):
        sys.exit(why)
    out = []
    drafts = []
    if os.path.exists(path):
        if plan_checked(path):
            out.append(f"Plan: {plan} is approved and newer than the task text. Its model and invariant, its readers and "
                       f"owners, its Deletes list and what the player will see are settled. Its steps and line numbers were written "
                       f"without a compiler: where the code disagrees with them, take the route that keeps the settled parts and say "
                       f"in your report what you changed and why. Stop and report when a settled part can't hold, or a test the plan "
                       f"names fails. Fix every gap its check lists ({check}).")
        else:
            drafts.append((tid, check))
            out.append(f"Plan: {plan} is a draft plan, not approved (no passing check in {check}): read it, "
                       "and where it disagrees with the task text or the code, stop and report.")
    if shared:
        drafts += [(pid, master_path(plan_check(p))) for p, pid in shared.items() if not plan_checked(p)]
        out.append("Other plans this task shares or follows (read what touches it): " + ", ".join(
            f"{master_path(p)} ({'approved' if plan_checked(p) else 'draft plan'})" for p in shared) + ".")
    for pid, missing in drafts:
        warn(f"{pid}'s plan has no passing check ({missing} lacks \"VERDICT: simplest\"); the brief calls it a draft plan")
    return out


def finding_lines(live, tid):
    """Reviews and diagnoses whose file name has the task id (T-5836's worker never saw the diagnosis listing what to delete)."""
    maps = os.path.dirname(live)
    art = os.path.join(maps, "artifacts", "trainworld")
    hits = [p for d, g in FINDINGS for p in glob.glob(os.path.join(art, d, g)) if os.path.isfile(p) and names(tid, os.path.basename(p))]
    hits.sort(key=os.path.getmtime, reverse=True)
    out = []
    for p in hits[:FILED_CAP]:
        verdict = next((l.strip() for l in text(p).split("\n") if VERDICT.match(l)), "") if p.endswith((".md", ".txt")) else ""
        out.append(f"- {master_path(p)}" + (f": {verdict[:160]}" if verdict else ""))
    return [f"Earlier findings on {tid}, newest first; read them before you start:"] + out if out else []


def repeat_lines(live, tid):
    """The notes/repeats.md entries naming the task, whole: that file's top says the next brief carries the whole entry."""
    sections = re.split(r"(?m)^(?=## )", text(os.path.join(live, "notes", "repeats.md")))[1:]
    return ["A repeat ask (trainworld/notes/repeats.md): start by saying why the last fix didn't reach her, read from the code, "
            "before any new fix.\n" + s.strip() for s in sections if names(tid, s)]


def her_word_lines(live, tid, explicit=None):
    """Her words on tid: passed with --her-words, else lines under notes/handoff.md's "Her words" headings that name
    the task (dropping a single trailing " -> ..." action clause so process chatter stays out)."""
    if explicit:
        return [f"Her words on {tid}: {w}" for w in explicit]
    out, inside = [], False
    for l in text(os.path.join(live, "notes", "handoff.md")).split("\n"):
        if l.startswith("#"):
            inside = l.lstrip("#").strip().lower().startswith("her words")
        elif inside and l.strip() and names(tid, l):
            if l.count(" -> ") == 1:
                l = l.split(" -> ", 1)[0].rstrip()
            out.append(l)
    return [f"Her words on {tid} (trainworld/notes/handoff.md, newest first):"] + out[:FILED_CAP] if out else []


def rules_line(model):
    """How a worker gets trainworld/CLAUDE.md: the app loads it for a tw-builder; every other worker reads it."""
    if worker_models.is_builder(model):
        return ("trainworld/CLAUDE.md has the rules, which this brief doesn't repeat. It loads by itself when you first open a file "
                "under trainworld/, so read it yourself only if it hasn't appeared by then.")
    return "Read trainworld/CLAUDE.md first; it has the rules, which this brief doesn't repeat."


def edit_time_line(root, kind):
    if kind not in EDIT_TIME_ROWS:
        return []
    m = EDIT_TIME_ASK.search(text(os.path.join(root, PLAN_CHECK_DOC)))
    if not m:
        warn(f"{PLAN_CHECK_DOC} has no plan-check edit-time question; the brief goes without its edit-time line")
        return []
    return [f"Edit time (the plan check's question 2 in trainworld/{PLAN_CHECK_DOC}): add none of these: {m.group(1)}."]


def closing_lines(tree_dir, task):
    script = os.path.join(HERE, "..", "checks", "landing-checks.mjs")
    cmd = ["node", script, str(tree_dir)]
    if task:
        cmd.extend(["--task", task])
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            sys.exit(result.stderr or f"landing-checks.mjs exited {result.returncode}")
        rows = json.loads(result.stdout)
    except (OSError, ValueError) as e:
        sys.exit(f"landing-checks.mjs failed: {e}")
    lines = ["Before you report, run what the landing runs on your tree, from the tree root, and fix what fails."]
    for row in rows:
        condition = f"now ({row['why']})" if row["why"] else f"if {row['when']}"
        commands = " then ".join(row["worker"])
        note = " (only new diagnostics block landing)" if row["label"] == "ruff" else ""
        lines.append(f"  {row['label']} {condition}: {commands}{note}")
    lines.append('Follow trainworld/CLAUDE.md "A failing test".')
    return lines


def translation_job(a, root):
    release = twpaths.maps() / ".tw-trees" / a.tree / "trainworld"
    source = os.path.join(release if release.is_dir() else root, "app/src/i18n/intl.ts")
    match = re.search(r"export const LANGS = (\[.*?\])", text(source), re.S)
    if not match:
        sys.exit(f"Cannot read LANGS from {source}")
    langs = [lang for lang in json.loads(match[1]) if lang != "en"]
    scratch = scratch_dir(a.tree)
    return [
        f"This is the release tree tw/{a.tree}. Never rebase it or land it with finish. Do not revert or commit anything.",
        f"Translate every missing or stale key from `node trainworld/checks/i18n.mjs --stale`, including the changelog, "
        f"in all {len(langs)} languages ({', '.join(langs)}). Work about four languages at a time and check each group.",
        "Follow trainworld/docs/localization.md (Translating and style), each key's context note and the glossary. "
        "Preserve ICU placeholders exactly. Match changelog terms to that language's interface. Write naturally and briefly.",
        f"For each <lang>, run `{L10N_BATCH} <lang> --all-keys --out {scratch}/<lang>.json`. "
        f"Write the JSON object mapping keys to translations to `{scratch}/<lang>-tr.json`, then run "
        f"`node trainworld/checks/l10n.mjs merge <lang> {scratch}/<lang>-tr.json`. Fix faults and merge again.",
        f"Change only the languages' messages/ and sources/ files through merge and trainworld/notes/{a.task}.md. "
        "No manual language file edits, changelog item or screenshot.",
        "Rerun the stale check until nothing is missing or stale. Run `npm run check --prefix trainworld/app`. "
        "Review a sample of 10 lines per language against English for meaning and report any remaining doubts.",
    ]


def build(a, root):
    live = str(twpaths.main())   # where TASKS.md, TODO.md and the board are current
    title, notes = task_info(live, a.task, root)
    kind, row = budget_row(root, a.kind)
    tree_path = twpaths.maps() / ".tw-trees" / a.tree
    block = task_block(live, a.task)
    L = [f"Task {a.task}: {title}. Grep {master_path(os.path.join(live, 'TASKS.md'))} for {a.task}; notes: {notes}. "
         f"Any other notes/ file named here or in TASKS.md is master's: read it under "
         f"{master_path(os.path.join(live, 'notes'))}/. Only your own notes/{a.task}.md is in your tree."]
    L += purpose_lines(live, a.task, block) + her_word_lines(live, a.task, getattr(a, "her_words", None))
    if kind == "Translate":
        L += [f"Kind: {kind}. Budget: {row}.", *translation_job(a, root)]
    else:
        L += [f"Kind: {kind}. Budget, from the table in trainworld/CLAUDE.md: {kind} | {row}. Add no measuring beyond it.",
          "Start from the code (CLAUDE.md \"Read before you run\"): state the general rule/invariant before editing, grep for EVERY caller, reader, and sibling of the field, rule, or action you are changing (list them in your plan so none stay on the old rule), and unify/simplify instead of stacking special-case branches. If you delete, rename, or move an exported symbol or file, grep trainworld/docs/ and trainworld/wiki/ to update references before reporting. " + rules_line(a.model)]
    L += plan_lines(live, a.task, block) + finding_lines(live, a.task) + repeat_lines(live, a.task)
    L += edit_time_line(root, kind)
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
    L += line_limit_warning(root, [block, text(os.path.join(live, notes_file)), *(a.decisions or []),
                                   todo_item(live, a.todo) if a.todo else ""])
    if kind in (KINDS["sim"], KINDS["loading"]):   # the rows with Rust tests: the review lands before the full test loop
        L.append("Code written first: once one filtered test of your own case passes and agent_cargo.py check is clean, "
                 "stop before agent_cargo.py test and end your run with a short report whose first line is \"Code written\" "
                 "(what you changed, the test you ran), ending with the usual last line. A test your plan names keeps the "
                 "expected results the plan gives it: if one fails, leave its expected results as they are; "
                 "stop and report \"Code written\" with the failure. The orchestrator reviews your tree's "
                 "diff at once and resumes you with the findings; then fix them. Ask before writing a new guard, early return "
                 "or fallback on a shape the plan accepts, or a different formula, shape, constant or refusal than the plan "
                 "specifies, even when a review finding suggests it, unless the top of the plan already records that call "
                 "(a Neon worker asks its question; others stop and report). An old test that a planned rule change "
                 "breaks: change only its setup and keep every assert; if the assert checks the very rule being removed, "
                 "delete the test and say so. List each one in your notes with why. Run failing tests one at a time, "
                 "then run the closing steps and report.")
    L.extend(closing_lines(tree_path, a.task))
    L.append(f"Work only in the worktree {tree_path.as_posix()} (run everything from it).")
    o = others(live, a.tree)
    L.append("Other agents are working at the same time; leave their trees and files alone: " + ("; ".join(o) if o else "none") + ".")
    own_vite = kind != "Translate" and worker_models.is_builder(a.model)
    port = 6100 + int(a.task.split("-")[1]) % 100
    vite_line = f" Vite port {port}: node trainworld/checks/dev-nowatch.mjs {port}." if own_vite else ""
    if kind != "Translate":
        L.append(f"If a rebase stops on conflicts, resolve them, then run `node trainworld/checks/agent-tree.mjs continue {a.tree}`. "
                 "It stages the resolved files and continues the rebase. Do not run git add.")
        L.append(f"Your scratch folder, for screenshots and other files you write: {scratch_dir(a.tree)}. To reproduce a failing build step on real data, write a read-only script directly in it and run it with venv/Scripts/python.exe -I <that folder>/<name>.py (by that full path); it writes only in that folder.{vite_line}")
    L.append(f"Give any new task's line, title, context and goal in your report for the orchestrator to file. The orchestrator's launch already marked {a.task} on the board for you, and it marks {a.task} "
             f"done or left from your report: end it (before any END OF REPORT line) with one line, `Fate: done` or `Fate: left: <what is left, one line>`. "
             f"If a gate or test still fails at the end (one you fixed and reran green doesn't count), or a settled part or goal item didn't land, it is `Fate: left`. Don't run tasks.py, and don't commit.")
    L.append("If a command you need is refused, please don't work around it (another spelling, a helper script): stop and tell me which command and why you need it; I'll either allow it or suggest another way, then resume you where you were.")
    L.append("In your report, one short line each: the ways your change adds complexity (a new special case, stored value, step after edits, rule, exception or copy of a rule) and the ways it removes some, then the net.")
    L.append("One line in your report: 'Simpler than the plan: no', or the simpler way you see (a different model, fewer files). Build the plan either way unless a settled part can't hold.")
    stop_vite = " Stop your Vite and any background command before your final report." if own_vite else ""
    L.append(f"Report in {REPORT_LINES}, any question for Anita on a line starting \"Ask Anita:\"; detail goes in notes/{a.task}.md.{stop_vite}")
    return "\n".join(L) + "\n"


def production_files(live, tid, plans, override=None):
    blocks = [block for sections in production_blocks(tid, plans).values() for block in sections]
    if len(blocks) > 1:
        raise PlanError(f"{tid} has {len(blocks)} Production files blocks, combine them into one")
    if blocks and override is not None:
        raise PlanError(f"{tid} already has a Production files block, remove --files")
    if not blocks and not (override or "").strip(" ,"):
        raise PlanError(f"{tid} needs a Production files block or --files (use --files none for no files)")
    entries = blocks[0] if blocks else ([] if override == "none" else override.split(","))
    try:
        r = subprocess.run(["node", os.path.join(HERE, "..", "checks", "overlap.mjs"), "declare", "--files", ",".join(entries),
                            "--maps", os.path.dirname(os.path.abspath(live))], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode:
            raise PlanError(r.stderr.strip() or "overlap.mjs declare failed")
        got = json.loads(r.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise PlanError(f"overlap.mjs declare failed: {exc}") from exc
    if got["refused"]:
        raise PlanError("name each file with its folder from trainworld/: " + ", ".join(got["refused"]))
    return got


def command(script, *args):
    return subprocess.run([sys.executable, os.path.join(HERE, script), *args], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


FORWARD = ("trivial", "diagnosis", "anita-ok", "her-ok")


def start(a, path, files):
    common = ["--task", a.task, "--tree", a.tree, "--model", a.model]
    launch = common.copy()
    if files:
        launch.extend(["--files", ",".join(files)])
    for flag in FORWARD:
        value = getattr(a, flag.replace("-", "_"))
        if value is not None:
            launch.extend(["--" + flag, value])
    builder = worker_models.is_builder(a.model)
    tool = "builder.py" if builder else "gemini_agent.py" if a.model.startswith("gemini") else "codex_agent.py"
    worker = ["new" if builder else "start", a.tree, "--brief", str(path), *common]
    if not (twpaths.maps() / ".tw-trees" / a.tree).is_dir():
        worker.append("--new-tree")
    result = command("tasks.py", "launch", a.tree, *launch)
    if result.returncode:
        raise PlanError(result.stdout.rstrip() or "launch failed")
    for line in result.stdout.splitlines():
        if not line.startswith(("board:", "up next:", f"{a.task}: marked", f"{a.task}: already marked for")):
            print(line)
    try:
        result = command(tool, *worker)
        if result.returncode:
            raise PlanError("\n".join(result.stdout.splitlines()[-6:]) or f"{tool} failed")
    except (OSError, PlanError) as exc:
        try:
            released = command("tasks.py", "release", a.tree)
            if released.returncode:
                raise PlanError(released.stdout.rstrip())
        except (OSError, PlanError) as error:
            raise PlanError(f"{exc}\nRelease failed for {a.tree}: {error}") from error
        raise
    if builder:
        print(result.stdout.rstrip())
    else:
        for line in result.stdout.splitlines():
            if line.startswith("warning:"):
                print(line)
        label = worker_models.display_name(a.model)
        print(f"started {a.tree}: {label} on {a.task}, {a.kind} budget, {len(files)} files held")


def task_tree(tid):
    return "t" + tid[2:]


def run(a):
    if not re.fullmatch(r"T-\d+", a.task):
        raise PlanError(f"expected a task id, got {a.task}")
    a.tree = a.tree or task_tree(a.task)
    if not re.fullmatch(r"[\w.-]+", a.tree) or a.tree.endswith("."):
        raise PlanError(f"invalid tree name {a.tree}")
    if a.closing:
        print(*closing_lines(twpaths.maps() / ".tw-trees" / a.tree, a.task), sep="\n")
        return
    live = str(twpaths.main())
    plans = plan_files(Root(live), a.task, task_block(live, a.task))
    got = production_files(live, a.task, plans, a.files)
    files = got["files"]
    a.model = worker_models.worker_model(a.model or worker_models.code_model(files, got["tests"]))
    areas = {p.split("/")[1] for p in files}
    a.kind = a.kind or ("sim" if "sim" in areas else "logic" if "app" in areas else "tooling")
    brief = build(a, a.root)
    path = twpaths.scratch("orchestrator") / f"brief-{a.tree}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(brief)
    if a.no_start:
        print("files:", ",".join(files) or "none")
    else:
        start(a, path, files)
    notes = [p.removeprefix("trainworld/") + (" (held)" if not a.no_start else "") for p in got["added"]]
    if got["left"]:
        notes.append("not held: " + ", ".join(p.removeprefix("trainworld/") for p in got["left"]))
    if notes:
        print("new in the plan:", ", ".join(notes))
    print("brief:", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    for flag in ("kind", "model", "tree", "files", "todo", *FORWARD):
        ap.add_argument("--" + flag)
    ap.add_argument("--decisions", action="append")
    ap.add_argument("--her-words", action="append")
    ap.add_argument("--invariant", action="store_true")
    ap.add_argument("--closing", action="store_true")
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--root", default=os.path.dirname(HERE))
    a = ap.parse_args(argv)
    try:
        run(a)
    except (PlanError, OSError, SystemExit) as exc:
        print(f"Not started: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
