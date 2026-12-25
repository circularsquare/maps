"""The close check before a task is archived as done (T-5851): an outside read-only reviewer reads the task's goal, its
newest worker report, later agent reports, its notes and the tree's diff, and answers "done" or "not done: <missing item>".

    venv\\Scripts\\python.exe trainworld/tools/close_check.py T-1 --tree <tree dir> [--notes notes/T-1.md] [--rest T-9] [--goal-ok <ask id>]
    venv\\Scripts\\python.exe trainworld/tools/close_check.py T-1 --tree <tree dir> --skip "<why>"
    venv\\Scripts\\python.exe trainworld/tools/close_check.py T-1 --review [--tree name] [--hold] [--ask question]

agent-tree.mjs finish runs it per --task before landing (also in a dry run). It writes the tree's diff against its merge
base with master (unchanged game copies left out) to artifacts/trainworld/gemini/close-<tree>-<id>.patch and the brief beside it,
asks Neon (gemini_audit.py), or Astra (codex_audit.py) for Gemini-built work whose task had a "Code written" review, and
Claude Opus (claude_audit.py) once when that one fails or its quota is out. After such a review it adds the question
of whether anything added after that review is a new special case, a changed rule, or not in the plan. The answer is
in artifacts/trainworld/review/close-check-<id>-<date>.md. Exit 0: the last line printed is the sentence for tasks.py
done --close-check. Only --goal-ok with her answered ask accepts a regression. Other missing items refuse even
with --rest, which adds those open tasks' goals to the brief. If both reviewers fail, --skip "<why>" records why.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "board"))
sys.path.append(os.path.join(HERE, "..", "pipeline"))
import asks  # noqa: E402
import claude_audit  # noqa: E402
import progress  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import worker_models  # noqa: E402
import goals  # noqa: E402
import shared_lock  # noqa: E402
import tasks  # noqa: E402
import twpaths  # noqa: E402

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ANSWER = re.compile(r"^(done|not done: .+)$")
REGRESSION = re.compile(r"not done: further away:\s+[A-Z]\d+\s+\S.*", re.I)
TIMEOUT = "10m"
REVIEW_TIMEOUT = "30m"


def patch_spec(tree):
    return ["--", "trainworld", *(f":(exclude){p}" for p in claude_audit.copied_unedited_game_json(Path(tree)))]


def new_files(tree, spec):
    return git(tree, "ls-files", "--others", "--exclude-standard", "-z", *spec).split("\0")[:-1]


def git(tree, *args, env=None):
    return subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          creationflags=CREATE_NO_WINDOW, check=True, env=env).stdout


def tree_state(tree, spec):
    """Hash the reviewed paths without staging anything in the worker's index."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(tmp, "index"))
        git(tree, "read-tree", "HEAD", env=env)
        git(tree, "add", "-A", *spec, env=env)
        return git(tree, "write-tree", "--prefix=trainworld/", env=env).strip()


def write_json(path, **data):
    shared_lock.write_atomic(path, json.dumps(data))


def write_patch(tree, path, rev, spec):
    diff = git(tree, "diff", rev, *spec)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(diff)
    return bool(diff.strip())


def _newest_file(paths, after_ts=None):
    hits = [(os.path.getmtime(p), p) for p in paths if os.path.isfile(p)]
    if not hits:
        return None
    if after_ts is not None:
        later = [h for h in hits if h[0] >= after_ts]
        if later:
            hits = later
    return max(hits)[1]


def task_launches(root, tid):
    return [row for row in run_history.jsonl(Path(root) / run_history.LAUNCHES) if tid in row.get("tasks", [])]


def builder_launch(row):
    return not (run_history.readonly_kind(row) or row.get("bench_only"))


def builder_reports(r, tid):
    by_name = {row["name"]: row for row in task_launches(r.root, tid)}
    return [rec for rec in reports.Box(r.root).all()
            if rec.get("task") == tid
            and (rec.get("kind") in tasks.WORKER_KINDS or
                 (rec.get("agent_type") == "tw-builder" and rec.get("kind") in ("handback", "final-text")))
            and builder_launch(by_name.get(rec.get("name"), {}))]


def verdict(path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if lines and lines[-1] == "END OF ANSWER":
        lines.pop()
    changes, findings = [], []
    for line in lines:
        bare = tasks.bare(line).replace("__", "")
        if re.search(r"(?<!no )(?<!not a )\bplan change\s*:(?!\s*none\b)", bare):
            changes.append(line)
        if re.match(r"\d+[.)]\s", bare):
            findings.append(line)
    result = lines[-1].removeprefix("VERDICT: ") if lines and lines[-1].startswith("VERDICT: ") else ""
    return result, changes, findings


def reviewed_patch(art, name, tid, since, *, any_stage=False):
    """A finished read unlocks testing even when the orchestrator must settle its findings by hand."""
    stages = ("code-written", "final") if any_stage else ("code-written",)
    for stage in stages:
        for out in sorted((art / "review").glob(f"{name}-{tid}-{stage}-*.md"), reverse=True):
            if out.stat().st_mtime >= since and verdict(out)[0]:
                stamp = out.stem.split("-")[-2]
                return art / "gemini" / f"diff-{name}-{stamp}.patch"


def review_pending(root, tid, name, *, any_stage=False):
    """A fresh tree may acquire sim changes only after the runner hands it to the worker."""
    launch = next((row for row in reversed(task_launches(root, tid))
                   if row.get("tree") == name and builder_launch(row)), {})
    since = run_history.iso_epoch(launch.get("t")) or 0
    return not reviewed_patch(Path(root).parent / "artifacts/trainworld", name, tid, since, any_stage=any_stage)


def code_written_info(r, tid, tree, maps):
    """When tid had a 'Code written' stop/review, return (builder, rev, review_patch); else None.
    Uses existing records only (no new store): the worker's Code written report (or *code-written*.md review file)
    against the tree's git log, or the review's saved patch file when the worker did not commit."""
    name = os.path.basename(os.path.normpath(tree))
    recs = builder_reports(r, tid)
    cw = [x for x in recs if tasks.is_code_written(x)]
    final = [x for x in recs if not tasks.is_code_written(x)]
    art = os.path.join(maps, "artifacts", "trainworld")
    if cw:
        patch = reviewed_patch(Path(art), name, tid, run_history.iso_epoch(cw[-1].get("at")) or 0)
        if patch:
            return cw[-1]["kind"], None, str(patch)
    cw_file = None
    if not cw:
        pats = [os.path.join(art, d, f"*{k}*code-written*.md")
                for d in ("claude-reviews", "review") for k in (name, tid, tid.lower())]
        cw_file = _newest_file([p for pat in pats for p in glob.glob(pat)])
        if not cw_file:
            return None
    builder = (final[-1] if final else cw[-1]).get("kind") if (final or cw) else (
        "gemini" if os.path.basename(os.path.dirname(cw_file)) == "claude-reviews" else None)
    reviewed_at = cw[-1].get("at") if cw else datetime.fromtimestamp(
        os.path.getmtime(cw_file), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base = git(tree, "merge-base", "master", "HEAD").strip()
    rev = git(tree, "rev-list", "-1", f"--before={reviewed_at}", f"{base}..HEAD").strip() if reviewed_at else ""
    review_patch = None
    if not rev:
        after_dt = reports.parse_t(reviewed_at) if reviewed_at else None
        patch_pats = [
            os.path.join(art, "claude-reviews", f"diff-{name}-*.patch"),
            os.path.join(art, "gemini", f"diff-{name}-*.patch"),
            os.path.join(art, "gemini", f"{name}-diff*.patch"),
            os.path.join(art, "gemini", f"{tid}-diff*.patch"),
        ]
        cand = [p for pat in patch_pats for p in glob.glob(pat) if not os.path.basename(p).startswith("close-")]
        review_patch = _newest_file(cand, after_dt.timestamp() if after_dt else None)
    return builder, rev or None, review_patch


def reviewers_for(builder, has_cw):
    """A model never closes its own build: Astra checks Gemini's, Neon the rest. Opus steps in when that one fails."""
    return list(REVIEWERS_OF_GEMINI if has_cw and builder == "gemini" else REVIEWERS)


def task_lines(r, tid):
    block = tasks.task_block(r, tid).splitlines()
    if not block:
        return [f"{tid} (not in TASKS.md)"]
    return [block[0]] + [ln.strip() for ln in block[1:] if ln.strip().startswith(("- Context:", "- Goal:"))]


def write_brief(r, tid, tree, notes, patch, untracked, path, post_review=None, rest=None, draft=None):
    if draft:
        newest, later = f"Newest worker report (draft): {os.path.abspath(draft)}", []
    else:
        (worker, report), later = tasks.closing_reports(r, tid)
        newest = f"Newest worker report ({worker['name']}): {os.path.join(r.root, report)}" if worker else "Newest worker report: none"
    names = {f"notes/{tid}.md"} | ({notes.replace(os.sep, "/")} if notes else set())
    plan = tasks.plan_path(r, tid)
    plan_names = {n for n in names if re.search(r"-plan\d*\.md$", n) or os.path.normpath(os.path.join(r.root, n)) == plan}
    names -= plan_names
    note_files = [os.path.normpath(os.path.join(root, n)) for n in sorted(names) for root in (os.path.join(tree, "trainworld"), r.root)
                  if os.path.exists(os.path.join(root, n))]
    # Plans live on master: calls made mid-build are added at the plan's top there and don't reach an un-rebased tree.
    plans = {plan} | {os.path.join(r.root, n) for n in plan_names if not re.fullmatch(rf"notes/{tid}-plan\d*\.md", n)}
    plan_files = sorted({os.path.normpath(p) for p in plans if os.path.exists(p)})
    rest_ids = [t.strip() for t in str(rest or "").split(",") if t.strip()]
    rest_block = []
    if rest_ids:
        rest_block = ["Open tasks holding the rest (what they hold is not missing):"]
        for rid in rest_ids:
            rest_block.extend(f"    {ln}" for ln in task_lines(r, rid))
        rest_block.append("")
    extra = []
    if post_review:
        rev, after_patch, has_after, review_patch = post_review
        if rev:
            extra.append(f'Changes after the "Code written" review (since commit {rev[:9]}): '
                         + (after_patch if has_after else "none (working tree matches reviewed commit)."))
        elif review_patch:
            extra.append(f'Diff read by the "Code written" review: {review_patch} '
                         f"(compare with the landing's diff above to see only what came after)")
        else:
            extra.append('No commit or patch from the "Code written" review was found; compare the landing\'s diff against the plan.')
    task = task_lines(r, tid)
    questions = []
    catalog = goals.read_goals(r.root)
    tagged = goals.sentences(catalog, task[0])
    for group in (catalog, tagged):
        group.pop("T8", None)
    if tagged:
        holders = goals.serving(r.root)
        questions.append("Before the verdict, assess the goals this task serves. An existing gap alone does not block closure.")
        for gid, sentence in tagged.items():
            questions.append(f"Goal {gid}: {sentence}")
            for other in holders[gid]:
                if other != tid:
                    questions.extend(f"    {ln}" for ln in task_lines(r, other))
            questions.append(f"Write one line: goal {gid}: true OR goal {gid} still untrue: <what>; held by <T-x or nobody>")
    if catalog:
        questions.extend([
            # her 12-14: performance measurements are noisy; only a big measured step that most likely reaches
            # at least 10% of players counts, the rest benchmarks track
            "Does this change make ANY goal in GOALS.md less true than before? Include every goal above and below. "
            "For a Performance (P) goal, count only a measured, step-sized slowdown (about 2x or worse) in something "
            "at least about 10% of players would hit; anything smaller, unmeasured, or limited to rare saves is not further away.",
            *(f"Goal {gid}: {goal.sentence}" for gid, goal in catalog.items() if gid not in tagged),
            "Write 'further away: none' or 'further away: <goal id> <how it got worse>'.",
            "Any regression requires a final 'not done: further away: <goal id> <how>', even with --rest.",
        ])
    text = "\n".join([
        f"Close check for {tid}: is this task done as its goal says, on the evidence below? Read-only; change nothing.",
        "", "The task in TASKS.md:", *(f"    {ln}" for ln in task), "",
        *rest_block,
        newest,
        *(f"Agent report ({rec['name']}): {os.path.join(r.root, where)}" for rec, where in later),
        f"Notes: {', '.join(note_files) or 'none'}",
        *([f"Plan (on master; calls made mid-build sit at its top and count): {', '.join(plan_files)}"]
          if plan_files else []),
        f"The landing's diff (the worktree {tree} against its merge base with master): {patch}",
        *extra,
        *([f"New files not in the diff (read them in the tree): {', '.join(untracked)}"] if untracked else []), "",
        "Check the goal item by item against the diff and the files it touches; claims in reports count only where "
        "the diff or the files bear them out. Keep the answer short: a few lines of evidence, then the closing line.",
        "The goal has to work for players. If all that is missing is a rare case no player has reported, the task is done: "
        "name that case on its own line, \"left: <the case>\", above the closing line.",
        *(["Also check what was added after the \"Code written\" review: is any of it a new special case, a changed "
           "rule, or something the plan did not have? Calls made mid-build at the top of master's plan count. If so, "
           "answer \"not done: <the first such addition, in one line>\" instead of \"done\"."] if post_review else []),
        *questions,
        "Track rules (T8) are approved at planning. Exclude them from every refusal above, including page coverage, "
        "row or word counts and unplanned rule changes. Never refuse over track rules. If another item is missing, "
        "name that item in the verdict.",
        "The last line of your answer, before any end marker, must be exactly one of:",
        "done",
        "not done: <the first missing item, in one line>",
        "and nothing else (no VERDICT line, no markdown) on it.", ""])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def answer_of(path):
    """Keep the goal findings separate from the last line that decides task closure."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in (re.sub(r"[*`]", "", s).strip() for s in f.read().split("\n")) if ln]
    except OSError:
        return None
    # A reviewer can repeat a regression as its final verdict. Check both forms before accepting it.
    track = re.compile(r"^(?:not done:\s*)?(?:further away:\s*)?(?:goal\s+)?(?:T8|Track 8|track[- ]rules)\b", re.I)
    regression = None
    for line in reversed(lines):
        if track.match(line):
            continue
        if re.match(r"^further away:", line, re.I) and not re.match(r"further away:\s*none\b", line, re.I):
            line = f"not done: {line}"
        if line.startswith("not done: "):
            # A regression must never mask a separate missing item, even with approval.
            if not REGRESSION.fullmatch(line):
                return line, []
            regression = line
    if regression:
        return regression, []
    m = ANSWER.match(lines[-1]) if lines else None
    if m:
        findings = [line for line in lines[:-1] if re.match(r"goal [A-Z]\d+(?:: true\b| still untrue:)", line, re.I)]
        return ("done" if track.match(lines[-1]) else m.group(1)), findings


def run_tool(script, args):
    """None on success, otherwise the tool's last diagnostic."""
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, script), *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
    except OSError as e:
        return str(e)
    return None if p.returncode == 0 else f"exit {p.returncode}: {' '.join((p.stderr or p.stdout).split())[-300:]}"


def neon(brief, patch, out, timeout=TIMEOUT):
    return run_tool("gemini_audit.py", ["--brief", brief, "--out", out, "--cwd", str(twpaths.maps()), "--timeout", timeout])


def opus(brief, patch, out, timeout=TIMEOUT):
    return run_tool("claude_audit.py", ["--model", "opus", "--brief", brief, "--diff", patch, "--out", out, "--timeout", timeout])


def astra(brief, patch, out, timeout=TIMEOUT):
    return run_tool("codex_audit.py", ["--brief", brief, "--out", out, "--cwd", str(twpaths.maps()), "--timeout", timeout])


REVIEWERS = [("Neon", neon), ("Claude Opus", opus)]
REVIEWERS_OF_GEMINI = [("Astra", astra), ("Claude Opus", opus)]


def check(r, tid, tree, notes=None, rest=None, skip=None, reviewers=None, maps=None, today=None, goal_ok=None,
          draft=None, builder=None, on_asking=None):
    """Draft checks reserve exit 1 for a reviewer's refusal. Exit 2 lets the landing retry a failed check."""
    if draft and not tasks.fate_done(tasks.read(draft)[0]):
        return 0, "Close check: not run (Fate is not done)."
    if goal_ok is not None and not any(e.get("id") == goal_ok for e in asks.answers(asks.Store(r.root).logged())):
        return 1, f"{tid}: --goal-ok {goal_ok}: no recorded answer for this ask."
    if skip:
        return 0, f"Close check skipped: {skip.strip().rstrip('.')}."
    maps = maps or str(twpaths.maps())
    name = os.path.basename(os.path.normpath(tree))
    gem = os.path.join(maps, "artifacts", "trainworld", "gemini")
    os.makedirs(gem, exist_ok=True)
    record = Path(gem) / f"close-{name}-{tid}-draft.json"
    spec = patch_spec(tree)
    if draft:
        record.unlink(missing_ok=True)
        state = tree_state(tree, spec)
    elif rest is None and goal_ok is None and record.is_file():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["state"] == tree_state(tree, spec):
            return 0, saved["message"] + " (on the worker's report; tree unchanged)"
    suffix = "-draft" if draft else ""
    patch = os.path.join(gem, f"close-{name}-{tid}{suffix}.patch")
    brief = os.path.join(gem, f"close-{name}-{tid}-brief{suffix}.md")
    base = git(tree, "merge-base", "master", "HEAD").strip()
    write_patch(tree, patch, base, spec)

    untracked = new_files(tree, spec)
    cw = code_written_info(r, tid, tree, maps)
    post_review = None
    if cw:
        _, rev, review_patch = cw
        after_patch, has_after = None, False
        if rev:
            after_patch = os.path.join(gem, f"close-{name}-{tid}-after{suffix}.patch")
            has_after = write_patch(tree, after_patch, rev, spec)
        post_review = (rev, after_patch, has_after, review_patch)
    try:
        write_brief(r, tid, tree, notes, patch, untracked, brief, post_review=post_review, rest=rest, draft=draft)
    except tasks.PlanError as exc:
        return (2 if draft else 1), str(exc)
    if on_asking:
        on_asking()
    stem = os.path.join(maps, "artifacts", "trainworld", "review", f"close-check-{tid}-{(today or date.today()).isoformat()}")
    order = list(reviewers) if reviewers is not None else reviewers_for(builder if draft else cw and cw[0], bool(draft or cw))
    if draft:
        order = order[:1]
    failed = []
    for who, run in order:
        out = f"{stem}{suffix}{'-' + who.split()[-1].lower() if failed else ''}.md"
        why = run(brief, patch, out)
        answer = None if why else answer_of(out)
        if answer is None:
            failed.append(f"{who}: {why or f'no done / not done line at the end of {out}'}")
            continue
        by = who if not failed else f"{who}, {order[0][0]} failed"
        ans, findings = answer
        if ans == "done":
            message = " ".join([f"Close check ({by}): done.", *findings])
            if draft:
                write_json(record, state=state, message=message)
            return 0, message
        if draft:
            return 1, f"{tid}: the close check ({by}) on the draft says {ans}"
        if REGRESSION.fullmatch(ans):
            if goal_ok:
                return 0, f"Close check ({by}): goal trade approved: {goal_ok}."
            return 1, f"{tid}: the close check ({by}) says {ans} ({out}). Fix the regression before landing."
        if rest:
            return 1, (f"{tid}: the close check ({by}) says {ans} ({out}); --rest {rest} does not hold that missing item. "
                       f"Land with --left {tid} \"<what is left>\" to keep it open, or file it as a task and pass --rest.")
        return 1, (f"{tid}: the close check ({by}) says {ans} ({out}). Land with --left {tid} \"<what is left>\" to keep it "
                   f"open, or file the rest and pass --rest T-y.")
    if draft:
        return 2, f"{tid}: the draft close check failed ({'; '.join(failed)})."
    return 1, (f"{tid}: the close check failed ({'; '.join(failed)}). Run finish again, or pass --no-close-check \"<why>\" "
               f"(the reason goes in the archive line).")


def helium_read(art, stem, context, kind):
    path = art / "review" / f"{stem}-helium-{kind}.md"
    why = run_tool("gemini_audit.py", ["--model", "helium", "--effort", "xhigh",
                   "--brief", art / "gemini" / f"helium-code-{kind}.md", "--out", path,
                   "--timeout", REVIEW_TIMEOUT, context])
    if why or not path.is_file():
        return None, f"Helium {kind} failed: {why or 'no answer'}"
    return path, None


def act_on_review(r, tid, tree, rec, out, hold, reads):
    result, changes, findings = verdict(out)
    if changes:
        return 1, "\n".join([*changes, "Settle the plan before resuming. Nothing sent."])
    if not re.fullmatch(r"PASS|FIX \d+(?:(?:, *| +)\d+)*", result):
        return 2, "No final VERDICT: PASS or VERDICT: FIX <numbers>. Nothing sent."
    fix = result.startswith("FIX")
    details = [result, *findings] if fix else [result]
    if hold:
        details.append("Held. Nothing sent.")
    elif not fix and not tasks.is_code_written(rec):
        details.append("Passed, ready for finish.")
    else:
        note = f"Review findings in {out}." if fix else f"Review passed ({out})."
        if reads:
            note += " Independent Helium reads: " + ", ".join(map(str, reads)) + "."
        if fix or reads:
            note += " Check each finding against the code, fix the real ones and name the others."
        if not fix:
            note += " Finish the tests, notes and changelog."
        if rec["kind"] not in tasks.WORKER_KINDS:
            import brief
            details.extend([f"Send to the builder: {note}", *brief.closing_lines(tree, tid)])
        else:
            why = run_tool(f"{rec['kind']}_agent.py", ["resume", rec["name"], "--note", note])
            if why:
                return 2, "\n".join([*details, f"Resume failed: {why}"])
            reports.Box(r.root).mark_read(rec, "close_check", note)
            details.append(f"Sent to {rec['name']} to {'check findings' if fix else 'finish'}.")
    return 0, "\n".join(details)


def review(r, tid, tree, *, ask=None, hold=False, reviewer=None, notes=None):
    tree = Path(tree)
    name = tree.name
    if not (tree / ".git").exists():
        return 2, f"Not reviewed: no such tree {tree}"
    busy = run_history.busy_trees(r.root).get(name.lower())
    if busy:
        return 2, f"Not reviewed: wait for {busy}"
    recs = builder_reports(r, tid)
    if not recs:
        return 2, f"Not reviewed: no builder report for {tid}"
    rec = recs[-1]
    refusal = reports.unfiled_refusal(r.root, [rec])
    if refusal:
        return 2, f"Not reviewed: {refusal}"
    cw = tasks.is_code_written(rec)
    if not cw and not hold:
        left = tasks.open_work(r, tid, notes, str(tree))
        if left:
            return 2, f"Not reviewed: {left[0]}. Use --hold for a --left landing."

    base = git(tree, "merge-base", "master", "HEAD").strip()
    spec = patch_spec(tree)
    new = new_files(tree, spec)
    changed = git(tree, "diff", "--name-only", "--no-renames", "-z", base, *spec).split("\0") + new
    sim = any(p.startswith("trainworld/sim/") for p in changed)
    if ask is None:
        if not sim and not any(p.startswith(("trainworld/app/", "trainworld/pipeline/")) for p in changed):
            return 0, f"{tid}: no review due outside sim, app and pipeline."
        if not cw and not review_pending(r.root, tid, name):
            return 0, f"{tid}: already reviewed at Code written."

    plan = tasks.plan_path(r, tid)
    art = Path(r.root).parent / "artifacts/trainworld"
    gem = art / "gemini"
    gem.mkdir(parents=True, exist_ok=True)
    (art / "review").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    stem = f"{name}-{tid}-{stamp}"
    patch = gem / f"diff-{name}-{stamp}.patch"
    write_patch(tree, patch, base, spec)
    context = f"Tree: {tree}\nDiff: {patch}\nPlan: {plan}"
    if new:
        context += "\nNew files to read in the tree: " + ", ".join(new)
    model = rec.get("model") or rec["kind"]
    who = reviewer or worker_models.display_name(worker_models.checker(model)).lower()
    stage = "code-written" if cw else "final"
    out = art / "review" / f"{name}-{tid}-{stage}-{stamp}-{who}.md"
    brief = gem / f"{stem}-brief.md"
    text = [*task_lines(r, tid), context, f"Notes: {tree / 'trainworld' / (notes or f'notes/{tid}.md')}",
            "Adversarially check the diff against the plan, including every reader in its readers list.",
            "Judge the code and any tests in the change. Full test runs, notes, changelog items and DECISIONS "
            "entries come later; their absence is not a finding. If a finding's fix would change a rule, formula "
            "or refusal the plan specifies, or add a fallback, start that finding with PLAN CHANGE: and repeat "
            "it on the VERDICT line.",
            "For each fix in the change, ask whether it treats the place a fault showed (one more case, guard, "
            "flag or branch) instead of its cause; if so, start that finding with PATCH:, name the cause, and "
            "the one rule or stored fact that would remove it."]
    messages, reads = [], []
    with progress.Progress(f"{tid} review") as status, ThreadPoolExecutor(2) as pool:
        quick = [pool.submit(helium_read, art, stem, context, kind) for kind in ("leftovers", "readers")] if cw and sim else []
        if ask:
            text.append(ask)
        text.append("Number findings (1. ...). End with exactly VERDICT: PASS or VERDICT: FIX <numbers> "
                    "(comma-separated), before any end marker.")
        brief.write_text("\n\n".join(text), encoding="utf-8")
        status.label = who
        pending = out.with_suffix(".pending")
        why = {"neon": neon, "opus": opus, "astra": astra}[who](brief, patch, pending, REVIEW_TIMEOUT)
        status.label = "Helium reads"
        for future in quick:
            path, error = future.result()
            if error:
                messages.append(error)
            else:
                reads.append(path)
                messages.append(f"Helium: {path}")
        if why or not pending.is_file():
            return 2, "\n".join([*messages, f"{who} failed: {why or 'no answer'}. Nothing sent."])
        shared_lock.replace_atomic(pending, out)
    code, message = act_on_review(r, tid, tree, rec, out, hold, reads)
    builder = worker_models.display_name(model)
    return code, "\n".join([*messages, f"{tid} ({builder}, {stage}): {who.title()} says {message}", f"Review: {out}"])


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--tree", help="worktree folder (review defaults to t<id> under .tw-trees)")
    ap.add_argument("--review", action="store_true", help="review the builder report and resume when appropriate")
    ap.add_argument("--hold", action="store_true", help="review without sending or marking read")
    ap.add_argument("--ask", help="force a review with an extra question")
    ap.add_argument("--reviewer", choices=("opus", "neon", "astra"))
    ap.add_argument("--notes")
    ap.add_argument("--result", type=Path, help="publish brief readiness and the final answer for finish")
    ap.add_argument("--draft", help="worker report to check once before handback")
    ap.add_argument("--builder", choices=("gemini", "claude", "codex"))
    ap.add_argument("--rest", help="open tasks holding the rest: their goals go into the brief as evidence (\"not done\" still refuses)")
    closing = ap.add_mutually_exclusive_group()
    closing.add_argument("--skip", help="no check; the reason goes in the archive line")
    closing.add_argument("--goal-ok", help="answered ask approving a goal regression")
    a = ap.parse_args(argv)
    if a.review:
        if any((a.result, a.draft, a.builder, a.rest, a.skip, a.goal_ok)):
            ap.error("--review cannot take closing options")
        if not re.fullmatch(r"T-\d+", a.id, re.I):
            ap.error("--review needs a task id like T-7")
        tree = Path(a.tree or a.id.lower().replace("-", ""))
        if not tree.is_absolute():
            tree = twpaths.maps() / ".tw-trees" / tree if len(tree.parts) == 1 else tree.absolute()
        try:
            code, msg = review(tasks.Root(str(twpaths.main())), a.id.upper(), tree, ask=a.ask, hold=a.hold,
                               reviewer=a.reviewer, notes=a.notes)
        except (OSError, subprocess.CalledProcessError, tasks.PlanError) as exc:
            code, msg = 2, f"Not reviewed: {exc}"
        print(msg)
        return code
    if not a.tree or a.ask is not None or a.hold or a.reviewer:
        ap.error("closing needs --tree and cannot take --ask, --hold or --reviewer")
    if bool(a.draft) != bool(a.builder):
        ap.error("--draft and --builder must be given together")
    if a.draft and any(v is not None for v in (a.rest, a.skip, a.goal_ok)):
        ap.error("--draft cannot be combined with --rest, --skip or --goal-ok")
    code, msg = check(tasks.Root(str(twpaths.main())), a.id, a.tree, a.notes, a.rest, a.skip, goal_ok=a.goal_ok,
                      draft=a.draft, builder=a.builder,
                      on_asking=(lambda: write_json(a.result, state="asking")) if a.result else None)
    if a.result:
        write_json(a.result, code=code, message=msg)
    print(msg)
    return code


if __name__ == "__main__":
    sys.exit(main())
