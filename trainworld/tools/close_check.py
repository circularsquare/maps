"""The close check before a task is archived as done (T-5851): an outside read-only reviewer reads the task's goal, its
newest worker report, its notes and the tree's diff, and answers "done" or "not done: <missing item>".

    venv\\Scripts\\python.exe trainworld/tools/close_check.py T-1 --tree <tree dir> [--notes notes/T-1.md] [--rest T-9]
    venv\\Scripts\\python.exe trainworld/tools/close_check.py T-1 --tree <tree dir> --skip "<why>"

agent-tree.mjs finish runs it per --task before landing (also in a dry run). It writes the tree's diff against its merge
base with master (game json left out) to artifacts/trainworld/gemini/close-<tree>-<id>.patch and the brief beside it,
asks Neon (gemini_audit.py) and, when Neon fails or its quota is out, Claude Opus (claude_audit.py) once; the answer is
in artifacts/trainworld/review/close-check-<id>-<date>.md. Exit 0: the last line printed is the sentence for tasks.py
done --close-check. Exit 1 refuses: the answer is "not done" and --rest names no open task holding the rest, or both
reviewers failed (then --skip "<why>" lands it, the reason in the archive line).
"""
import argparse
import os
import re
import subprocess
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tasks  # noqa: E402
import twpaths  # noqa: E402

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ANSWER = re.compile(r"^(done|not done: .+)$")
TIMEOUT = "10m"


def git(tree, *args):
    return subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          creationflags=CREATE_NO_WINDOW, check=True).stdout


def write_patch(tree, path):
    """The tree's changes under trainworld/ against its merge base with master, committed or not (game json left out:
    new copies them from the main tree); returns the untracked files, which a diff doesn't show."""
    spec = ["--", "trainworld", ":(exclude,glob)trainworld/app/src/game/*.json"]
    base = git(tree, "merge-base", "master", "HEAD").strip()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(git(tree, "diff", base, *spec))
    return git(tree, "ls-files", "--others", "--exclude-standard", *spec).split()


def task_lines(r, tid):
    """The task's head line and Goal from TASKS.md."""
    lines = tasks.read(r.tasks)[0].split("\n")
    hits = tasks.find_head(lines, tid)
    if not hits:
        return [f"{tid} (not in TASKS.md)"]
    block = lines[hits[0]:tasks.block_end(lines, hits[0])]
    return [block[0]] + [ln.strip() for ln in block[1:] if ln.strip().startswith("- Goal:")]


def write_brief(r, tid, tree, notes, patch, untracked, path):
    _, report = tasks.newest_report(r, tid)
    names = {f"notes/{tid}.md"} | ({notes.replace(os.sep, "/")} if notes else set())
    note_files = [os.path.normpath(os.path.join(root, n)) for n in sorted(names) for root in (os.path.join(tree, "trainworld"), r.root)
                  if os.path.exists(os.path.join(root, n))]
    text = "\n".join([
        f"Close check for {tid}: is this task done as its goal says, on the evidence below? Read-only; change nothing.",
        "", "The task in TASKS.md:", *(f"    {ln}" for ln in task_lines(r, tid)), "",
        f"Newest worker report: {os.path.join(r.root, report) if report else 'none'}",
        f"Notes: {', '.join(note_files) or 'none'}",
        f"The landing's diff (the worktree {tree} against its merge base with master): {patch}",
        *([f"New files not in the diff (read them in the tree): {', '.join(untracked)}"] if untracked else []), "",
        "Check the goal item by item against the diff and the files it touches; the report's claims count only where "
        "the diff or the files bear them out. Keep the answer short: a few lines of evidence, then the closing line.",
        "The last line of your answer, before any end marker, must be exactly one of:",
        "done",
        "not done: <the first missing item, in one line>",
        "and nothing else (no VERDICT line, no markdown) on it.", ""])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def answer_of(path):
    """The reply's last line when it is an answer ("done" or "not done: ..."), else None."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in (re.sub(r"[*`]", "", s).strip() for s in f.read().split("\n")) if ln]
    except OSError:
        return None
    m = ANSWER.match(lines[-1]) if lines else None
    return m.group(1) if m else None


def run_tool(script, args):
    """Runs a reviewer script; None when it exited 0, else why it failed."""
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, script), *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
    except OSError as e:
        return str(e)
    return None if p.returncode == 0 else f"exit {p.returncode}: {(p.stderr or p.stdout).strip()[-300:]}"


def neon(brief, patch, out):
    return run_tool("gemini_audit.py", ["--brief", brief, "--out", out, "--cwd", str(twpaths.maps()), "--timeout", TIMEOUT])


def opus(brief, patch, out):
    return run_tool("claude_audit.py", ["--model", "opus", "--brief", brief, "--diff", patch, "--out", out, "--timeout", TIMEOUT])


REVIEWERS = [("Neon", neon), ("Claude Opus", opus)]


def check(r, tid, tree, notes=None, rest=None, skip=None, reviewers=None, maps=None, today=None):
    """(exit code, message): 0 with the archive line's sentence, 1 with the refusal."""
    if skip:
        return 0, f"Close check skipped: {skip.strip().rstrip('.')}."
    maps = maps or str(twpaths.maps())
    name = os.path.basename(os.path.normpath(tree))
    gem = os.path.join(maps, "artifacts", "trainworld", "gemini")
    os.makedirs(gem, exist_ok=True)
    patch = os.path.join(gem, f"close-{name}-{tid}.patch")
    brief = os.path.join(gem, f"close-{name}-{tid}-brief.md")
    write_brief(r, tid, tree, notes, patch, write_patch(tree, patch), brief)
    stem = os.path.join(maps, "artifacts", "trainworld", "review", f"close-check-{tid}-{(today or date.today()).isoformat()}")
    failed = []
    for who, run in reviewers or REVIEWERS:
        out = f"{stem}{'-' + who.split()[-1].lower() if failed else ''}.md"
        why = run(brief, patch, out)
        ans = None if why else answer_of(out)
        if ans is None:
            failed.append(f"{who}: {why or f'no done / not done line at the end of {out}'}")
            continue
        by = who if not failed else f"{who}, Neon failed"
        if ans == "done":
            return 0, f"Close check ({by}): done."
        if rest:
            return 0, f"Close check ({by}): {ans.rstrip('.')}."
        return 1, (f"{tid}: the close check ({by}) says {ans} ({out}). Land with --left {tid} \"<what is left>\" to keep it "
                   f"open, or file the rest and pass --rest T-y.")
    return 1, (f"{tid}: the close check failed ({'; '.join(failed)}). Run finish again, or pass --no-close-check \"<why>\" "
               f"(the reason goes in the archive line).")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--tree", required=True, help="the worktree folder whose landing is checked")
    ap.add_argument("--notes")
    ap.add_argument("--rest", help="open tasks holding the rest: a \"not done\" answer passes")
    ap.add_argument("--skip", help="no check; the reason goes in the archive line")
    a = ap.parse_args(argv)
    code, msg = check(tasks.Root(str(twpaths.main())), a.id, a.tree, a.notes, a.rest, a.skip)
    print(msg)
    return code


if __name__ == "__main__":
    sys.exit(main())
