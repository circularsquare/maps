"""PreToolUse hook (T-3665): refuse Edit/Write to the shared bookkeeping docs inside an agent tree or through its links
to the main tree's shared folders (worker_allowlist.JUNCTIONS, T-5576), any Bash `git rm` that git_rm_guard.py does
not allow (T-5503), and a PowerShell command that rewrites a trainworld/ .md through Get-Content (ps_doc_rewrite). With --worker (claude_agent.py's workers, whose settings allow whole programs such as python and
node) it also refuses a Bash command that worker_allowlist.claude_refusal refuses (a program not on the list, a write
into a shared folder, an orchestrator job), and any call it can't read or check. The path checks are for writes: Read,
Grep and Glob pass them.

TASKS.md, DECISIONS.md, ARCHIVE.md and LINES.md are edited in the main tree only; an edit made under
maps/.tw-trees/<name>/trainworld/ lands as a rebase conflict (27 such edits on 2026-11-17/18). Reads the hook JSON on
stdin; exit 2 with the reason on stderr refuses the call. `python tree_guard.py --test <path>` prints the verdict.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:   # a worker's call is refused when the checks can't load (a landing rewriting them), as in main()
    import git_rm_guard  # noqa: E402
    import worker_allowlist  # noqa: E402
except Exception as e:
    if "--worker" not in sys.argv[1:]:
        raise
    sys.stderr.write(f"tree_guard.py could not load its checks ({type(e).__name__}: {e}); retry the call\n")
    sys.exit(2)

DOCS = ("TASKS.md", "DECISIONS.md", "ARCHIVE.md", "LINES.md")
READ_TOOLS = ("Read", "Grep", "Glob")
TREE = re.compile(r"^(.*?)[\\/]\.tw-trees[\\/]([^\\/]+)[\\/](trainworld[\\/](?:TASKS|DECISIONS|ARCHIVE|LINES)\.md)$", re.I)
LINK = re.compile(r"^.*?[\\/]\.tw-trees[\\/]([^\\/]+)[\\/](%s)(?:[\\/].*)?$"
                  % "|".join(re.escape(j).replace("/", r"[\\/]") for j in worker_allowlist.JUNCTIONS), re.I)


def verdict(path):
    """None when the path is fine, else the message."""
    path = os.path.normpath(path) if path else ""
    link = LINK.match(path)
    if link:
        return ("%s is in the main tree's shared %s, linked into agent tree %s and used by every tree: write inside your "
                "own tree, or in your scratch folder %s." % (path, link.group(2).replace("\\", "/"), link.group(1),
                                                             worker_allowlist.scratch_dir(link.group(1))))
    m = TREE.match(path)
    if not m:
        return None
    main = m.group(1).replace("\\", "/") + "/" + m.group(3).replace("\\", "/")
    return ("%s is edited in the main tree only, not in agent tree %s (a copy here conflicts when the tree lands). "
            "Edit %s instead, re-reading it first; for tasks use tools/tasks.py." % (m.group(3).split("/")[-1].split("\\")[-1], m.group(2), main))


# PowerShell 5.1 reads UTF-8 without a BOM as ANSI, so the round trip garbles every non-ASCII character
PS_REWRITE = re.compile(r"\bGet-Content\b.*?\|.*?\b(?:Set-Content|Out-File)\b([^|;\n]*)", re.I | re.S)


def ps_doc_rewrite(command, cwd):
    """The message refusing a Get-Content pipe into a .md under trainworld/, or None."""
    for m in PS_REWRITE.finditer(command or ""):
        for p in re.findall(r"[^\s\"',()]+\.md\b", m.group(1), re.I):
            if "/trainworld/" in "/" + os.path.normpath(os.path.join(cwd or "", p)).replace("\\", "/").lower():
                return "PowerShell 5.1's Get-Content/Set-Content garbles non-ASCII in %s: change it with the Edit tool." % p
    return None


def refusal(data, worker):
    """The message refusing this hook call, or None."""
    ti = data.get("tool_input") or {}
    # the path checks guard writes; a read of a bookkeeping doc or through a link is fine (P12 of the 12-07 sweep)
    path = "" if data.get("tool_name") in READ_TOOLS else ti.get("file_path") or ti.get("notebook_path") or ""
    if data.get("tool_name") == "PowerShell":   # the git rm rule is about Bash commands
        return ps_doc_rewrite(ti.get("command"), data.get("cwd"))
    msg = verdict(path) or git_rm_guard.verdict(ti.get("command"))
    if not msg and ti.get("command") and worker:
        import claude_agent   # only here: a heavier import, and the main session's hook never needs it
        msg = worker_allowlist.claude_refusal(ti["command"], claude_agent.worker_deny_rules(),
                                              worker_allowlist.tree_of(data.get("cwd") or os.getcwd()))
    return msg


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--test":
        print(verdict(sys.argv[2]) or "ok")
        return 0
    worker = "--worker" in sys.argv[1:]
    # A worker's settings allow whole programs and leave the rest to this hook, so for a worker a call it can't read or
    # an error in it refuses the call (Claude Code runs a command whose hook exits 1). The main session's hook lets it pass.
    try:
        msg = refusal(json.load(sys.stdin), worker)
    except Exception as e:
        if not worker:
            return 0
        msg = f"tree_guard.py could not check this call ({type(e).__name__}: {e}); retry it, or tell the orchestrator"
    if msg:
        sys.stderr.write(msg + "\n")
        return 2
    try:
        warn_at = float(os.environ.get("TW_WORKER_WARN_AT") or 0)
        dl = float(os.environ.get("TW_WORKER_DEADLINE") or 0)
        flag = os.environ.get("TW_WORKER_WARNED") or ""
        now_t = time.time()
        # Only before the limit: claude_agent's notes-only write-up reuses this hook and env.
        if warn_at and dl and flag and warn_at <= now_t < dl and not Path(flag).exists():
            import worker_clock
            Path(flag).write_text(f"{int(now_t)}\n", encoding="utf-8")
            task = os.environ.get("TW_WORKER_TASK") or ""
            note_path = f"trainworld/notes/{task}.md" if task else "trainworld/notes/T-xxxx.md"
            note = worker_clock.warning((dl - now_t) / 60, dl, note_path)
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": note}}))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
