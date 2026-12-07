"""PreToolUse hook (T-3665): refuse Edit/Write to the shared bookkeeping docs inside an agent tree or through its links
to the main tree's shared folders (worker_allowlist.JUNCTIONS, T-5576), and any Bash `git rm` that git_rm_guard.py does
not allow (T-5503). With --worker (claude_agent.py's workers) it also refuses a Bash command that
worker_allowlist.claude_refusal refuses: Claude's deny rules again in any case and without quotes, any "..", and a
figure diff writing outside the worker's tree (the hook's cwd) sim/target or scratch folder. The path checks are for
writes: Read, Grep and Glob pass them.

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
import git_rm_guard  # noqa: E402
import worker_allowlist  # noqa: E402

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


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--test":
        print(verdict(sys.argv[2]) or "ok")
        return 0
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0                                   # never block on a malformed call
    ti = data.get("tool_input") or {}
    # the path checks guard writes; a read of a bookkeeping doc or through a link is fine (P12 of the 12-07 sweep)
    path = "" if data.get("tool_name") in READ_TOOLS else ti.get("file_path") or ti.get("notebook_path") or ""
    msg = verdict(path) or git_rm_guard.verdict(ti.get("command"))
    if not msg and ti.get("command") and "--worker" in sys.argv[1:]:
        import claude_agent   # only here: a heavier import, and the main session's hook never needs it
        msg = worker_allowlist.claude_refusal(ti["command"], claude_agent.worker_deny_rules(),
                                              worker_allowlist.tree_of(data.get("cwd") or os.getcwd()))
    if msg:
        sys.stderr.write(msg + "\n")
        return 2
    try:
        dl = float(os.environ.get("TW_WORKER_DEADLINE") or 0)
        flag = os.environ.get("TW_WORKER_WARNED") or ""
        if dl and flag and time.time() >= dl - 600 and not Path(flag).exists():
            Path(flag).write_text(f"{int(time.time())}\n", encoding="utf-8")
            left_m = max(1, int(round((dl - time.time()) / 60)))
            note = (
                f"WRAP-UP WARNING: ~{left_m} min left before this worker's timeout. "
                "Stop starting new work, leave the tree compiling cleanly, write your exact state "
                "and remaining items to notes/T-xxxx.md, stop Vite/background commands, and write your final report now."
            )
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": note}}))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
