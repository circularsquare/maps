"""Git worktree listings and board ownership."""
import os
import subprocess

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(cmd, cwd=None, timeout=8):
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        return p.stdout.rstrip() if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def parse_porcelain(text):
    """Parse `git worktree list --porcelain` output into a list of stanza dicts."""
    entries = []
    cur = {}
    for line in (text or "").splitlines() + [""]:
        if not line.strip():
            if cur.get("worktree"):
                entries.append(cur)
            cur = {}
        else:
            k, _, v = line.partition(" ")
            cur[k] = v
    return entries


def list_worktrees(path):
    return parse_porcelain(_run(["git", "-C", path, "worktree", "list", "--porcelain"]) or "")


def board_agents_by_tree(board):
    """Map lower-cased tree folder basename -> list of agent names currently on the board."""
    out = {}
    for a in (board or {}).get("agents") or []:
        t = a.get("tree")
        if not t:
            continue
        key = os.path.basename(str(t).rstrip("/\\")).lower()
        if key:
            out.setdefault(key, []).append(a.get("name", "?"))
    return out
