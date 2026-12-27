"""Stale unowned .tw-trees/ folders and prunable ghost git worktree entries (T-5283).

Shared by tools/ops/check_resources.py (daily STALE row) and tools/handoff.py status.
Read-only: never modifies or prunes worktrees.
"""
import json
import os
import re
import subprocess
import time

STALE_HOURS = 24
ALWAYS_SKIP = frozenset({"_build"})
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


def main_tree(start_path):
    """Resolve the main maps checkout from start_path (works from inside .tw-trees/<name> too)."""
    entries = list_worktrees(start_path)
    if entries:
        return entries[0]["worktree"]
    p = os.path.abspath(start_path)
    if os.path.basename(os.path.dirname(p)) == ".tw-trees":
        return os.path.dirname(os.path.dirname(p))
    return p


def parse_trees_kept(text):
    """Extract folder names from `Keep trees:` / `Trees kept:` line(s) in notes/handoff.md."""
    kept = set()
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:Trees kept|Keep trees)(?:\*\*)?\s*:\s*(.+)$", line, re.I)
        if not m:
            continue
        # Stop at the end of the kept-trees sentence so later sentences on the same line are ignored.
        clause = re.split(r"\.(?:\s|$)", m.group(1), maxsplit=1)[0]
        clause = re.sub(r"\([^)]*\)", "", clause)
        for part in re.split(r"[,;]|\s+and\s+", clause):
            tok = part.strip().strip("`'\"").strip()
            if not tok or tok.lower() in ("none", "-"):
                continue
            name = tok.split()[0].strip("`'\"").rstrip(".:;")
            if name and name.lower() not in ("none", "-"):
                kept.add(name)
    return kept


def kept_trees(live_root):
    try:
        with open(os.path.join(live_root, "notes", "handoff.md"), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        text = ""
    return set(ALWAYS_SKIP) | parse_trees_kept(text)


def load_board(live_root):
    try:
        with open(os.path.join(live_root, "notes", "board-live.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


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


def last_touched(path, is_git_worktree=True):
    """Most recent modification or commit epoch for a .tw-trees/<name> directory (0.0 if unreadable)."""
    newest = 0.0
    try:
        newest = max(newest, os.path.getmtime(path))
    except OSError:
        pass
    if is_git_worktree:
        try:
            newest = max(newest, os.path.getmtime(os.path.join(path, ".git")))
        except OSError:
            pass
        ct = _run(["git", "-C", path, "log", "-1", "--format=%ct"])
        if ct:
            try:
                newest = max(newest, float(ct))
            except ValueError:
                pass
        st = _run(["git", "-C", path, "status", "--porcelain"]) or ""
        for d in st.splitlines():
            if not d.strip():
                continue
            rel = d[3:].split(" -> ")[-1].strip('"')
            try:
                newest = max(newest, os.path.getmtime(os.path.join(path, rel)))
            except OSError:
                pass
    else:
        # Shallow scan only so we never traverse junctions (node_modules, data).
        try:
            with os.scandir(path) as it:
                for entry in it:
                    try:
                        newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
                    except OSError:
                        pass
        except OSError:
            pass
    return newest


def fmt_age(secs):
    secs = max(0, int(secs))
    if secs < 90:
        return f"{secs}s"
    if secs < 5400:
        return f"{secs // 60} min"
    if secs < 172800:
        return f"{secs / 3600:.1f} h"
    return f"{secs // 86400} d"


def scan(root_path, *, board=None, kept=None, now=None, stale_hours=STALE_HOURS, worktree_entries=None):
    """Find stale unowned .tw-trees/ folders (>stale_hours untouched) and prunable ghost worktrees."""
    now = time.time() if now is None else now
    if worktree_entries is None:
        main = main_tree(root_path)
        entries = list_worktrees(main)
    else:
        main = os.path.abspath(root_path)
        entries = list(worktree_entries)
    live_root = os.path.join(main, "trainworld")
    if board is None:
        board = load_board(live_root)
    skip = set(ALWAYS_SKIP) | (set(kept) if kept is not None else kept_trees(live_root))
    skip_lower = {s.lower() for s in skip}
    owned = board_agents_by_tree(board)

    prunable = []
    registered_tw = {}
    for e in entries:
        p = e["worktree"]
        name = os.path.basename(p.rstrip("/\\"))
        branch = e.get("branch", "(detached)").replace("refs/heads/", "")
        if "prunable" in e:
            prunable.append({"name": name, "path": p, "branch": branch, "reason": e.get("prunable", "")})
        elif "/.tw-trees/" in p.replace("\\", "/"):
            registered_tw[name.lower()] = e

    prunable_tw_lower = {p["name"].lower() for p in prunable if "/.tw-trees/" in p["path"].replace("\\", "/")}
    tw_dir = os.path.join(main, ".tw-trees")
    stale = []
    total_tw_dirs = 0
    cutoff = stale_hours * 3600

    if os.path.isdir(tw_dir):
        try:
            with os.scandir(tw_dir) as it:
                dir_entries = sorted(it, key=lambda x: x.name.lower())
        except OSError:
            dir_entries = []
        for de in dir_entries:
            try:
                if not de.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            low = de.name.lower()
            if low in ALWAYS_SKIP:
                continue
            total_tw_dirs += 1
            if low in skip_lower or low in owned or low in prunable_tw_lower:
                continue
            reg = low in registered_tw
            ts = last_touched(de.path, is_git_worktree=reg)
            age_s = max(0.0, now - ts) if ts else 0.0
            if ts and age_s > cutoff:
                stale.append({"name": de.name, "path": de.path, "age_s": age_s, "last_touched": ts, "registered": reg})

    return {
        "main": main,
        "entries": entries,
        "prunable": prunable,
        "stale": stale,
        "stale_names": {s["name"].lower() for s in stale},
        "total_tw_dirs": total_tw_dirs,
        "flagged_count": len(stale) + len(prunable),
    }


def _short_list(items, max_items):
    if len(items) <= max_items:
        return ", ".join(items)
    return ", ".join(items[:max_items]) + f", +{len(items) - max_items} more"


def format_note(report, stale_hours=STALE_HOURS, max_items=6):
    """Concise one-line note for check_resources.py."""
    if report["flagged_count"] == 0:
        return f"{report['total_tw_dirs']} under .tw-trees; none stale (>{stale_hours}h unowned) or prunable"
    parts = []
    stale = report["stale"]
    if stale:
        items = [f"{s['name']} ({fmt_age(s['age_s'])})" for s in stale]
        parts.append(f"stale >{stale_hours}h unowned ({len(stale)}): {_short_list(items, max_items)}")
    prunable = report["prunable"]
    if prunable:
        items = [p["name"] for p in prunable]
        parts.append(f"prunable ghosts ({len(prunable)}): {_short_list(items, max_items)} (git worktree prune)")
    return "; ".join(parts)
