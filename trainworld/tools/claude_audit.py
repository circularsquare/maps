"""Run a read-only Claude Code adversarial review or audit from a Gemini orchestrator.

    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py "Adversarially review ..."
    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py --tree my-tree --out artifacts/trainworld/claude-reviews/my-tree.md
    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py --brief path/to/brief.md --diff path/to/diff.patch --out path/to/review.md
    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py --resume <session-id> "Follow-up question..."

Invokes the official unmodified `claude` CLI in print mode (-p) with strict read-only tools
(Read, Grep, Glob; Bash/Edit/Write/Web/Agent disallowed) and plan permission mode.
Outputs PASS/FAIL verdict lines compatible with `trainworld/tools/verdict.py`.
A stopped run resumes with `--resume` and the printed session id.
Logs go to `artifacts/trainworld/claude-reviews/`. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
TW = HERE.parent
MAPS = TW.parent
sys.path.insert(0, str(MAPS))
import claude2  # noqa: E402

LOGS = MAPS / "artifacts" / "trainworld" / "claude-reviews"
TREES = MAPS / ".tw-trees"

ALLOWED_TOOLS = ["Read", "Grep", "Glob"]
DISALLOWED_TOOLS = ["Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch", "Agent"]

# Pre-existing uncommitted world-run JSONs copied into new worktrees by agent-tree.mjs (restored on land).
KNOWN_DIRTY_GAME_JSON = (
    "trainworld/app/src/game/market-rows.json",
    "trainworld/app/src/game/registry.json",
    "trainworld/app/src/game/zone-aliases.json",
    "trainworld/app/src/game/zone-names.json",
)

SYSTEM_PROMPT = (
    "You are an adversarial code reviewer for Anita's trainworld repository, invoked by the Gemini orchestrator. "
    "You are strictly read-only: inspect files with Read, Grep, and Glob only; never attempt to edit files or run commands. "
    "Look aggressively for real bugs: save/load corruption, money/fare/upkeep math errors, cross-feature drift "
    "(ferries, one-way lines, fare zones, non-default settings like intercity off or 1 worker), race conditions, "
    "unhandled error paths, and edge cases. Ignore style nits. "
    "Ignore pre-existing uncommitted world-run copies of trainworld/app/src/game/"
    "{market-rows,registry,zone-aliases,zone-names}.json (agent-tree.mjs restores unedited copies on land) "
    "unless the diff shows intentional edits to them. "
    "Cite exact file paths and line numbers for every issue. "
    "Simplicity first (Anita 12-07): before listing gaps, ask whether this is the simplest model that would work. If a gap, repair step, backstop or extra stage exists only because something is derived (from geometry, ids or order) and fixed up after edits, where storing it once or a simpler model would make the problem disappear, say so and end with 'VERDICT: FAIL - redo simpler: <the simpler model>' instead of proposing a patch. If you are unsure whether the complexity is necessary, say 'on the edge' and why. "
    "Include clear verdict lines containing the standalone word PASS or FAIL (one per reviewed area or one overall line "
    "at the end such as 'VERDICT: PASS' or 'VERDICT: FAIL — <one-line reason>') so verdict.py can parse them."
)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def parse_duration_seconds(s: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smh]?)", s.strip())
    if not m:
        raise argparse.ArgumentTypeError("a duration like 20m, 1h or 900s")
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "": 60.0}[m.group(2)]
    return float(m.group(1)) * mult


def write_utf8(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copied_unedited_game_json(tree_path: Path) -> list[str]:
    """Return pre-existing uncommitted game JSON copies that were not edited in tree_path (matches agent-tree.mjs)."""
    try:
        r = subprocess.run(
            ["git", "-C", str(tree_path), "rev-parse", "--absolute-git-dir"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        if r.returncode == 0 and r.stdout.strip():
            rec_path = Path(r.stdout.strip()) / "tw-copied-game-json.json"
            if rec_path.is_file():
                record = json.loads(rec_path.read_text(encoding="utf-8", errors="replace"))
                if isinstance(record, dict):
                    out = []
                    for rel, expected in record.items():
                        rel_norm = str(rel).replace("\\", "/")
                        p = tree_path / rel_norm
                        if p.is_file() and _sha256(p) == expected:
                            out.append(rel_norm)
                    return sorted(out)
    except (OSError, json.JSONDecodeError):
        pass

    # Fallback when tw-copied-game-json.json is absent: match the 4 known pre-existing dirty files against main tree.
    out = []
    same_tree = tree_path.resolve() == MAPS.resolve()
    for rel in KNOWN_DIRTY_GAME_JSON:
        p = tree_path / rel
        main_p = MAPS / rel
        if not p.is_file() or not main_p.is_file():
            continue
        if same_tree or _sha256(p) == _sha256(main_p):
            out.append(rel)
    return sorted(out)


def filter_patch_file(diff_file: Path, excluded: set[str], out_dir: Path) -> tuple[Path, list[str]]:
    """Strip diff sections and status lines for excluded paths from a patch file; returns original path if unchanged."""
    if not excluded or not diff_file.is_file():
        return diff_file, []
    text = diff_file.read_text(encoding="utf-8", errors="replace")
    chunks = re.split(r"(?m)(?=^diff --git )", text)
    kept = []
    stripped: set[str] = set()

    preamble = chunks[0]
    if preamble:
        new_lines = []
        for line in preamble.splitlines(keepends=True):
            m = re.match(r"^[ MADRCU?!]{2}\s+(.+?)\r?\n?$", line)
            if m:
                rel = m.group(1).strip().strip('"').replace("\\", "/")
                if rel in excluded:
                    stripped.add(rel)
                    continue
            new_lines.append(line)
        kept.append("".join(new_lines))

    for chunk in chunks[1:]:
        first = chunk.splitlines()[0] if chunk else ""
        m = re.match(r"^diff --git a/(.+?) b/(.+)$", first)
        if m:
            a_path = m.group(1).strip().strip('"').replace("\\", "/")
            b_path = m.group(2).strip().strip('"').replace("\\", "/")
            if a_path in excluded or b_path in excluded:
                stripped.add(b_path if b_path in excluded else a_path)
                continue
        kept.append(chunk)

    if not stripped:
        return diff_file, []

    out_dir.mkdir(parents=True, exist_ok=True)
    filtered_path = out_dir / f"filtered-{diff_file.name}"
    note = f"# Excluded unedited main-tree game JSON copies (restored by agent-tree.mjs on land): {', '.join(sorted(stripped))}\n"
    write_utf8(filtered_path, note + "".join(kept))
    return filtered_path, sorted(stripped)


def dump_tree_diff(tree_name: str, out_dir: Path) -> tuple[Path, list[str]]:
    tree_path = TREES / tree_name
    if not tree_path.is_dir():
        raise SystemExit(f"worktree not found: {tree_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded = copied_unedited_game_json(tree_path)
    pathspec = ["--", ".", *(f":(exclude){p}" for p in excluded)] if excluded else []
    diff_path = out_dir / f"diff-{tree_name}-{time.strftime('%Y%m%d-%H%M%S')}.patch"
    diff = subprocess.run(
        ["git", "-C", str(tree_path), "diff", "HEAD", *pathspec],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    status = subprocess.run(
        ["git", "-C", str(tree_path), "status", "--short", *pathspec],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    excl_line = (
        f"# Excluded unedited main-tree game JSON copies (restored by agent-tree.mjs on land): {', '.join(excluded)}\n"
        if excluded else ""
    )
    body = (
        f"# Worktree: {tree_path}\n"
        f"{excl_line}"
        f"# git status --short:\n{status.stdout}\n"
        f"# git diff HEAD:\n{diff.stdout}"
    )
    write_utf8(diff_path, body)
    return diff_path, excluded


def clean_env(account: int) -> dict:
    env = {
        k: v for k, v in os.environ.items()
        if not (k.upper().startswith("CLAUDE") or k.upper() == "AI_AGENT")
    }
    if account == 2:
        env["CLAUDE_CONFIG_DIR"] = claude2.ACCOUNTS[1]
    # Her ~/.bashrc does `cd ~` unless TERM_PROGRAM is vscode; when Claude Code's shell snapshot is cut short
    # under load, every worker command then starts in the home folder instead of the tree (12-07).
    env["TERM_PROGRAM"] = "vscode"
    return env


def find_claude(fallback: str | None = None) -> str:
    bin_path = shutil.which("claude") or shutil.which("claude.exe") or fallback
    if not bin_path:
        raise SystemExit("claude CLI not found on PATH")
    return bin_path


def run_claude_cli(
    cmd: list[str],
    full_prompt: str,
    cwd: Path,
    account: int,
    timeout: float,
    log_path: Path,
    label: str,
    *,
    out_path: str | None = None,
    as_json: bool = False,
    cleanup_paths: tuple[Path, ...] = (),
) -> int:
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            cwd=str(cwd),
            env=clean_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"{label} timed out after {timeout:.0f}s\n")
        return 124
    finally:
        for tmp_path in cleanup_paths:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    elapsed = time.time() - t0
    write_utf8(log_path, proc.stdout or proc.stderr)

    if proc.returncode != 0:
        sys.stderr.write(f"claude exited {proc.returncode} ({elapsed:.1f}s); log: {log_path}\n")
        if proc.stderr.strip():
            sys.stderr.write(proc.stderr.strip()[-1000:] + "\n")
        return proc.returncode

    session_id = ""
    cost = None
    text = proc.stdout
    try:
        payload = json.loads(proc.stdout)
        session_id = payload.get("session_id") or ""
        cost = payload.get("total_cost_usd")
        text = payload.get("result") or ""
    except json.JSONDecodeError:
        pass

    meta = f"session {session_id or 'unknown'}, {elapsed:.1f}s"
    if cost is not None:
        meta += f", ${cost:.4f}"
    meta += f", log {log_path}"
    sys.stderr.write(meta + "\n")

    if not text.strip():
        sys.stderr.write("claude returned an empty result\n")
        return 1

    if as_json:
        print(proc.stdout)
    elif out_path:
        dest = Path(out_path)
        write_utf8(dest, text.rstrip() + "\n")
        verdicts = [line for line in text.splitlines() if re.search(r"\b(PASS|FAIL)\b", line)]
        print(f"wrote {dest} ({len(text.splitlines())} lines; {len(verdicts)} verdict lines)")
        for v in verdicts:
            print("  " + v)
    else:
        print(text.rstrip())

    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="Review prompt text (optional when --brief or --tree is given)")
    ap.add_argument("--brief", help="Path to a markdown/text review brief file")
    ap.add_argument("--diff", help="Path to a diff/patch file for Claude to inspect")
    ap.add_argument("--tree", help="Worktree name under .tw-trees/ to snapshot `git diff HEAD` from")
    ap.add_argument("--out", help="Write the review text to this file and print a short status summary")
    ap.add_argument("--resume", help="Continue a previous Claude session ID")
    ap.add_argument("--model", default="opus", help="Claude model alias or name (default: opus)")
    ap.add_argument("--effort", choices=("low", "medium", "high", "max"), help="Optional Claude effort level")
    ap.add_argument("--account", type=int, choices=(1, 2), default=1, help="Claude login account (1: ~/.claude, 2: ~/.claude-2)")
    ap.add_argument("--timeout", default="20m", type=parse_duration_seconds, help="Run timeout, e.g. 20m (default)")
    ap.add_argument("--cwd", help="Working directory (defaults to maps root, or .tw-trees/<tree> when --tree is set)")
    ap.add_argument("--json", action="store_true", help="Print raw JSON result from claude CLI")
    ap.add_argument("--dry-run", action="store_true", help="Print command and prompt info without running claude")
    a = ap.parse_args()

    claude_bin = find_claude()

    LOGS.mkdir(parents=True, exist_ok=True)

    parts = []
    if a.brief:
        parts.append(Path(a.brief).read_text(encoding="utf-8", errors="replace").strip())

    diff_file = Path(a.diff) if a.diff else None
    excluded: list[str] = []
    if a.tree:
        diff_file, excluded = dump_tree_diff(a.tree, LOGS)
        parts.append(f"Review the changes in worktree `{TREES / a.tree}`. The full diff is saved at `{diff_file}`.")
    elif diff_file:
        base_dir = Path(a.cwd) if a.cwd else MAPS
        diff_file, excluded = filter_patch_file(diff_file, set(copied_unedited_game_json(base_dir)), LOGS)
        parts.append(f"The diff to review is at `{diff_file}`.")
    if excluded:
        parts.append(
            f"Note: unedited main-tree copies of {', '.join(excluded)} were excluded from the diff "
            "(agent-tree.mjs restores them on land); do not flag them."
        )

    if a.prompt:
        parts.append(a.prompt.strip())
    elif not parts:
        ap.error("provide a prompt, --brief, --diff, or --tree")
    elif not a.brief:
        parts.append(
            "Adversarially review this diff against the surrounding codebase. "
            "Check for regressions, edge cases, save/money bugs, and missing wiring. "
            "End with explicit PASS or FAIL verdict lines."
        )

    full_prompt = "\n\n".join(p for p in parts if p)
    cwd = Path(a.cwd) if a.cwd else (TREES / a.tree if a.tree else MAPS)

    cmd = [
        claude_bin,
        "-p",
        "--model", a.model,
        "--permission-mode", "plan",
        "--allowedTools", *ALLOWED_TOOLS,
        "--disallowedTools", *DISALLOWED_TOOLS,
        "--append-system-prompt", SYSTEM_PROMPT,
        "--output-format", "json",
    ]
    if a.effort:
        cmd += ["--effort", a.effort]
    session_id: str | None = None
    if a.resume:
        cmd += ["--resume", a.resume]
    else:
        session_id = str(uuid.uuid4())
        cmd += ["--session-id", session_id]

    if a.dry_run:
        print("CMD:", " ".join(cmd))
        print("CWD:", cwd)
        print("ACCOUNT:", a.account, f"({claude2.ACCOUNTS[a.account - 1]})")
        print("PROMPT:\n" + full_prompt)
        return 0

    if session_id:
        sys.stderr.write(
            f"session {session_id} (resume with claude_audit.py --resume {session_id} and a follow-up prompt)\n"
        )
        sys.stderr.flush()

    log_path = LOGS / f"review-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.json"
    return run_claude_cli(
        cmd, full_prompt, cwd, a.account, a.timeout, log_path, "claude_audit",
        out_path=a.out, as_json=a.json,
    )


if __name__ == "__main__":
    sys.exit(main())
