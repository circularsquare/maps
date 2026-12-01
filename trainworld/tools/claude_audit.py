"""Run a read-only Claude Code adversarial review or audit from a Gemini orchestrator.

    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py "Adversarially review ..."
    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py --tree my-tree --out artifacts/trainworld/claude-reviews/my-tree.md
    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py --brief path/to/brief.md --diff path/to/diff.patch --out path/to/review.md
    venv\\Scripts\\python.exe trainworld/tools/claude_audit.py --resume <session-id> "Follow-up question..."

Invokes the official unmodified `claude` CLI in print mode (-p) with strict read-only tools
(Read, Grep, Glob; Bash/Edit/Write/Web/Agent disallowed) and plan permission mode.
Outputs PASS/FAIL verdict lines compatible with `trainworld/tools/verdict.py`.
Logs go to `artifacts/trainworld/claude-reviews/`. Stdlib only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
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

SYSTEM_PROMPT = (
    "You are an adversarial code reviewer for Anita's trainworld repository, invoked by the Gemini orchestrator. "
    "You are strictly read-only: inspect files with Read, Grep, and Glob only; never attempt to edit files or run commands. "
    "Look aggressively for real bugs: save/load corruption, money/fare/upkeep math errors, cross-feature drift "
    "(ferries, one-way lines, fare zones, non-default settings like intercity off or 1 worker), race conditions, "
    "unhandled error paths, and edge cases. Ignore style nits. "
    "Cite exact file paths and line numbers for every issue. "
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


def dump_tree_diff(tree_name: str, out_dir: Path) -> Path:
    tree_path = TREES / tree_name
    if not tree_path.is_dir():
        raise SystemExit(f"worktree not found: {tree_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    diff_path = out_dir / f"diff-{tree_name}-{time.strftime('%Y%m%d-%H%M%S')}.patch"
    diff = subprocess.run(
        ["git", "-C", str(tree_path), "diff", "HEAD"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    status = subprocess.run(
        ["git", "-C", str(tree_path), "status", "--short"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    body = (
        f"# Worktree: {tree_path}\n"
        f"# git status --short:\n{status.stdout}\n"
        f"# git diff HEAD:\n{diff.stdout}"
    )
    write_utf8(diff_path, body)
    return diff_path


def clean_env(account: int) -> dict:
    env = {
        k: v for k, v in os.environ.items()
        if not (k.upper().startswith("CLAUDE") or k.upper() == "AI_AGENT")
    }
    if account == 2:
        env["CLAUDE_CONFIG_DIR"] = claude2.ACCOUNTS[1]
    return env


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

    claude_bin = shutil.which("claude") or shutil.which("claude.exe")
    if not claude_bin:
        raise SystemExit("claude CLI not found on PATH")

    LOGS.mkdir(parents=True, exist_ok=True)

    parts = []
    if a.brief:
        parts.append(Path(a.brief).read_text(encoding="utf-8", errors="replace").strip())

    diff_file = Path(a.diff) if a.diff else None
    if a.tree:
        diff_file = dump_tree_diff(a.tree, LOGS)
        parts.append(f"Review the changes in worktree `{TREES / a.tree}`. The full diff is saved at `{diff_file}`.")
    elif diff_file:
        parts.append(f"The diff to review is at `{diff_file}`.")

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
    if a.resume:
        cmd += ["--resume", a.resume]

    if a.dry_run:
        print("CMD:", " ".join(cmd))
        print("CWD:", cwd)
        print("ACCOUNT:", a.account, f"({claude2.ACCOUNTS[a.account - 1]})")
        print("PROMPT:\n" + full_prompt)
        return 0

    t0 = time.time()
    log_path = LOGS / f"review-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.json"
    try:
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            cwd=str(cwd),
            env=clean_env(a.account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=a.timeout,
            creationflags=CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"claude_audit timed out after {a.timeout:.0f}s\n")
        return 124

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

    if a.json:
        print(proc.stdout)
    elif a.out:
        out_path = Path(a.out)
        write_utf8(out_path, text.rstrip() + "\n")
        verdicts = [l for l in text.splitlines() if re.search(r"\b(PASS|FAIL)\b", l)]
        print(f"wrote {out_path} ({len(text.splitlines())} lines; {len(verdicts)} verdict lines)")
        for v in verdicts:
            print("  " + v)
    else:
        print(text.rstrip())

    return 0


if __name__ == "__main__":
    sys.exit(main())
