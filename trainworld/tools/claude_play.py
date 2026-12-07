"""Run a sandboxed Claude Code playtest session over the local trainsworld MCP server.

    venv\\Scripts\\python.exe trainworld/tools/claude_play.py --account 2 --port 6115 "Open NYC, build a 3-station line, verify riders."
    venv\\Scripts\\python.exe trainworld/tools/claude_play.py --account 2 --url https://trainsworld.com/ --brief path/to/brief.md --out artifacts/trainworld/claude-play/nyc.md
    venv\\Scripts\\python.exe trainworld/tools/claude_play.py --account 2 --port 6115 --dry-run "Smoke playtest"
    venv\\Scripts\\python.exe trainworld/tools/claude_play.py --account 2 --resume <session-id> "Follow-up check..."

Invokes the official unmodified `claude` CLI in print mode (-p) with isolated worker settings
(`--setting-sources ""`, `--settings <worker-settings.json>`, `--mcp-config <mcp-config.json> --strict-mcp-config`,
`--allowedTools`, `--disallowedTools`) so playtesters NEVER inherit `.claude/settings.json` or user-level grants.
Points exclusively to `trainworld/mcp/server.mjs` and blocks Bash/PowerShell/Edit/Write/MultiEdit/NotebookEdit/
WebFetch/WebSearch/Agent plus all repo mutations and dangerous commands (with `aws/guard.py` and `ops/tree_guard.py`
PreToolUse hooks), so Claude can ONLY read repo files and play through the safe player-path MCP tools.
Outputs PASS/FAIL verdict lines compatible with `trainworld/tools/verdict.py`.
Logs go to `artifacts/trainworld/claude-play/`. Stdlib only (reuses helpers from `claude_audit.py` and `claude_agent.py`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
TW = HERE.parent
for _p in (str(HERE), str(TW.parent)):   # claude2.py: this checkout's copy
    if _p not in sys.path:
        sys.path.insert(0, _p)
import claude2  # noqa: E402
import claude_agent  # noqa: E402
import claude_audit  # noqa: E402
import twpaths  # noqa: E402


def logs_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "claude-play"


MCP_SERVER_NAME = "trainsworld-play"
MCP_SERVER = TW / "mcp" / "server.mjs"

_PLAY_BLANKET_DENIES = (
    "Bash",
    "Bash(*)",
    "PowerShell",
    "PowerShell(*)",
    "Edit",
    "Edit(*)",
    "Write",
    "Write(*)",
    "MultiEdit",
    "MultiEdit(*)",
    "NotebookEdit",
    "NotebookEdit(*)",
    "WebFetch",
    "WebSearch",
    "Agent",
)


def worker_allow_rules() -> list[str]:
    """Explicit allow rules for unattended Claude playtesters (read-only repo + trainsworld-play MCP only)."""
    return [*claude_audit.ALLOWED_TOOLS, f"mcp__{MCP_SERVER_NAME}__*"]


def worker_deny_rules() -> list[str]:
    """Explicit deny backstops for unattended Claude playtesters (blocks all shell/file mutations, allows trainsworld-play MCP)."""
    # Exclude bare "mcp__*" from claude_agent.worker_deny_rules() because deny overrides allow and would block
    # mcp__trainsworld-play__*; MCP isolation is enforced by --strict-mcp-config + enableAllProjectMcpServers=False.
    base = [r for r in claude_agent.worker_deny_rules() if r != "mcp__*"]
    out = list(_PLAY_BLANKET_DENIES)
    seen = set(out)
    for r in base:
        if r not in seen:
            out.append(r)
            seen.add(r)
    return out


def worker_hooks() -> dict:
    """Safety PreToolUse hooks only (aws/guard.py + ops/tree_guard.py); never inherits orchestrator hooks."""
    return claude_agent.worker_hooks()


ALLOWED_TOOLS = worker_allow_rules()
DISALLOWED_TOOLS = [
    *claude_audit.DISALLOWED_TOOLS,
    *(t for t in ("PowerShell", "MultiEdit") if t not in claude_audit.DISALLOWED_TOOLS),
]


def worker_settings() -> dict:
    """Isolated Claude Code settings for an unattended playtester (never inherits .claude/settings.json)."""
    return {
        "permissions": {
            "allow": list(ALLOWED_TOOLS),
            "deny": worker_deny_rules(),
        },
        "disableClaudeAiConnectors": True,
        "enableAllProjectMcpServers": False,
        "hooks": worker_hooks(),
    }

SYSTEM_PROMPT = (
    "You are an automated playtester for Anita's trainsworld game, invoked by the orchestrator. "
    "You may only read repository files (Read, Grep, Glob) and play the game through the "
    f"`{MCP_SERVER_NAME}` MCP tools (new_game, list_cities, camera, pick_tool, draw_track, "
    "place_station, construct, new_line, set_trains, clock, wait_days, wait_demand, read_panel, "
    "read_line, read_money, read_status, screenshot, close_game, etc.). "
    "Never attempt to run shell commands or edit files. "
    "Always call `close_game` when you finish so the headless browser and CPU core claim are released. "
    "Report exact steps taken, player-visible observations, and any bugs, regressions, or UX issues found. "
    "Include clear verdict lines containing the standalone word PASS or FAIL (one per tested area or one "
    "overall line at the end such as 'VERDICT: PASS' or 'VERDICT: FAIL — <one-line reason>') so "
    "verdict.py can parse them."
)


def resolve_game_url(url: str | None, port: int | None, ap: argparse.ArgumentParser) -> str | None:
    if url is not None and port is not None:
        ap.error("pass either --url or --port, not both")
    if port is not None:
        if not (1 <= port <= 65535):
            ap.error("--port must be between 1 and 65535")
        return f"http://localhost:{port}/"
    if url is not None:
        u = url.strip()
        if not re.match(r"^https?://", u, re.IGNORECASE):
            ap.error("--url must start with http:// or https://")
        return u
    return None


def build_mcp_config(
    node_bin: str,
    *,
    url: str | None = None,
    max_session_min: int | None = None,
    idle_min: int | None = None,
    max_rpm: int | None = None,
    cores: int | None = None,
    allow_saves: list[str] | None = None,
) -> dict:
    args = [str(MCP_SERVER)]
    if url:
        args += ["--url", url]
    if max_session_min is not None:
        args += ["--max-session-min", str(max_session_min)]
    if idle_min is not None:
        args += ["--idle-min", str(idle_min)]
    if max_rpm is not None:
        args += ["--max-rpm", str(max_rpm)]
    if cores is not None:
        args += ["--cores", str(cores)]
    for save_path in allow_saves or ():
        args += ["--allow-save", str(Path(save_path).resolve())]
    return {
        "mcpServers": {
            MCP_SERVER_NAME: {
                "command": node_bin,
                "args": args,
            }
        }
    }


def build_claude_cmd(
    claude_bin: str,
    mcp_cfg_path: Path,
    *,
    model: str,
    settings_path: Path | None = None,
    effort: str | None = None,
    resume: str | None = None,
) -> list[str]:
    # --setting-sources "" prevents inheriting .claude/settings.json, .claude/settings.local.json, and user settings.
    cmd = [
        claude_bin,
        "-p",
        "--model", model,
        "--setting-sources", "",
    ]
    if settings_path is not None:
        cmd += ["--settings", str(settings_path)]
    cmd += [
        "--mcp-config", str(mcp_cfg_path),
        "--strict-mcp-config",
        "--allowedTools", *ALLOWED_TOOLS,
        "--disallowedTools", *DISALLOWED_TOOLS,
        "--append-system-prompt", SYSTEM_PROMPT,
        "--output-format", "json",
    ]
    if effort:
        cmd += ["--effort", effort]
    if resume:
        cmd += ["--resume", resume]
    return cmd


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="Playtest prompt text (optional when --brief is given)")
    ap.add_argument("--brief", help="Path to a markdown/text playtest brief file")
    ap.add_argument("--url", help="Game URL for trainworld/mcp/server.mjs (default: server.mjs TW_MCP_URL / https://trainsworld.com/)")
    ap.add_argument("--port", type=int, help="Local dev Vite port shorthand for --url http://localhost:<port>/")
    ap.add_argument("--max-session-min", type=int, help="MCP server session lifetime cap in minutes (default: server.mjs 30)")
    ap.add_argument("--idle-min", type=int, help="MCP server idle auto-close in minutes (default: server.mjs 15)")
    ap.add_argument("--max-rpm", type=int, help="MCP server max tool calls per minute (default: server.mjs 60)")
    ap.add_argument("--cores", type=int, help="CPU cores for MCP server to claim from cores.py (default: server.mjs 3)")
    ap.add_argument("--allow-save", action="append", default=[], help="Allowlist a .save file for new_game({ save }) (repeatable)")
    ap.add_argument("--out", help="Write the playtest report to this file and print a short status summary")
    ap.add_argument("--resume", help="Continue a previous Claude session ID")
    ap.add_argument("--model", default="opus", help="Claude model alias or name (default: opus)")
    ap.add_argument("--effort", choices=("low", "medium", "high", "max"), help="Optional Claude effort level")
    ap.add_argument("--account", type=int, choices=(1, 2), default=1, help="Claude login account (1: ~/.claude, 2: ~/.claude-2)")
    ap.add_argument("--timeout", default="20m", type=claude_audit.parse_duration_seconds, help="Run timeout, e.g. 20m (default)")
    ap.add_argument("--cwd", help="Working directory (defaults to maps root)")
    ap.add_argument("--json", action="store_true", help="Print raw JSON result from claude CLI")
    ap.add_argument("--dry-run", action="store_true", help="Print command, MCP config, worker settings, and prompt without running claude")
    a = ap.parse_args()

    game_url = resolve_game_url(a.url, a.port, ap)

    parts = []
    if a.brief:
        parts.append(Path(a.brief).read_text(encoding="utf-8", errors="replace").strip())
    if a.prompt:
        parts.append(a.prompt.strip())
    if not parts:
        ap.error("provide a prompt or --brief")

    if not MCP_SERVER.is_file():
        raise SystemExit(f"MCP server not found: {MCP_SERVER}")

    claude_bin = claude_audit.find_claude("claude" if a.dry_run else None)
    node_bin = shutil.which("node") or shutil.which("node.exe") or ("node" if a.dry_run else None)
    if not node_bin:
        raise SystemExit("node not found on PATH")

    full_prompt = "\n\n".join(p for p in parts if p)
    cwd = Path(a.cwd) if a.cwd else twpaths.maps()
    logs = logs_dir()

    mcp_cfg = build_mcp_config(
        node_bin,
        url=game_url,
        max_session_min=a.max_session_min,
        idle_min=a.idle_min,
        max_rpm=a.max_rpm,
        cores=a.cores,
        allow_saves=a.allow_save,
    )
    mcp_cfg_json = json.dumps(mcp_cfg, indent=2) + "\n"
    settings_json = json.dumps(worker_settings(), indent=2) + "\n"
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    mcp_cfg_path = logs / f"mcp-config-{stamp}.json"
    settings_path = logs / f"worker-settings-{stamp}.json"
    cmd = build_claude_cmd(
        claude_bin,
        mcp_cfg_path,
        model=a.model,
        settings_path=settings_path,
        effort=a.effort,
        resume=a.resume,
    )

    if a.dry_run:
        print("CMD:", " ".join(cmd))
        print("CWD:", cwd)
        print("ACCOUNT:", a.account, f"({claude2.ACCOUNTS[a.account - 1]})")
        print("MCP_CONFIG:\n" + mcp_cfg_json.rstrip())
        print("WORKER_SETTINGS:\n" + settings_json.rstrip())
        print("PROMPT:\n" + full_prompt)
        return 0

    logs.mkdir(parents=True, exist_ok=True)
    claude_audit.write_utf8(mcp_cfg_path, mcp_cfg_json)
    claude_audit.write_utf8(settings_path, settings_json)

    log_path = logs / f"play-{stamp}.json"
    return claude_audit.run_claude_cli(
        cmd, full_prompt, cwd, a.account, a.timeout, log_path, "claude_play",
        out_path=a.out, as_json=a.json, cleanup_paths=(mcp_cfg_path, settings_path),
    )


if __name__ == "__main__":
    sys.exit(main())
