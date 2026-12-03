"""Start the next Gemini orchestrator in a fresh Antigravity conversation (cycles at ~500k tokens).

    venv\\Scripts\\python.exe trainworld/tools/ops/next_gemini_orch.py [project] [--model pro] [--title "..."] [--dry-run]

Calls the local Antigravity language server's `product.v1.ConversationService/CreateConversation`
endpoint over HTTP+JSON using ANTIGRAVITY_LS_ADDRESS, ANTIGRAVITY_CSRF_TOKEN, and (if set)
ANTIGRAVITY_PROJECT_ID (falling back to %TEMP%\\claude-orchestrator\\agy-ls.json when invoked
outside an Antigravity shell, e.g. by orch_watchdog.py under Task Scheduler).

Run it only after notes/handoff.md is current and `Previous:` is set to this session; the new
Antigravity conversation takes over Orchestrator:, reads handoff.md, and runs handoff.py status.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MAPS = Path(os.path.abspath(__file__)).parents[3]
DEFAULT_LS_STATE = Path(tempfile.gettempdir()) / "claude-orchestrator" / "agy-ls.json"


def ls_state_path() -> Path:
    override = os.environ.get("ANTIGRAVITY_LS_STATE", "").strip()
    return Path(override) if override else DEFAULT_LS_STATE


def load_ls_env(state_path: Path | None = None) -> tuple[str, str, str, bool]:
    """Return (ls_address, csrf_token, project_id, from_env). Falls back to cached agy-ls.json when env is unset."""
    ls_address = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf_token = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    project_id = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
    if ls_address and csrf_token:
        return ls_address, csrf_token, project_id, True
    p = state_path or ls_state_path()
    try:
        cached = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cached = {}
    if isinstance(cached, dict):
        ls_address = ls_address or str(cached.get("ls_address") or "").strip()
        csrf_token = csrf_token or str(cached.get("csrf_token") or "").strip()
        project_id = project_id or str(cached.get("project_id") or "").strip()
    return ls_address, csrf_token, project_id, False


def save_ls_env(ls_address: str, csrf_token: str, project_id: str, state_path: Path | None = None) -> None:
    """Cache the current Antigravity LS endpoint so the out-of-band watchdog can reach CreateConversation."""
    p = state_path or ls_state_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps({
                "ls_address": ls_address,
                "csrf_token": csrf_token,
                "project_id": project_id,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }),
            encoding="utf-8",
        )
        os.replace(tmp, p)
    except OSError:
        pass


def build_prompt(project: str) -> str:
    return (
        f"Take over `{project}` as the Gemini orchestrator in Antigravity.\n"
        f"1. Read `.agents/skills/orchestrate-trainworld/SKILL.md`, `CLAUDE.md`, "
        f"`{project}/CLAUDE.md`, `{project}/docs/orchestrator.md`, and `{project}/notes/handoff.md`.\n"
        f"2. Run `venv\\Scripts\\python.exe {project}/tools/handoff.py status`.\n"
        f"3. Claim `Orchestrator:` in `{project}/notes/handoff.md` with your Antigravity conversationId "
        f"and run `venv\\Scripts\\python.exe {project}/tools/tasks.py set --orchestrator \"<id> (gemini-orch)\"`.\n"
        f"4. Check whether `Previous:` is still finishing a mid-flight landing before landing/committing/rebuilding 8800, "
        f"adopt running agents from `reports.py` and `gemini_agent.py list`, and resume orchestration."
    )


def build_payload(project: str, model: str, title: str, project_id: str) -> dict:
    payload: dict = {
        "title": title,
        "tags": ["orchestrator", project],
        "prompt": [{"text": build_prompt(project)}],
    }
    if project_id:
        payload["projectId"] = project_id
    if model:
        payload["model"] = model
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Spawn a fresh Antigravity Gemini orchestrator conversation via ConversationService."
    )
    ap.add_argument("project", nargs="?", default="trainworld", help="Project name under maps/ (default: trainworld)")
    ap.add_argument(
        "--model",
        default="pro",
        help='Model alias ("pro", "flash", "flash_lite") or model ID; pass "" to omit and use server default (default: pro)',
    )
    ap.add_argument("--title", default="", help='Conversation title (default: "<project> orchestrator (<UTC stamp>)")')
    ap.add_argument("--dry-run", action="store_true", help="Print endpoint and JSON payload without calling the server")
    args = ap.parse_args(argv)

    handoff = MAPS / args.project / "notes" / "handoff.md"
    if not handoff.exists():
        print(f"error: no {args.project}/notes/handoff.md under {MAPS}", file=sys.stderr)
        return 1

    utc_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    title = args.title or f"{args.project} orchestrator ({utc_stamp})"

    ls_address, csrf_token, project_id, from_env = load_ls_env()

    host_display = ls_address if ls_address else "<ANTIGRAVITY_LS_ADDRESS unset>"
    url = f"http://{host_display}/product.v1.ConversationService/CreateConversation"
    payload = build_payload(args.project, args.model, title, project_id)

    if args.dry_run:
        print(f"POST {url}")
        print("Headers:")
        print("  Content-Type: application/json")
        print("  Connect-Protocol-Version: 1")
        print(f"  x-antigravity-csrf-token: {'<redacted>' if csrf_token else '<unset>'}")
        print("Payload:")
        print(json.dumps(payload, indent=2))
        return 0

    if not ls_address:
        print("error: ANTIGRAVITY_LS_ADDRESS is not set (must run inside an Antigravity shell or have cached agy-ls.json)", file=sys.stderr)
        return 1
    if not csrf_token:
        print("error: ANTIGRAVITY_CSRF_TOKEN is not set (must run inside an Antigravity shell or have cached agy-ls.json)", file=sys.stderr)
        return 1
    if from_env:
        save_ls_env(ls_address, csrf_token, project_id)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf_token,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        print(f"error: CreateConversation failed with HTTP {exc.code}: {body or exc.reason}", file=sys.stderr)
        if exc.code == 403 or "not allowed for HTTP" in body:
            print(
                "hint: localhost HTTP may be blocked by the terminal sandbox; rerun with BypassSandbox: true.",
                file=sys.stderr,
            )
        return 1
    except urllib.error.URLError as exc:
        print(f"error: could not reach Antigravity ConversationService at {url}: {exc.reason}", file=sys.stderr)
        print(
            "hint: localhost HTTP may be blocked by the terminal sandbox; rerun with BypassSandbox: true.",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(f"error: request to {url} failed: {exc}", file=sys.stderr)
        return 1

    try:
        parsed = json.loads(raw) if raw else {}
    except ValueError as exc:
        print(f"error: invalid JSON response from ConversationService: {exc}\n{raw}", file=sys.stderr)
        return 1

    conv = parsed.get("conversation") if isinstance(parsed, dict) else None
    if not isinstance(conv, dict):
        print(f"error: unexpected ConversationService response: {raw}", file=sys.stderr)
        return 1

    conv_id = conv.get("id") or "<unknown>"
    annotations = conv.get("annotations") or {}
    state = conv.get("state") or {}
    conv_title = annotations.get("title") or title
    run_state = state.get("runState") or ""
    summary = state.get("summary") or ""

    print(f"created conversation: {conv_id}")
    print(f"title: {conv_title}")
    if run_state:
        print(f"runState: {run_state}")
    if summary:
        print(f"summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
