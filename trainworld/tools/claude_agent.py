"""Run a Claude Code (Opus/Sonnet) dev agent on a brief in its own worktree, mirroring gemini_agent.py (T-5236).

    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py run <name> --brief <file> [--task T-1234]
        [--tree <tree>] [--new-tree] [--model opus|sonnet] [--account 1|2] [--effort low|medium|high]
        [--game <city|file.save>] [--timeout 90] [--dry-run]
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py start <name> --brief <file> ...
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py list
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py stop <name>

Invokes `claude -p` inside maps/.tw-trees/<tree> with isolated worker settings (`--setting-sources ""`,
`--settings <run_dir>/worker-settings.json`, `--mcp-config <run_dir>/mcp-empty.json --strict-mcp-config`,
`--allowedTools`, `--disallowedTools`) so workers NEVER inherit `.claude/settings.json` or user-level grants.
Mirrors `gemini_agent.py` / `agy_session.backstop_rules()` (read-only git, typecheck, `agent_cargo.py test [filter]|wasm|check|tested`,
`changelog.py add|list|reword`, safe `trainworld/checks/*.mjs`; denies git mutations, aws/boto, raw cargo, ops/aws scripts,
port 8800, agent-tree, smoke, MCP, and protected docs, with `aws/guard.py` and `ops/tree_guard.py` PreToolUse hooks) with
`--permission-mode acceptEdits` (never `--dangerously-skip-permissions`). Reuses `claude_audit.clean_env` (--account 2
default -> ~/.claude-2) and `gemini_agent` game hosting (--game starts Vite + play.mjs outside claude and stops
them in finally). Saves state and logs under `artifacts/trainworld/claude/agents/` and posts the final reply via
`reports.py add` (kind "claude"). Stdlib only.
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
sys.path.insert(0, str(HERE))
import claude_audit  # noqa: E402
import gemini_agent  # noqa: E402
import reports  # noqa: E402
import win_pin  # noqa: E402

TW = HERE.parent
MAPS = Path(os.environ.get("TW_MAPS_ROOT") or TW.parent)
TREES = MAPS / ".tw-trees"
RUNS = MAPS / "artifacts" / "trainworld" / "claude" / "agents"
PY = MAPS / "venv" / "Scripts" / "python.exe"
MARK = "END OF REPORT"

_PY_PREFIXES = (
    "python",
    "python3",
    "py",
    "venv/Scripts/python.exe",
    r"venv\Scripts\python.exe",
    f"{MAPS.as_posix()}/venv/Scripts/python.exe",
    f"'{MAPS.as_posix()}/venv/Scripts/python.exe'",
)

_GIT_READ_SUBCOMMANDS = ("status", "diff", "log", "show", "blame", "ls-files", "grep")

_GIT_DENY_SUBCOMMANDS = (
    "commit", "push", "pull", "fetch", "merge", "rebase", "reset", "stash",
    "checkout", "switch", "restore", "clean", "worktree", "cherry-pick", "revert",
    "am", "apply", "gc", "prune", "update-ref", "config", "remote", "submodule",
    "filter-branch", "add",
)

_PROTECTED_DIRS = {".git", ".agents", ".claude"}


def _claude_abs_path(path_str):
    p = str(path_str).replace("\\", "/")
    if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
        return "//" + p[0].lower() + p[2:]
    return p


def worker_allow_rules():
    """Explicit allow rules for unattended Claude dev workers (mirrors gemini_agent.py)."""
    allow = [
        "Read",
        "Grep",
        "Glob",
        *[f"Bash(git {sub}:*)" for sub in _GIT_READ_SUBCOMMANDS],
        "Bash(npm run check --prefix trainworld/app)",
        "Bash(npm run check:*)",
        "Bash(npm run check)",
        "Bash(npm --prefix trainworld/app run check)",
        "Bash(npm --prefix trainworld/app run check:*)",
        "Bash(npx --prefix trainworld/app tsc --noEmit)",
        "Bash(npx --prefix trainworld/app tsc --noEmit:*)",
        "Bash(npx tsc --noEmit)",
        "Bash(npx tsc --noEmit:*)",
        "Bash(node --test trainworld/checks/*)",
        "Bash(node --test trainworld/checks/*.test.mjs)",
        "Bash(node trainworld/checks/branch-delta.mjs)",
        "Bash(node trainworld/checks/branch-delta.mjs:*)",
        "Bash(node trainworld/checks/deletes.mjs)",
        "Bash(node trainworld/checks/deletes.mjs:*)",
        "Bash(node trainworld/checks/look.mjs)",
        "Bash(node trainworld/checks/look.mjs:*)",
        "Bash(ruff check)",
        "Bash(ruff check:*)",
        "Bash(node trainworld/checks/dev-nowatch.mjs:*)",
        "Bash(node trainworld/checks/play.mjs:*)",
        "Bash(node trainworld/checks/i18n.mjs)",
        "Bash(node trainworld/checks/i18n.mjs:*)",
        "Bash(node trainworld/checks/line-limit.mjs)",
        "Bash(node trainworld/checks/line-limit.mjs:*)",
        "Bash(node trainworld/checks/*.mjs:*)",
        "Bash(npx vite-node:*)",
        "Bash(NODE_OPTIONS=* npx vite-node:*)",
        "Bash(cd trainworld/app && npx vite-node:*)",
        "Bash(cd trainworld/app && NODE_OPTIONS=* npx vite-node:*)",
    ]
    for py in _PY_PREFIXES:
        for sub in ("test", "wasm", "check", "tested"):
            allow.append(f"Bash({py} trainworld/tools/agent_cargo.py {sub})")
            allow.append(f"Bash({py} trainworld/tools/agent_cargo.py {sub}:*)")
        # Fixed module runners only; never `-c` or other `-m` modules.
        for runner in ("-m unittest", "-m ruff check", "-m py_compile"):
            allow.append(f"Bash({py} {runner}:*)")
        allow.append(f"Bash({py} trainworld/tools/test_*.py:*)")
        allow.append(f"Bash({py} trainworld/board/linecounts.py --dry-run)")
        for sub in ("add", "list", "reword"):
            allow.append(f"Bash({py} trainworld/tools/changelog.py {sub}:*)")
    return allow


def worker_deny_rules(tree=None):
    """Explicit deny backstops for unattended Claude dev workers (mirrors agy_session.backstop_rules + gemini_agent.PROTECTED)."""
    deny = []
    for sub in _GIT_DENY_SUBCOMMANDS:
        deny.append(f"Bash(git {sub}:*)")
        deny.append(f"Bash(git * {sub}:*)")
    # Dangerous git flags before subcommand or in read commands (mirrors agy_session.git_option_denies).
    deny += [
        "Bash(git -c:*)",
        "Bash(git -C:*)",
        "Bash(git -p:*)",
        "Bash(git --git-dir:*)",
        "Bash(git --work-tree:*)",
        "Bash(git --exec-path:*)",
        "Bash(git --config-env:*)",
        "Bash(git --namespace:*)",
        "Bash(git --super-prefix:*)",
        "Bash(git --attr-source:*)",
        "Bash(git --paginate:*)",
        "Bash(git * --output*)",
        "Bash(git * --open-files-in-pager*)",
        "Bash(git * --ext-diff*)",
        "Bash(git * --textconv*)",
        "Bash(git * --no-index*)",
        "Bash(git * -O*)",
        # AWS, raw cargo, process killers, ops/aws/deploy/orchestrator tools, port 8800, agent-tree, smoke, arbitrary exec.
        "Bash(aws:*)",
        "Bash(*aws *)",
        "Bash(*boto3*)",
        "Bash(*botocore*)",
        "Bash(cargo:*)",
        "Bash(taskkill:*)",
        "Bash(tskill:*)",
        "Bash(Stop-Process:*)",
        "Bash(wmic:*)",
        "Bash(*8800*)",
        "Bash(*agent-tree*)",
        "Bash(*smoke.mjs*)",
        "Bash(*smoke8800*)",
        "Bash(*tools/ops/*)",
        r"Bash(*tools\ops\*)",
        "Bash(*tools/aws/*)",
        r"Bash(*tools\aws\*)",
        "Bash(*r2_purge*)",
        "Bash(*deploy.py*)",
        "Bash(*restart_serve*)",
        "Bash(*cores.py*)",
        "Bash(*tasks.py*)",
        "Bash(*handoff.py*)",
        "Bash(curl:*)",
        "Bash(wget:*)",
        "Bash(ssh:*)",
        "Bash(scp:*)",
        "Bash(wsl:*)",
        "Bash(python -c:*)",
        "Bash(python3 -c:*)",
        "Bash(py -c:*)",
        "Bash(rm -rf:*)",
        "Bash(Remove-Item:*)",
        "mcp__*",
    ]
    for p in gemini_agent.PROTECTED:
        deny.append(f"Edit({p})")
        deny.append(f"Write({p})")
        if p in _PROTECTED_DIRS:
            deny.append(f"Edit({p}/**)")
            deny.append(f"Write({p}/**)")
    for td in sorted(gemini_agent.temp_dirs()):
        cp = _claude_abs_path(td)
        deny.append(f"Edit({cp}/**)")
        deny.append(f"Write({cp}/**)")
    return deny


def worker_hooks():
    """Safety PreToolUse hooks only (aws/guard.py + ops/tree_guard.py); never inherits orchestrator hooks."""
    py_posix = PY.as_posix()
    maps_posix = MAPS.as_posix()
    return {
        "PreToolUse": [
            {
                "matcher": "Bash|PowerShell",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py_posix} {maps_posix}/trainworld/tools/aws/guard.py --hook",
                        "timeout": 10,
                    }
                ],
            },
            {
                "matcher": ".*",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{py_posix} {maps_posix}/trainworld/tools/ops/tree_guard.py",
                        "timeout": 10,
                    }
                ],
            },
        ]
    }


ALLOWED_TOOLS = worker_allow_rules()

DISALLOWED_TOOLS = ["Agent", "WebFetch", "WebSearch", "NotebookEdit", "PowerShell"]

EMPTY_MCP_CONFIG = {"mcpServers": {}}


def worker_settings(tree=None):
    """Isolated Claude Code settings for an unattended dev worker (never inherits .claude/settings.json)."""
    return {
        "permissions": {
            "allow": list(ALLOWED_TOOLS),
            "deny": worker_deny_rules(tree),
        },
        "disableClaudeAiConnectors": True,
        "enableAllProjectMcpServers": False,
        "hooks": worker_hooks(),
    }

SYSTEM_PROMPT = (
    "You are an unattended Claude dev worker for Anita's trainworld repository, launched by the orchestrator. "
    "Work only inside your assigned git worktree, leave changes uncommitted, never run aws/commit/push/stash/reset, "
    "and finish with the concise report requested in the prompt."
)

PROMPT = """You are Claude agent "{name}", one of the trainworld orchestrator's code agents, running unattended.

Worker rules (read `trainworld/CLAUDE.md` sections, `SPEC.md`, `docs/`, or `wiki/` only on demand for what your task touches):
- Verify before claiming: only report file paths, symbols, behaviour, and test/command results you directly observed after your final edit.
- Your working directory is your own git worktree, {tree} (branch tw/{tree_name}). Edit files only inside it and leave changes uncommitted (the orchestrator lands them). Before editing, check `git status` and leave other agents' files alone.
- Never commit, push, stash, reset, checkout, `git clean`, or run `aws` / anything reaching an AWS account.
- Grep `TASKS.md` for your task id rather than reading it; exclude `i18n/` when grepping.
- One copy per rule; comments only for *why* (not *what* or history); nothing may open a window on Anita's screen (`CREATE_NO_WINDOW` / `windowsHide: true`).
- If changing player-facing text, read `trainworld/CLAUDE.md` "Player text" and "Changelog" on demand.
{game}
- Cargo runs, checks and the test game claim their cores when they run, and wait when none are free. Don't run cores.py, tasks.py or handoff.py.
- TASKS.md, DECISIONS.md, ARCHIVE.md, LINES.md, TODO.md, notes/handoff.md, notes/asks.json, and CLAUDE.md/GEMINI.md
  are edited in the main tree only (tree_guard.py blocks them in your tree): say in your report what should change
  there. Detail goes in trainworld/notes/{note} in your tree (create if needed).
- When you're done, reply with your report: at most 15 lines (what you changed and where, check results, every in-game
  string you added or changed as old -> new, anything for Anita). End the reply with the line {mark}.

The brief:

{brief}
"""


def _decode_partial(raw):
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _strip_marker(text, marker=MARK):
    text = (text or "").strip()
    i = text.rfind(marker)
    if i >= 0 and not text[i + len(marker):].strip():
        return text[:i].rstrip()
    return text


def build_claude_cmd(claude_bin, model, effort="", settings_path=None, mcp_config_path=None):
    # --setting-sources "" prevents inheriting .claude/settings.json, .claude/settings.local.json, and user settings.
    cmd = [
        claude_bin,
        "-p",
        "--model", model,
        "--permission-mode", "acceptEdits",
        "--setting-sources", "",
    ]
    if settings_path is not None:
        cmd += ["--settings", str(settings_path)]
    if mcp_config_path is not None:
        cmd += ["--mcp-config", str(mcp_config_path), "--strict-mcp-config"]
    cmd += [
        "--allowedTools", *ALLOWED_TOOLS,
        "--disallowedTools", *DISALLOWED_TOOLS,
        "--append-system-prompt", SYSTEM_PROMPT,
        "--output-format", "json",
    ]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def _changed_file_count(tree):
    excluded = set(claude_audit.copied_unedited_game_json(tree))
    code, out = gemini_agent.sh(["git", "-C", str(tree), "status", "--short"])
    if code != 0:
        return "?"
    count = 0
    for line in out.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip().strip('"').replace("\\", "/")
        if rel in excluded:
            continue
        count += 1
    return str(count)


def _summary(tree, minutes, num_turns=None, cost_usd=None):
    parts = ["%s files changed in its tree" % _changed_file_count(tree), "%d min" % minutes]
    if num_turns is not None:
        parts.append("%s turns" % num_turns)
    if cost_usd is not None:
        parts.append("$%.4f" % cost_usd)
    return ", ".join(parts)


def _dry_run(a, tree):
    claude_bin = shutil.which("claude") or shutil.which("claude.exe") or "claude"
    brief = Path(a.brief).read_text(encoding="utf-8", errors="replace")
    game_text = gemini_agent.GAME_TEXT.format(what=a.game, port=6100) if a.game else gemini_agent.GAME_NONE
    prompt = PROMPT.format(
        name=a.name,
        tree=tree,
        tree_name=a.tree,
        mark=MARK,
        brief=brief,
        game=game_text,
        note=(a.task + ".md") if a.task else "T-xxxx.md",
    )
    dry_dir = RUNS / f"{a.name}-dry-run"
    settings_path = dry_dir / "worker-settings.json"
    mcp_path = dry_dir / "mcp-empty.json"
    cmd = build_claude_cmd(claude_bin, a.model, a.effort, settings_path=settings_path, mcp_config_path=mcp_path)
    print("CMD:", " ".join(cmd))
    print("CWD:", tree, "" if (tree / ".git").exists() else "(new tree)" if a.new_tree else "(missing)")
    print("ACCOUNT:", a.account, "(~/.claude-2)" if a.account == 2 else "(~/.claude)")
    print("RUNS_DIR:", RUNS)
    print("TIMEOUT_MIN:", a.timeout)
    if a.game:
        print("GAME:", a.game)
    print("WORKER_SETTINGS:\n" + json.dumps(worker_settings(tree), indent=2))
    print("PROMPT:\n" + prompt)
    return 0


def run(a):
    tree = TREES / a.tree
    if a.dry_run:
        return _dry_run(a, tree)

    claude_bin = shutil.which("claude") or shutil.which("claude.exe")
    if not claude_bin:
        raise SystemExit("claude CLI not found on PATH")

    win_pin.pin_self()
    run_dir = Path(a.run_dir) if a.run_dir else RUNS / ("%s-%s" % (a.name, time.strftime("%Y%m%d-%H%M%S")))
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"
    state = {
        "name": a.name,
        "pid": os.getpid(),
        "status": "running",
        "started": gemini_agent.now(),
        "tree": a.tree,
        "task": a.task,
        "model": a.model,
        "account": a.account,
        "effort": a.effort or None,
    }
    gemini_agent.save_json(state_path, state)
    runner_log = open(run_dir / "runner.txt", "a", encoding="utf-8")

    def say(msg):
        runner_log.write("%s %s\n" % (gemini_agent.now(), msg))
        runner_log.flush()

    t0 = time.time()
    text, status = "", "failed"
    session_id, cost_usd, num_turns = "", None, None
    log_path = run_dir / "claude.json"

    try:
        if a.new_tree:
            code, out = gemini_agent.sh(["node", str(TW / "checks" / "agent-tree.mjs"), "new", a.tree])
            say("agent-tree new: exit %d\n%s" % (code, out))
            if code != 0:
                raise RuntimeError("agent-tree.mjs new %s failed: %s" % (a.tree, out.strip()[-300:]))
        if not (tree / ".git").exists():
            raise RuntimeError("no tree at %s (make it with agent-tree.mjs new, or pass --new-tree)" % tree)
        if a.task:
            code, out = gemini_agent.sh(
                [str(PY), str(TW / "tools" / "tasks.py"), "start", a.task, "--agent", a.name,
                 "--model", a.model, "--tree", a.tree]
            )
            say("tasks.py start: exit %d %s" % (code, out.strip()))

        brief = Path(a.brief).read_text(encoding="utf-8", errors="replace")
        claude_audit.write_utf8(run_dir / "brief.md", brief)

        game_text = gemini_agent.GAME_NONE
        if a.game:
            try:
                game = gemini_agent.open_game(tree, a.game, a.timeout, run_dir, say)
                state["game"] = {"port": game["port"], "vite_pid": game["vite_pid"]}
                gemini_agent.save_json(state_path, state)
                game_text = gemini_agent.GAME_TEXT.format(what=a.game, port=game["port"])
            except Exception as ex:
                say("game: %s: %s" % (type(ex).__name__, ex))
                game_text = gemini_agent.GAME_FAILED.format(err=str(ex)[-400:])

        prompt = PROMPT.format(
            name=a.name,
            tree=tree,
            tree_name=a.tree,
            mark=MARK,
            brief=brief,
            game=game_text,
            note=(a.task + ".md") if a.task else "T-xxxx.md",
        )
        settings_path = run_dir / "worker-settings.json"
        mcp_path = run_dir / "mcp-empty.json"
        gemini_agent.save_json(settings_path, worker_settings(tree))
        gemini_agent.save_json(mcp_path, EMPTY_MCP_CONFIG)
        cmd = build_claude_cmd(claude_bin, a.model, a.effort, settings_path=settings_path, mcp_config_path=mcp_path)
        say("starting claude -p (model=%s, account=%d, timeout=%dm)" % (a.model, a.account, a.timeout))

        run_env = claude_audit.clean_env(a.account)
        run_env["TW_WORKER_DEADLINE"] = str(time.time() + a.timeout * 60)
        run_env["TW_WORKER_WARNED"] = str(run_dir / "warned.flag")
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=str(tree),
                env=run_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=a.timeout * 60,
                creationflags=claude_audit.CREATE_NO_WINDOW,
            )
        except subprocess.TimeoutExpired as ex:
            partial_out = _decode_partial(ex.stdout)
            partial_err = _decode_partial(ex.stderr)
            claude_audit.write_utf8(log_path, partial_out or partial_err)
            if partial_err.strip():
                claude_audit.write_utf8(run_dir / "claude-stderr.txt", partial_err)
            status = "timeout"
            tail = (partial_out or partial_err).strip()[-1500:]
            text = "Timed out after %d min.%s" % (a.timeout, (" Tail: " + tail) if tail else "")
            say("claude timed out after %d min" % a.timeout)
        else:
            claude_audit.write_utf8(log_path, proc.stdout or proc.stderr)
            if (proc.stderr or "").strip():
                claude_audit.write_utf8(run_dir / "claude-stderr.txt", proc.stderr)
            say("claude exited %d" % proc.returncode)

            payload = None
            try:
                payload = json.loads(proc.stdout or "")
            except ValueError:
                payload = None

            is_error = False
            if isinstance(payload, dict):
                session_id = payload.get("session_id") or ""
                cost_usd = payload.get("total_cost_usd")
                num_turns = payload.get("num_turns")
                is_error = bool(payload.get("is_error"))
                result = payload.get("result") or ""
            else:
                result = proc.stdout or ""

            cleaned = _strip_marker(result)
            if proc.returncode == 0 and not is_error and cleaned:
                text, status = cleaned, "done"
            else:
                status = "failed"
                detail = cleaned or (proc.stderr or "").strip()[-1500:] or "(no output)"
                text = "Claude exited %d%s: %s" % (
                    proc.returncode,
                    " (is_error)" if is_error else "",
                    detail[-1500:],
                )
    except Exception as ex:
        say("error: %s: %s" % (type(ex).__name__, ex))
        text = text or ("Failed before finishing: %s" % ex)
    finally:
        gemini_agent.close_game(tree, state.get("game"), say)
        minutes = round((time.time() - t0) / 60)
        foot = "(Claude agent %s, %s, tree %s: %s. Log: %s)" % (
            a.name,
            a.model,
            a.tree,
            _summary(tree, minutes, num_turns=num_turns, cost_usd=cost_usd),
            log_path,
        )
        report = text.strip() + "\n\n" + foot
        claude_audit.write_utf8(run_dir / "report.md", report + "\n")
        rec = reports.Box(str(TW)).add(
            a.name,
            report,
            task=a.task,
            kind="claude",
            session="claude",
            model=a.model,
            agent_id="claude-%s-%s" % (a.name, session_id or run_dir.name),
            description="Claude agent %s in tree %s" % (a.name, a.tree),
        )
        state.update(
            status=status,
            ended=gemini_agent.now(),
            report=rec["id"],
            session_id=session_id or None,
            cost_usd=cost_usd,
            num_turns=num_turns,
        )
        gemini_agent.save_json(state_path, state)
        say("report %s, status %s" % (rec["id"], status))
        runner_log.close()

    return 0 if status == "done" else 1


def runs():
    out = []
    for p in sorted(RUNS.glob("*/state.json")):
        st = gemini_agent.load_json(p, {})
        st["dir"] = str(p.parent)
        out.append(st)
    return out


def start(a):
    tree = TREES / a.tree
    if a.dry_run:
        return _dry_run(a, tree)
    win_pin.pin_self()
    run_dir = RUNS / ("%s-%s" % (a.name, time.strftime("%Y%m%d-%H%M%S")))
    run_dir.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        str(Path(os.path.abspath(__file__))),
        "run",
        a.name,
        "--brief", str(Path(os.path.abspath(a.brief))),
        "--tree", a.tree,
        "--timeout", str(a.timeout),
        "--model", a.model,
        "--account", str(a.account),
        "--run-dir", str(run_dir),
    ]
    if a.task:
        args += ["--task", a.task]
    if a.effort:
        args += ["--effort", a.effort]
    if a.new_tree:
        args.append("--new-tree")
    if a.game:
        args += ["--game", a.game]
    out = open(run_dir / "runner-console.txt", "w", encoding="utf-8")
    flags = 0x08000000 | 0x200 | 0x01000000  # CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP, CREATE_BREAKAWAY_FROM_JOB
    kw = dict(cwd=str(MAPS), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, close_fds=True)
    try:
        subprocess.Popen(args, creationflags=flags, **kw)
    except OSError:
        subprocess.Popen(args, creationflags=flags & ~0x01000000, **kw)
    print(
        "started Claude agent %s in tree %s, up to %d min; its report arrives in the inbox (reports.py list). "
        "Run folder: %s" % (a.name, a.tree, a.timeout, run_dir)
    )
    return 0


def stop(a):
    live = [r for r in runs() if r.get("name") == a.name and r.get("status") == "running"]
    if not live:
        print("no running Claude agent named %s" % a.name)
        return 1
    for r in live:
        if gemini_agent.alive(r["pid"]):
            gemini_agent.sh(["taskkill", "/F", "/PID", str(r["pid"])], timeout=60)
        gemini_agent.close_game(TREES / r["tree"], r.get("game"), lambda m: print(m))
        text = "Stopped by the orchestrator before it reported. Log: %s" % (Path(r["dir"]) / "claude.json")
        rec = reports.Box(str(TW)).add(
            a.name,
            text,
            task=r.get("task"),
            kind="claude",
            session="claude",
            model=r.get("model"),
            agent_id="claude-%s-%s" % (a.name, Path(r["dir"]).name),
        )
        r.update(status="stopped", ended=gemini_agent.now(), report=rec["id"])
        d = r.pop("dir")
        gemini_agent.save_json(Path(d) / "state.json", r)
        print("stopped %s (pid %s), report %s" % (a.name, r["pid"], rec["id"]))
    return 0


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("start", "run"):
        s = sub.add_parser(cmd)
        s.add_argument("name")
        s.add_argument("--brief", required=True)
        s.add_argument("--task")
        s.add_argument("--tree")
        s.add_argument("--new-tree", action="store_true")
        s.add_argument("--model", default="opus", choices=("opus", "sonnet"))
        s.add_argument("--account", type=int, choices=(1, 2), default=2,
                       help="Claude login account (1: ~/.claude, 2: ~/.claude-2, default 2)")
        s.add_argument("--effort", default="", choices=("", "low", "medium", "high"),
                       help="reasoning effort (omitted unless passed)")
        s.add_argument("--game", help="a city id (nyc) or .save path: a game is opened for the agent before the run (play.mjs)")
        s.add_argument("--timeout", type=int, default=90, help="minutes")
        s.add_argument("--dry-run", action="store_true", help="print command and prompt info without running claude")
        s.add_argument("--run-dir", help=argparse.SUPPRESS)
    sub.add_parser("list")
    t = sub.add_parser("stop")
    t.add_argument("name")
    a = ap.parse_args()
    if a.cmd in ("start", "run"):
        a.tree = a.tree or a.name
        if not re.fullmatch(r"[\w.-]+", a.name) or not re.fullmatch(r"[\w.-]+", a.tree):
            ap.error("name and tree: letters, digits, . _ - only")
        if not Path(a.brief).is_file():
            ap.error("no brief file at %s" % a.brief)
        if a.timeout <= 0:
            ap.error("--timeout must be positive")
        return start(a) if a.cmd == "start" else run(a)
    if a.cmd == "stop":
        return stop(a)
    for r in runs():
        print(
            "%-14s %-8s %s  tree %s  %s  %s"
            % (r.get("name"), r.get("status"), r.get("started", ""), r.get("tree"), r.get("task") or "", r.get("report") or "")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
