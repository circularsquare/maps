"""Run a Claude Code (Opus/Sonnet) dev agent on a brief in its own worktree, mirroring gemini_agent.py (T-5236).

    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py run <name> --brief <file> [--task T-1234]
        [--tree <tree>] [--new-tree] [--model opus|sonnet] [--account 1|2] [--effort low|medium|high]
        [--game <city|file.save>] [--timeout 90] [--dry-run]
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py start <name> --brief <file> ...
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py resume <name> [--note "what changed"] [--timeout 90]
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py list [--all]   (as gemini_agent.py list)
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py stop <name>

Invokes `claude -p` inside maps/.tw-trees/<tree> with isolated worker settings (`--setting-sources ""`,
`--settings <run_dir>/worker-settings.json`, `--mcp-config <run_dir>/mcp-empty.json --strict-mcp-config`,
`--disallowedTools`) so workers NEVER inherit `.claude/settings.json` or user-level grants; the allow rules live in the
settings file only (over a thousand Python spellings would pass Windows' 32k command line). Mirrors `gemini_agent.py` /
`agy_session.backstop_rules()` (read-only git, typecheck, the commands of `worker_allowlist.py`, writes to the worker's scratch
folder, safe `trainworld/checks/*.mjs`; denies git mutations, aws/boto, raw cargo, ops/aws and orchestrator scripts,
port 8800, agent-tree, smoke, MCP, protected docs and the tree's links to shared folders, with `aws/guard.py` and
`ops/tree_guard.py --worker` PreToolUse hooks, the second also checking commands in any case, without quotes or "..") with
`--permission-mode acceptEdits` (never `--dangerously-skip-permissions`). Reuses `claude_audit.clean_env` (--account 2
default -> ~/.claude-2) and `gemini_agent` game hosting (--game starts Vite + play.mjs outside claude and stops
them in finally). Saves state and logs under `artifacts/trainworld/claude/agents/` and posts the final reply via
`reports.py add` (kind "claude"). At 5 minutes before the timeout, or when agent_cargo.py refuses a test run (T-5577), the
session (started with its own --session-id) is ended and resumed with Read, Edit and Write for notes/<task>.md only, no Bash,
for its notes and report.
resume continues the session of the latest run of <name> once the orchestrator has cleared what stopped it: the same
tree, model, account, game and run folder, with worker settings built afresh so a new allow rule applies. It stays one run
record (state.json "continued"), so run_history.py counts no new try. It refuses while any process still has the session id
in its command line. stop ends the runner's whole process tree. Stdlib only.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import claude_audit  # noqa: E402
import gemini_agent  # noqa: E402
import handoff  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import twpaths  # noqa: E402
import win_pin  # noqa: E402
import worker_allowlist  # noqa: E402


def trees_dir():
    return twpaths.maps() / ".tw-trees"


def runs_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "claude" / "agents"


MARK = "END OF REPORT"

_GIT_READ_SUBCOMMANDS = ("status", "diff", "log", "show", "blame", "ls-files", "grep")

_GIT_DENY_SUBCOMMANDS = (
    "commit", "push", "pull", "fetch", "merge", "rebase", "reset", "stash",
    "checkout", "switch", "restore", "clean", "worktree", "cherry-pick", "revert",
    "am", "gc", "prune", "update-ref", "config", "remote", "submodule",
    "filter-branch", "add",
)

_PROTECTED_DIRS = {".git", ".agents", ".claude", *worker_allowlist.JUNCTIONS}


def _claude_abs_path(path_str):
    p = str(path_str).replace("\\", "/")
    if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
        return "//" + p[0].lower() + p[2:]
    return p


def worker_allow_rules(tree=None):
    """Explicit allow rules for unattended Claude dev workers on the tree named `tree` (mirrors gemini_agent.py)."""
    allow = [
        "Read",
        "Grep",
        "Glob",
        *[f"Bash(git {sub}:*)" for sub in _GIT_READ_SUBCOMMANDS],
        "Bash(git rm:*)",   # only what git_rm_guard.verdict passes, enforced by the tree_guard.py hook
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
        *worker_allowlist.claude_checks(),
        "Bash(npx vite-node:*)",
        "Bash(NODE_OPTIONS=* npx vite-node:*)",
        "Bash(cd trainworld/app && npx vite-node:*)",
        "Bash(cd trainworld/app && NODE_OPTIONS=* npx vite-node:*)",
    ]
    return allow + worker_allowlist.claude_allow(_tree_name(tree)) + worker_allowlist.claude_tree_allow(_tree_name(tree))


def _tree_name(tree):
    """The runner holds the tree as a name or a path under .tw-trees."""
    return Path(tree).name if tree else None


def worker_deny_rules(tree=None):
    """Explicit deny backstops for unattended Claude dev workers (mirrors agy_session.backstop_rules + gemini_agent.PROTECTED)."""
    deny = []
    for sub in _GIT_DENY_SUBCOMMANDS:
        deny.append(f"Bash(git {sub}:*)")
        deny.append(f"Bash(git * {sub}:*)")
    # Dangerous git flags before subcommand or in read commands (mirrors agy_session.git_option_denies).
    deny += [
        "Bash(git -c:*)",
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
        # AWS, raw cargo, process killers, ops/aws/deploy/orchestrator tools, port 8800, smoke, arbitrary exec (agent-tree: see worker_allowlist.py).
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
        "Bash(*smoke.mjs*)",
        "Bash(*smoke8800*)",
        *worker_allowlist.claude_deny(),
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
    maps_posix = worker_allowlist.MAPS.as_posix()   # the same root as the settings' allow rules
    py_posix = maps_posix + "/venv/Scripts/python.exe"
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
                        "command": f"{py_posix} {maps_posix}/trainworld/tools/ops/tree_guard.py --worker",
                        "timeout": 10,
                    }
                ],
            },
        ]
    }


DISALLOWED_TOOLS = ["Agent", "WebFetch", "WebSearch", "NotebookEdit", "PowerShell"]
WRAPUP_TOOLS = ["Read", "Edit", "Write"]

EMPTY_MCP_CONFIG = {"mcpServers": {}}


def worker_settings(tree=None):
    """Isolated Claude Code settings for an unattended dev worker (never inherits .claude/settings.json)."""
    return {
        "permissions": {
            "allow": worker_allow_rules(tree),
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
- In Bash, name paths inside your tree from the tree root: no `../` and no `/c/...`. The exceptions take main-tree paths: your scratch-folder scripts, `git -C <another tree> diff|log|show ...` and `git apply [-3] <patch under artifacts/trainworld/>`. Read a file outside your tree (artifacts, the main TASKS.md, data/, other trees) with the Read or Grep tool by its main-tree path.
- Run commands from the tree root without `cd`, and never `cd` before git. No shell variables, `$?`, PIPESTATUS, loops or `sleep`: wait on a log with `node trainworld/checks/wait.mjs <file> <pattern> <seconds>`, and read exit codes from the tool result.
- Run Python as `python` and checks as `node trainworld/checks/<check>.mjs`. Figure-diff outputs are named `figures-<name>`.
- Files you write go in your scratch folder (your brief names it), never the temp folder or `artifacts/<task>`.
- One copy per rule; comments only for *why* (not *what* or history); nothing may open a window on Anita's screen (`CREATE_NO_WINDOW` / `windowsHide: true`).
- If changing player-facing text, read `trainworld/CLAUDE.md` "Player text" and "Changelog" on demand.
{game}
- Cargo runs, checks and the test game claim their cores when they run, and wait when none are free. Don't run cores.py, tasks.py or handoff.py.
- TASKS.md, DECISIONS.md, ARCHIVE.md, LINES.md, TODO.md, notes/handoff.md, notes/asks.json, and CLAUDE.md/GEMINI.md
  are edited in the main tree only (tree_guard.py blocks them in your tree): say in your report what should change
  there. Detail goes in trainworld/notes/{note} in your tree (create if needed).
- When you're done, reply with your report: {report_lines} (what you changed and where, check results, every in-game
  string you added or changed as old -> new, anything for Anita). End the reply with the line {mark}.

The brief:

{brief}
"""


RESUME_PROMPT = """The orchestrator has cleared what stopped you. {changed}
Carry on with your task from where you stopped, in the same tree and under the same worker rules, with {timeout} minutes.
{game}
When you're done, reply with your report: {report_lines}, covering the whole task, and end it with the line {mark}."""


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


def build_claude_cmd(claude_bin, model, effort="", settings_path=None, mcp_config_path=None, tree=None, session_id=None,
                     resume=False, notes_only=False):
    """A worker session: new under session_id, or that conversation resumed. notes_only is the write-up (T-5577), with
    the file tools and no Bash."""
    # --setting-sources "" prevents inheriting .claude/settings.json, .claude/settings.local.json, and user settings.
    cmd = [
        claude_bin,
        "-p",
        "--model", model,
        "--permission-mode", "dontAsk" if notes_only else "acceptEdits",
        "--setting-sources", "",
    ]
    if session_id:
        cmd += ["--resume" if resume else "--session-id", session_id]
    if settings_path is not None:
        cmd += ["--settings", str(settings_path)]
    if mcp_config_path is not None:
        cmd += ["--mcp-config", str(mcp_config_path), "--strict-mcp-config"]
    if tree:
        cmd += ["--add-dir", worker_allowlist.scratch_dir(tree)]
    if notes_only:
        cmd += ["--tools", ",".join(WRAPUP_TOOLS)]
    else:
        cmd += ["--disallowedTools", *DISALLOWED_TOOLS, "--append-system-prompt", SYSTEM_PROMPT]
    cmd += ["--output-format", "json"]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def wrapup_settings(note_path):
    """T-5577: the write-up may read, edit and write its notes file and nothing else (dontAsk refuses what no rule allows)."""
    p = _claude_abs_path(Path(note_path).as_posix())
    return {
        "permissions": {"allow": ["Read(%s)" % p, "Edit(%s)" % p, "Write(%s)" % p], "deny": ["Bash", "PowerShell"]},
        "disableClaudeAiConnectors": True,
        "enableAllProjectMcpServers": False,
        "hooks": worker_hooks(),
    }


def run_until(cmd, prompt, tree, env, run_dir, until):
    """Run the working session; end its whole process tree early when gemini_agent.stop_reason says so.
    Returns (exit code or None, the stop reason or None). Output goes to claude.json and claude-stderr.txt."""
    with open(run_dir / "claude.json", "w", encoding="utf-8") as out, \
            open(run_dir / "claude-stderr.txt", "w", encoding="utf-8") as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, cwd=str(tree), env=env, text=True,
                                encoding="utf-8", errors="replace", creationflags=claude_audit.CREATE_NO_WINDOW)
        try:
            proc.stdin.write(prompt)
            proc.stdin.close()
        except OSError:
            pass
        while True:
            try:
                return proc.wait(timeout=5), None
            except subprocess.TimeoutExpired:
                why = gemini_agent.stop_reason(run_dir, until)
                if why:
                    gemini_agent.end_tree(proc.pid)
                    proc.wait(timeout=60)
                    return None, why


def parse_result(rc, stdout, stderr):
    """(finished with a report, text, session id, cost, turns) from claude -p --output-format json."""
    payload = None
    try:
        payload = json.loads(stdout or "")
    except ValueError:
        payload = None
    is_error, session_id, cost_usd, num_turns = False, "", None, None
    if isinstance(payload, dict):
        session_id = payload.get("session_id") or ""
        cost_usd = payload.get("total_cost_usd")
        num_turns = payload.get("num_turns")
        is_error = bool(payload.get("is_error"))
        result = payload.get("result") or ""
    else:
        result = stdout or ""
    cleaned = _strip_marker(result)
    if rc == 0 and not is_error and cleaned:
        return True, cleaned, session_id, cost_usd, num_turns
    detail = cleaned or (stderr or "").strip()[-1500:] or "(no output)"
    return False, "Claude exited %s%s: %s" % (rc, " (is_error)" if is_error else "", detail[-1500:]), session_id, cost_usd, num_turns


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
    claude_bin = claude_audit.find_claude("claude")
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
        report_lines=reports.REPORT_LINES,
    )
    dry_dir = runs_dir() / f"{a.name}-dry-run"
    settings_path = dry_dir / "worker-settings.json"
    mcp_path = dry_dir / "mcp-empty.json"
    cmd = build_claude_cmd(claude_bin, a.model, a.effort, settings_path=settings_path, mcp_config_path=mcp_path, tree=a.tree)
    print("CMD:", " ".join(cmd))
    print("CWD:", tree, "" if (tree / ".git").exists() else "(new tree)" if a.new_tree else "(missing)")
    print("ACCOUNT:", a.account, "(~/.claude-2)" if a.account == 2 else "(~/.claude)")
    print("RUNS_DIR:", runs_dir())
    print("TIMEOUT_MIN:", a.timeout)
    if a.game:
        print("GAME:", a.game)
    print("WORKER_SETTINGS:\n" + json.dumps(worker_settings(tree), indent=2))
    print("PROMPT:\n" + prompt)
    return 0


def continued(state, note, at):
    """The run record reopened for a resume: still one run, so one try, and the wait since it stopped is no agent time."""
    over = ("ended", "report", "changed", "changed_from", "cost_usd", "num_turns", "game")
    stopped = run_history.local_epoch(state.get("ended"))
    idle = max(0, run_history.local_epoch(at) - stopped) if stopped else 0
    return {**{k: v for k, v in state.items() if k not in over},
            "status": "running", "pid": os.getpid(), "resumed": at, "idle_s": state.get("idle_s", 0) + idle,
            "continued": [*state.get("continued", []), {"at": at, "after": state.get("status"), "note": note}]}


def set_aside(run_dir, n):
    """Keep the earlier session's output, and clear the flags that would stop the resumed one or keep it unwarned."""
    for name in ("claude.json", "claude-stderr.txt", "claude-wrapup.json", "report.md"):
        p = run_dir / name
        if p.exists():
            p.replace(run_dir / ("%s-%d%s" % (p.stem, n, p.suffix)))
    for name in (gemini_agent.STOP_FLAG, "warned.flag"):
        (run_dir / name).unlink(missing_ok=True)


def run(a):
    tree = trees_dir() / a.tree
    if a.dry_run:
        return _dry_run(a, tree)

    claude_bin = claude_audit.find_claude()

    win_pin.pin_self()
    run_dir = Path(a.run_dir) if a.run_dir else runs_dir() / ("%s-%s" % (a.name, time.strftime("%Y%m%d-%H%M%S")))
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
        "timeout": a.timeout,
        "game_arg": a.game,
    }
    changed_before = []
    if a.resume:
        old = gemini_agent.load_json(state_path, {})
        changed_before = old.get("changed")
        state = {**continued(old, a.note, gemini_agent.now()), "timeout": a.timeout}
        set_aside(run_dir, len(state["continued"]))
    gemini_agent.save_json(state_path, state)
    runner_log = open(run_dir / "runner.txt", "a", encoding="utf-8")

    def say(msg):
        runner_log.write("%s %s\n" % (gemini_agent.now(), msg))
        runner_log.flush()

    t0 = time.time()
    text, status = "", "failed"
    session_id, cost_usd, num_turns = state.get("session_id") or "", None, None
    log_path = run_dir / "claude.json"
    before, started = None, False

    try:
        brief, game_text = gemini_agent.prepare_run(a, tree, run_dir, state, state_path, say)
        before, started = run_history.tree_snapshot(tree), True
        if a.resume:
            prompt = RESUME_PROMPT.format(
                changed="What changed: %s" % a.note if a.note else "Try the refused step again.",
                timeout=a.timeout, game=game_text, report_lines=reports.REPORT_LINES, mark=MARK)
        else:
            prompt = PROMPT.format(
                name=a.name,
                tree=tree,
                tree_name=a.tree,
                mark=MARK,
                brief=brief,
                game=game_text,
                note=(a.task + ".md") if a.task else "T-xxxx.md",
                report_lines=reports.REPORT_LINES,
            )
        settings_path = run_dir / "worker-settings.json"
        mcp_path = run_dir / "mcp-empty.json"
        gemini_agent.save_json(settings_path, worker_settings(tree))
        gemini_agent.save_json(mcp_path, EMPTY_MCP_CONFIG)
        session_id = state["session_id"] = session_id or str(uuid.uuid4())   # chosen here so a stopped session can be resumed
        gemini_agent.save_json(state_path, state)
        cmd = build_claude_cmd(claude_bin, a.model, a.effort, settings_path=settings_path, mcp_config_path=mcp_path, tree=a.tree,
                               session_id=session_id, resume=a.resume)
        say("%s claude -p (model=%s, account=%d, timeout=%dm)" % (
            "resuming" if a.resume else "starting", a.model, a.account, a.timeout))

        run_env = gemini_agent.worker_env(run_dir, a.game, base=claude_audit.clean_env(a.account), task=a.task)
        run_env["TW_WORKER_DEADLINE"] = str(time.time() + a.timeout * 60)
        run_env["TW_WORKER_WARNED"] = str(run_dir / "warned.flag")
        rc, why = run_until(cmd, prompt, tree, run_env, run_dir, gemini_agent.stop_at(t0, a.timeout))
        out = log_path.read_text(encoding="utf-8", errors="replace")
        err = (run_dir / "claude-stderr.txt").read_text(encoding="utf-8", errors="replace")
        if why:
            say("stopping for the write-up: %s" % why)
            note = gemini_agent.notes_file(tree, a.task, a.name)
            wrap_settings = run_dir / "wrapup-settings.json"
            gemini_agent.save_json(wrap_settings, wrapup_settings(note))
            wcmd = build_claude_cmd(claude_bin, a.model, a.effort, settings_path=wrap_settings, mcp_config_path=mcp_path,
                                    session_id=session_id, resume=True, notes_only=True)
            try:
                wp = subprocess.run(wcmd, input=gemini_agent.wrapup_prompt(why, note), cwd=str(tree), env=run_env,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    timeout=gemini_agent.WRAPUP_MIN * 60, creationflags=claude_audit.CREATE_NO_WINDOW)
                claude_audit.write_utf8(run_dir / "claude-wrapup.json", wp.stdout or wp.stderr)
                say("write-up exited %d" % wp.returncode)
                done, wtext, _, cost_usd, num_turns = parse_result(wp.returncode, wp.stdout, wp.stderr)
            except subprocess.TimeoutExpired as ex:
                done, wtext = False, "write-up timed out after %d min: %s" % (
                    gemini_agent.WRAPUP_MIN, _decode_partial(ex.stdout).strip()[-1500:])
            status = "refused" if why.startswith("agent_cargo") else "timeout"
            text = wtext if done else "Stopped (%s); the write-up gave no report. %s" % (why, wtext)
        else:
            say("claude exited %s" % rc)
            done, text, sid, cost_usd, num_turns = parse_result(rc, out, err)
            session_id = sid or session_id
            status = "done" if done else "failed"
    except Exception as ex:
        say("error: %s: %s" % (type(ex).__name__, ex))
        text = text or ("Failed before finishing: %s" % ex)
    finally:
        gemini_agent.close_game(tree, state.get("game"), say)
        changed = run_history.changed_since(tree, before) if started else []
        state["changed"] = None if None in (changed, changed_before) else sorted({*changed_before, *changed})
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
        rec = reports.Box(str(twpaths.main())).add(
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
        gemini_agent.release_from_board(a.name, twpaths.main())
        say("report %s, status %s" % (rec["id"], status))
        runner_log.close()

    return 0 if status == "done" else 1


def runs():
    return gemini_agent.runs_in(runs_dir())


def start(a):
    tree = trees_dir() / a.tree
    if a.dry_run:
        return _dry_run(a, tree)
    win_pin.pin_self()
    run_dir = runs_dir() / ("%s-%s" % (a.name, time.strftime("%Y%m%d-%H%M%S")))
    run_dir.mkdir(parents=True, exist_ok=True)
    gemini_agent.spawn_detached(run_dir, _run_args(a, run_dir))
    print(
        "started Claude agent %s in tree %s, up to %d min; its report arrives in the inbox (reports.py list). "
        "Run folder: %s" % (a.name, a.tree, a.timeout, run_dir)
    )
    return 0


def _run_args(a, run_dir):
    """The command line of the detached `run` that start and resume spawn."""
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
    return args


def session_held(session_id):
    """Why the session can't be taken over, or None. A claude that outlived its runner still works in it."""
    procs = handoff.process_lines()
    if procs is None:
        return "the process list can't be read, so its session may still be held; try again"
    pids = [pid for flag in ("--session-id", "--resume")
            for pid in handoff.pids_running(procs, "%s %s" % (flag, session_id.lower()))]
    if pids:
        return "its session %s is still held by process %s; end that first" % (
            session_id, ", ".join(map(str, sorted(pids))))
    return None


def resume(a):
    mine = [r for r in runs() if r.get("name") == a.name]
    if not mine:
        print("no Claude agent run named %s" % a.name)
        return 1
    r = max(mine, key=lambda r: run_history.latest_start(r) or 0)
    why = ("it is still running" if r.get("status") == "running" and gemini_agent.alive(r["pid"]) else
           "it has no session id" if not r.get("session_id") else
           "its tree %s is gone" % r["tree"] if not (trees_dir() / r["tree"] / ".git").exists() else
           session_held(r["session_id"]))
    if why:
        print("can't resume %s: %s (run folder %s)" % (a.name, why, r["dir"]))
        return 1
    win_pin.pin_self()
    run_dir = Path(r["dir"])
    again = argparse.Namespace(
        name=a.name, brief=str(run_dir / "brief.md"), tree=r["tree"], task=r.get("task"), model=r["model"],
        account=r.get("account", 2), effort=r.get("effort"), game=r.get("game_arg"), new_tree=False,
        timeout=a.timeout or r.get("timeout") or 90,
    )
    args = _run_args(again, run_dir) + ["--resume"] + (["--note=" + a.note] if a.note else [])
    gemini_agent.spawn_detached(run_dir, args)
    print("resumed Claude agent %s in tree %s, up to %d min; its report arrives in the inbox (reports.py list). "
          "Run folder: %s" % (a.name, again.tree, again.timeout, run_dir))
    return 0


def stop(a):
    return gemini_agent.stop_runs(runs_dir(), a.name, "claude", "claude.json", "Claude", session="claude")


def _add_claude_args(s):
    s.add_argument("--account", type=int, choices=(1, 2), default=2,
                   help="Claude login account (1: ~/.claude, 2: ~/.claude-2, default 2)")
    s.add_argument("--dry-run", action="store_true", help="print command and prompt info without running claude")
    s.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)   # what `resume` spawns, with --run-dir
    s.add_argument("--note", help=argparse.SUPPRESS)


def _add_resume_command(sub):
    s = sub.add_parser("resume", help="continue the session of a stopped run")
    s.add_argument("name")
    s.add_argument("--note", help="what changed: the allow rule added, or where the step's output is")
    s.add_argument("--timeout", type=int, help="minutes (default: the run's)")


def main():
    a = gemini_agent.parse_agent_cli(
        __doc__, default_model="opus", model_choices=("opus", "sonnet"), add_extra=_add_claude_args,
        add_commands=_add_resume_command,
    )
    if a.cmd in ("start", "run"):
        return start(a) if a.cmd == "start" else run(a)
    if a.cmd == "resume":
        return resume(a)
    if a.cmd == "stop":
        return stop(a)
    gemini_agent.list_runs(runs_dir(), a.all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
