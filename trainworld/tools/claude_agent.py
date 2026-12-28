"""Run a Claude Code (Opus/Sonnet) dev agent on a brief in its own worktree, mirroring gemini_agent.py (T-5236).

    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py run <name> --brief <file> [--task T-1234]
        [--tree <tree>] [--new-tree] [--model opus|sonnet|fable] [--account 1|2] [--effort low|medium|high]
        [--game <city|file.save>] [--timeout MIN] [--dry-run]
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py start <name> --brief <file> ...
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py resume <name> [--note "what changed"] [--timeout MIN]
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py list [--all]   (as gemini_agent.py list)
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py stop <name>
    venv\\Scripts\\python.exe trainworld/tools/claude_agent.py say <name> "<text>"

say reaches the worker after a tool call or at turn end. While question.py waits, say answers it.

Invokes `claude -p` inside maps/.tw-trees/<tree> with isolated worker settings (`--setting-sources ""`,
`--settings <run_dir>/worker-settings.json`, `--mcp-config <run_dir>/mcp-empty.json --strict-mcp-config`,
`--disallowedTools`) so workers NEVER inherit `.claude/settings.json` or user-level grants. Mirrors `gemini_agent.py` /
`worker_allowlist.agy_deny_rules()` / `claude_deny_rules()`: the settings allow whole programs (read-only git, typecheck, read-only inspect tools, the
venv's python, node, writes to the worker's scratch folder) and deny git mutations, aws/boto, raw cargo, port 8800, smoke,
MCP, protected docs and the tree's links to shared folders; the `ops/tree_guard.py --worker` PreToolUse hook refuses
writes into shared folders and the orchestrator's jobs inside those programs (`worker_allowlist.claude_refusal`), next to
the `aws/guard.py` hook; with
`--permission-mode acceptEdits` (never `--dangerously-skip-permissions`). Reuses `claude_audit.clean_env` (--account 2
default -> ~/.claude-2) and `gemini_agent` game hosting (--game starts Vite + play.mjs outside claude and stops
them in finally). Saves state and logs under `artifacts/trainworld/claude/agents/` and posts the final reply via
`reports.py add` (kind "claude"). A refusal is the refused call's answer and the session goes on (T-5754); a report that
arrives with unchecked sim/ changes or a draft close-check refusal goes back to the session (--resume) as the next prompt
(gemini_agent.report_held, T-5755). Only the time limit or `stop` ends it: warned first, then at the limit the session
(started with its own --session-id) is ended and resumed with Read, Edit and Write for notes/<task>.md only, no Bash,
for its notes and report until the hard stop (worker_clock.py).
resume continues the session of the latest run of <name> once the orchestrator has cleared what stopped it: the same
tree, model, account, game and run folder, with worker settings built afresh so a new allow rule applies. It stays one run
record (state.json "continued"), so run_history.py counts no new try. It refuses while any process still has the session id
in its command line. stop ends the runner's whole process tree. Stdlib only.
Since 12-09 a Claude builder is a tw-builder subagent of the orchestrator (builder.py), with these same rules; this runner
is the fallback.
"""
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
import question  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import twpaths  # noqa: E402
import win_pin  # noqa: E402
import worker_allowlist  # noqa: E402
import worker_clock  # noqa: E402
import worker_messages  # noqa: E402
import worker_models  # noqa: E402


def trees_dir():
    return twpaths.maps() / ".tw-trees"


def runs_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "claude" / "agents"


MARK = "END OF REPORT"

_GIT_READ_SUBCOMMANDS = ("status", "diff", "log", "show", "blame", "ls-files", "grep")

INSPECT_TOOLS = ("cat", "ls", "head", "tail", "grep", "rg", "wc", "sort", "cut", "diff")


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
        "Bash(npm run check:*)",
        "Bash(npm --prefix trainworld/app run check:*)",
        "Bash(npx tsc --noEmit:*)",
        "Bash(npx --prefix trainworld/app tsc --noEmit:*)",
        "Bash(ruff check:*)",
        # read-only; the hook refuses > and >> and the options that write or run (sort -o, rg --pre)
        *[f"Bash({t}:*)" for t in INSPECT_TOOLS],
    ]
    return allow + worker_allowlist.claude_allow(_tree_name(tree))


def _tree_name(tree):
    """The runner holds the tree as a name or a path under .tw-trees."""
    return Path(tree).name if tree else None


def worker_deny_rules(tree=None):
    """Explicit deny backstops for unattended Claude dev workers (shared deny data + gemini_agent.PROTECTED)."""
    deny = worker_allowlist.claude_deny_rules()
    for p in gemini_agent.PROTECTED:
        deny.append(f"Edit({p})")
        deny.append(f"Write({p})")
        if p not in twpaths.BOOKKEEPING_FILES:
            deny.append(f"Edit({p}/**)")
            deny.append(f"Write({p}/**)")
    for td in sorted(gemini_agent.temp_dirs()):
        cp = _claude_abs_path(td)
        deny.append(f"Edit({cp}/**)")
        deny.append(f"Write({cp}/**)")
    return deny


def worker_hooks(run_dir=None):
    """Only a worker with a runner has a message queue."""
    maps_posix = twpaths.maps().as_posix()
    py_posix = maps_posix + "/venv/Scripts/python.exe"
    hooks = {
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
                        "timeout": 30,   # a timed-out hook lets the call run: room for a slow import under load
                    }
                ],
            },
        ]
    }
    if run_dir is not None:
        command = f'{py_posix} {maps_posix}/trainworld/tools/worker_messages.py hook "{Path(run_dir).as_posix()}"'
        hooks["PostToolUse"] = [{"matcher": ".*", "hooks": [{"type": "command", "command": command, "timeout": 10}]}]
    return hooks


DISALLOWED_TOOLS = ["Agent", "WebFetch", "WebSearch", "NotebookEdit", "PowerShell"]
WRAPUP_TOOLS = ["Read", "Edit", "Write"]

EMPTY_MCP_CONFIG = {"mcpServers": {}}


def worker_settings(tree=None, run_dir=None):
    """Isolated Claude Code settings for an unattended dev worker (never inherits .claude/settings.json)."""
    return {
        "permissions": {
            "allow": worker_allow_rules(tree),
            "deny": worker_deny_rules(tree),
        },
        "disableClaudeAiConnectors": True,
        "enableAllProjectMcpServers": False,
        "hooks": worker_hooks(run_dir),
    }

SYSTEM_PROMPT = (
    "You are an unattended Claude dev worker for Anita's trainworld repository, launched by the orchestrator. "
    "Work only inside your assigned git worktree, leave changes uncommitted, never run aws/commit/push/stash/reset, "
    "and finish with the concise report requested in the prompt."
)

PROMPT = (
    'You are Claude agent "{name}", one of the trainworld orchestrator\'s code agents, running unattended.\n\n'
    + gemini_agent.WORKER_RULES + "\n" + gemini_agent.WORKER_DELETE + "\n"
    + """- Grep `TASKS.md` for your task id rather than reading it; exclude `i18n/` when grepping.
- In Bash, name paths inside your tree from the tree root: no `../` and no `/c/...`. The exceptions take main-tree paths: your scratch-folder scripts, `git -C <another tree> diff|log|show ...` and `git apply [-3] <patch under artifacts/trainworld/>`. Read a file outside your tree (artifacts, the main TASKS.md, data/, other trees) with the Read or Grep tool by its main-tree path.
- Run commands from the tree root without `cd`, and never `cd` before git. No shell variables, `$?`, PIPESTATUS, loops or `sleep`: wait on a log with `node trainworld/checks/wait.mjs <file> <pattern> <seconds>`, and read exit codes from the tool result.
- Run Python as `venv/Scripts/python.exe` (only the venv's python runs; it refuses deletes and writes outside your tree and scratch folder) and checks as `node trainworld/checks/<check>.mjs`. Figure-diff outputs are named `figures-<name>`.
- Files you write go in your scratch folder (your brief names it), never the temp folder or `artifacts/<task>`.
"""
    + gemini_agent.WORKER_STYLE + "\n{game}\n"
    + gemini_agent.WORKER_CORES + "\n"
    + """- TASKS.md, DECISIONS.md, ARCHIVE.md, LINES.md, TODO.md, notes/handoff.md, notes/asks.json, CLAUDE.md/GEMINI.md and
  everything under .claude (skills, hooks, settings) are edited in the main tree only: never change them in your tree,
  not by a script either (it blocks your landing). Give the exact old and new text in your report. Detail goes in trainworld/notes/{note} in your tree (create if needed).
"""
    + gemini_agent.WORKER_REPORT + "\n\nThe brief:\n\n{brief}\n"
)


def worker_prompt(name, tree, tree_name, task, brief, game_text):
    """The worker rules and the brief, as a claude -p worker and a tw-builder (builder.py) get them."""
    return PROMPT.format(name=name, tree=tree, tree_name=tree_name, mark=MARK, brief=brief, game=game_text,
                         note=(task + ".md") if task else "T-xxxx.md", report_lines=reports.REPORT_LINES)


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
    """A worker session: new under session_id, or that conversation resumed. notes_only is the write-up at the time
    limit (T-5577), with the file tools and no Bash."""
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
    effort = effort or worker_models.claude_effort(model)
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


def run_until(cmd, prompt, tree, env, run_dir, until, tick=None,
              out_name="claude.json", err_name="claude-stderr.txt",
              done_check=None, grace=30, on_grace_end=None, before_end_job=None):
    """Run the working session; end its whole process tree early once `until` passes, or after `grace` seconds
    once `done_check()` reports a completed turn with its final message written (returning 0, None like a normal exit).
    `before_end_job` runs once right before `end_tree` or the job kill stops children (e.g. to stop play.mjs cleanly).
    Returns (exit code or None, timed out bool or None). Output goes to out_name and err_name in run_dir."""
    with open(run_dir / out_name, "w", encoding="utf-8") as out, \
            open(run_dir / err_name, "w", encoding="utf-8") as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, cwd=str(tree), env=env, text=True,
                                encoding="utf-8", errors="replace", creationflags=claude_audit.CREATE_NO_WINDOW)
        # as agy's: what the worker started (a Vite, play.mjs serve, Chrome) ends with the session, also when a
        # detached grandchild has lost its parent link, which end_tree's taskkill /T walks
        job = gemini_agent.agy_session._job_for(proc)
        done_at = None
        ended_extra = False

        def stop_extra():
            nonlocal ended_extra
            if not ended_extra and before_end_job is not None:
                ended_extra = True
                before_end_job()

        try:
            try:
                proc.stdin.write(prompt)
                proc.stdin.close()
            except OSError:
                pass
            while True:
                wait_s = 5
                if done_at is not None:
                    left = grace - (time.time() - done_at)
                    if until is not None:
                        left = min(left, until - time.time())
                    wait_s = max(0.1, min(5, left))
                try:
                    return proc.wait(timeout=wait_s), None
                except subprocess.TimeoutExpired:
                    if tick is not None:
                        tick()
                    now = time.time()
                    if done_check is not None:
                        if done_at is None and done_check():
                            done_at = now
                        if done_at is not None:
                            if now - done_at >= grace or (until is not None and now >= until):
                                if proc.poll() is not None:
                                    return proc.returncode, None
                                stop_extra()
                                gemini_agent.end_tree(proc.pid)
                                proc.wait(timeout=60)
                                if on_grace_end is not None:
                                    on_grace_end(now - done_at)
                                return 0, None
                            continue
                    if until is not None and now >= until:
                        stop_extra()
                        gemini_agent.end_tree(proc.pid)
                        proc.wait(timeout=60)
                        return None, True
        finally:
            try:
                stop_extra()
            finally:
                gemini_agent.agy_session._end_job(job)


def _payload(stdout):
    try:
        return json.loads(stdout or "")
    except ValueError:
        return None


def denials(stdout):
    payload = _payload(stdout)
    calls = payload.get("permission_denials") if isinstance(payload, dict) else None
    refused = []
    for call in calls or []:
        if isinstance(call, dict):
            args = call.get("tool_input") or {}
            if isinstance(args, dict):
                args = args.get("command") or args.get("file_path") or args
            refused.append(worker_messages.call_preview(f"{call.get('tool_name', '?')}: {args}"))
    return refused


def parse_result(rc, stdout, stderr):
    """(finished with a report, text, session id, cost, turns) from claude -p --output-format json."""
    payload = _payload(stdout)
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


def _plus(total, more):
    """A session's cost or turns summed over its claude -p calls; None while none reported one."""
    return total if more is None else (total or 0) + more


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


def _summary(tree, minutes, num_turns=None, cost_usd=None, refused=(), undelivered=0, questions=None):
    parts = ["%s files changed in its tree" % _changed_file_count(tree), "%d min" % minutes]
    if num_turns is not None:
        parts.append("%s turns" % num_turns)
    if cost_usd is not None:
        parts.append("$%.4f" % cost_usd)
    parts.extend(worker_messages.footer_parts(refused, undelivered, questions))
    return ", ".join(parts)


def _dry_run(a, tree):
    claude_bin = claude_audit.find_claude("claude")
    brief = Path(a.brief).read_text(encoding="utf-8", errors="replace")
    game_text = gemini_agent.GAME_TEXT.format(what=a.game, port=6100) if a.game else gemini_agent.GAME_NONE
    prompt = worker_prompt(a.name, tree, a.tree, a.task, brief, game_text)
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
        "born": run_history.born(os.getpid()),
        "status": "running",
        "started": gemini_agent.now(),
        "tree": a.tree,
        "task": a.task,
        "model": a.model,
        "account": a.account,
        "effort": a.effort or worker_models.claude_effort(a.model) or None,
        "timeout": a.timeout,
        "game_arg": a.game,
        "banner_task": getattr(a, "banner_task", None),
        "pool": getattr(a, "pool", None),
    }
    changed_before = []
    if a.resume:
        old = gemini_agent.load_json(state_path, {})
        changed_before = old.get("changed")
        state = {**gemini_agent.continued(old, a.note, gemini_agent.now()), "timeout": a.timeout}
        gemini_agent.set_aside(run_dir, len(state["continued"]),
                               ("claude.json", "claude-stderr.txt", "claude-wrapup.json", "claude-perm.json",
                                "claude-perm-stderr.txt", "report.md", question.QUESTION, question.REPLY))
    state["hook"] = True
    gemini_agent.save_json(state_path, state)
    runner_log = open(run_dir / "runner.txt", "a", encoding="utf-8")

    def say(msg):
        runner_log.write("%s %s\n" % (gemini_agent.now(), msg))
        runner_log.flush()

    t0 = time.time()
    text, status = "", "failed"
    refused = []
    session_id, cost_usd, num_turns = state.get("session_id") or "", None, None
    log_path = run_dir / "claude.json"
    before, started = None, False
    notes_before = gemini_agent.rerun_notes(tree, a.task, a.name)

    try:
        brief, game_text = gemini_agent.prepare_run(a, tree, run_dir, state, state_path, say)
        before, started = run_history.tree_snapshot(tree), True
        if a.resume:
            prompt = gemini_agent.resume_prompt(a, game_text, state)
        else:
            prompt = worker_prompt(a.name, tree, a.tree, a.task, brief, game_text)
        settings_path = run_dir / "worker-settings.json"
        mcp_path = run_dir / "mcp-empty.json"
        gemini_agent.save_json(settings_path, worker_settings(tree, run_dir))
        gemini_agent.save_json(mcp_path, EMPTY_MCP_CONFIG)
        session_id = state["session_id"] = session_id or str(uuid.uuid4())   # chosen here so a stopped session can be resumed
        gemini_agent.save_json(state_path, state)
        say("%s claude -p (model=%s, account=%d, timeout=%dm)" % (
            "resuming" if a.resume else "starting", a.model, a.account, a.timeout))

        warn_at, until, stop = worker_clock.times(t0, a.timeout)
        run_env = gemini_agent.worker_env(run_dir, tree, base=claude_audit.clean_env(a.account),
                                          task=a.task, pool=getattr(a, "pool", None), question=run_dir / question.QUESTION,
                                          diagnosis="diagnosis" in state)
        timeout_ms = str((question.WAIT_MIN + 3) * 60 * 1000)
        run_env["BASH_MAX_TIMEOUT_MS"] = timeout_ms
        prompt += "\n" + worker_messages.QUESTION_LINE + f"  Give that Bash call a timeout of {timeout_ms} ms.\n"
        run_env["TW_WORKER_WARN_AT"] = str(warn_at)
        run_env["TW_WORKER_DEADLINE"] = str(until)
        run_env["TW_WORKER_WARNED"] = str(run_dir / "warned.flag")

        def tick():
            gemini_agent.pump_spinning(run_dir, tree, a.name, a.task)
            worker_messages.pump_question(run_dir, state, state_path, a, until, say, runner="claude_agent.py")

        def worker_cmd(resume):
            return build_claude_cmd(claude_bin, a.model, a.effort, settings_path=settings_path, mcp_config_path=mcp_path,
                                    tree=a.tree, session_id=session_id, resume=resume)

        def result(rc, stdout, stderr):
            nonlocal cost_usd, num_turns, session_id
            ok, reply, sid, cost, turns = parse_result(rc, stdout, stderr)
            cost_usd, num_turns, session_id = _plus(cost_usd, cost), _plus(num_turns, turns), sid or session_id
            refused.extend(denials(stdout))
            return ok, reply

        resume_now = a.resume
        holds = []
        timed_out = False
        while True:   # one session: a held report goes back to it as the next prompt (T-5755)
            rc, timed_out = run_until(worker_cmd(resume_now), prompt, tree, run_env, run_dir, until, tick=tick)
            if timed_out:
                break
            say("claude exited %s" % rc)
            out = log_path.read_text(encoding="utf-8", errors="replace")
            err = (run_dir / "claude-stderr.txt").read_text(encoding="utf-8", errors="replace")
            done, text = result(rc, out, err)
            held = done and (reports.report_refusal(text) or gemini_agent.report_held(
                tree, say, state, text=text, run_dir=run_dir, kind="claude"))
            if held:
                say("report held: %s" % held.splitlines()[0])
                holds.append(held)
                if len(holds) >= gemini_agent.MAX_HOLDS:
                    say("report held %d times; ending run" % len(holds))
                    text, done = gemini_agent.held_stop_report(text, held), False
                    break
            elif not done or not worker_messages.unread(run_dir, state):
                break
            if time.time() >= until:   # run_until looks at the time only while a call runs
                timed_out = bool(held)
                break
            parts = worker_messages.deliver(run_dir, state, say, say)
            prompt, resume_now = gemini_agent.followup_prompt(parts, held, done), True
        if timed_out:
            why = worker_clock.limit_reason(a.timeout)
            say("stopping for the write-up: %s" % why)
            note = gemini_agent.notes_file(tree, a.task, a.name)
            wrap_settings = run_dir / "wrapup-settings.json"
            gemini_agent.save_json(wrap_settings, wrapup_settings(note))
            wcmd = build_claude_cmd(claude_bin, a.model, a.effort, settings_path=wrap_settings, mcp_config_path=mcp_path,
                                    session_id=session_id, resume=True, notes_only=True)
            wrap_s = max(60, int(stop - time.time()))
            try:
                wp = subprocess.run(wcmd, input=gemini_agent.wrapup_prompt(why, note), cwd=str(tree), env=run_env,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    timeout=wrap_s, creationflags=claude_audit.CREATE_NO_WINDOW)
                claude_audit.write_utf8(run_dir / "claude-wrapup.json", wp.stdout or wp.stderr)
                say("write-up exited %d" % wp.returncode)
                done, wtext = result(wp.returncode, wp.stdout, wp.stderr)
            except subprocess.TimeoutExpired as ex:
                done, wtext = False, "write-up timed out after %d s: %s" % (
                    wrap_s, _decode_partial(ex.stdout).strip()[-1500:])
            status = "timeout"
            text = wtext if done else "Stopped (%s); the write-up gave no report. %s" % (why, wtext)
        else:
            status = "done" if done else "failed"
        if status == "done" and session_id and worker_messages.permissions_asked("claude", a.name, a.task):
            answer = ""
            try:
                rc, expired = run_until(worker_cmd(True), worker_messages.permissions_prompt(refused), tree, run_env,
                                        run_dir, time.time() + 600, out_name="claude-perm.json",
                                        err_name="claude-perm-stderr.txt")
                if not expired:
                    out = (run_dir / "claude-perm.json").read_text(encoding="utf-8", errors="replace")
                    ok, reply = result(rc, out, "")
                    if ok:
                        answer = _strip_marker(reply, worker_messages.ANS_MARK)
            except OSError as ex:
                say("permissions question failed: %s" % ex)
            text += worker_messages.permissions_section(answer)
    except Exception as ex:
        say("error: %s: %s" % (type(ex).__name__, ex))
        text = text or ("Failed before finishing: %s" % ex)
    finally:
        gemini_agent.close_game(tree, state.get("game"), say)
        gemini_agent.release_cores(a.tree, say)
        state["changed"] = gemini_agent.all_changed(changed_before, run_history.changed_since(tree, before) if started else [])
        minutes = round((time.time() - t0) / 60)
        foot = "(Claude agent %s, %s, tree %s: %s. Log: %s)" % (
            a.name,
            a.model,
            a.tree,
            _summary(tree, minutes, num_turns, cost_usd, refused, len(worker_messages.unread(run_dir, state)),
                     state.get("questions")),
            log_path,
        )
        report, status = gemini_agent.runner_report(text, status, foot, notes_before, tree, a.task, a.name, state, say)
        claude_audit.write_utf8(run_dir / "report.md", report + "\n")
        box = reports.Box(str(twpaths.main()))
        rec = box.add(
            a.name,
            report,
            task=a.task,
            tree=a.tree,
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
        box.announce(rec, status)
        say("report %s, status %s" % (rec["id"], status))
        runner_log.close()

    return 0 if status == "done" else 1


def start(a):
    tree = trees_dir() / a.tree
    if a.dry_run:
        return _dry_run(a, tree)
    return gemini_agent.start_run(a, runs_dir(), __file__, "Claude", ["--account", str(a.account)])


def session_held(session_id, flags=("--session-id", "--resume")):
    """Why the session can't be taken over, or None. A worker that outlived its runner still works in it."""
    procs = handoff.process_lines()
    if procs is None:
        return "the process list can't be read, so its session may still be held; try again"
    sid = session_id.lower()
    pids = [pid for flag in flags
            for pid in handoff.pids_running(procs, f"{flag} {sid}" if flag else sid)]
    if pids:
        return "its session %s is still held by process %s; end that first" % (
            session_id, ", ".join(map(str, sorted(set(pids)))))
    return None


def resume(a):
    return gemini_agent.resume_run(a, runs_dir(), __file__, "Claude", "session_id",
                                   extra=lambda r: ["--account", str(r.get("account", 2))],
                                   held=lambda r: session_held(r["session_id"]))


def stop(a):
    return gemini_agent.stop_runs(runs_dir(), a.name, "claude", "claude.json", "Claude", session="claude")


def _add_claude_args(s):
    s.add_argument("--account", type=int, choices=(1, 2), default=2,
                   help="Claude login account (1: ~/.claude, 2: ~/.claude-2, default 2)")
    s.add_argument("--dry-run", action="store_true", help="print command and prompt info without running claude")


def main():
    a = gemini_agent.parse_agent_cli(
        __doc__, default_model="opus", model_choices=worker_models.MODELS["claude"].values(), add_extra=_add_claude_args,
        say=True,
    )
    if a.cmd in ("start", "run"):
        return start(a) if a.cmd == "start" else run(a)
    if a.cmd == "resume":
        return resume(a)
    if a.cmd == "stop":
        return stop(a)
    if a.cmd == "say":
        return worker_messages.say_cmd(a, runs_dir(), "Claude")
    gemini_agent.list_runs(runs_dir(), a.all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
