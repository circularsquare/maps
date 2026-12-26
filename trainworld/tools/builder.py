"""Claude builders as Agent-tool subagents of the orchestrator (type tw-builder, .claude/agents/tw-builder.md; Anita 12-09:
the orchestrator can message them while they run), with the permissions a claude_agent.py worker has, judged by the same
functions (claude_agent's worker rules, tree_guard.py --worker, worker_allowlist). Run from the maps root:

    venv\\Scripts\\python.exe trainworld/tools/builder.py new <name> --brief <file> --task T-1234 [--tree <tree>] [--new-tree]
        [--model opus|sonnet|fable] [--timeout MIN] [--diagnosis]
        makes the run folder artifacts/trainworld/claude/builders/<name>-<time>/ (state.json, brief.md, prompt.md: the
        worker rules and the brief) and prints the Agent call that starts the builder. tasks.py launch comes first, as
        for any agent.
    builder.py hook     the PreToolUse hook of tw-builder.md, on each of a builder's tool calls (stdin JSON)
    builder.py run <run> -- '<command>'     one Bash call approved by the builder hook
    builder.py close <run> --why "<one line>"     orchestrator records a finished session without SubagentHandback

The hook ties a builder to its run by the "Builder run: <run>" line of the prompt it was started with (read from the top
of its own transcript), and the run to that one agent (agent.txt, written once). Then:
  - Read, Grep, Glob are allowed, as a worker's settings allow them; a builder reads prompt.md first.
  - Bash is judged as a claude_agent.py worker's command would be (tree_guard.refusal with --worker, then Claude Code's
    match of the worker's Bash rules, worker_allowlist.claude_rules_refusal). The launcher supplies the working directory
    and worker environment so auto mode sees the final call.
  - Edit, Write and MultiEdit are allowed inside the tree and its scratch folder only, never through a link to a shared
    folder or into a file a worker doesn't write (worker_allowlist.protected_path).
  - SubagentHandback is held for unchecked sim/ changes or a draft close-check refusal (gemini_agent.report_held).
    A diagnosis is held while sources differ from the start.
  - Time limit (worker_clock.py; clock resets after an allowed SubagentHandback): warned once via additionalContext,
    then at the limit only reads, edits to the run's notes file, and SubagentHandback (warning on diagnosis changes) are
    allowed; at the hard stop only SubagentHandback is allowed (other calls are denied with `continue: false`).
  - Tools that run and write nothing (QUIET_TOOLS) get no decision; every other tool is refused.
Each verdict is a line of the run's guard.log, which the board watch also reads as the builder's sign of life
(tasks.quiet_minutes). Resume and mid-run messages are SendMessage to the builder's agent id; a builder ends with the
orchestrator session that started it.
"""
import argparse
import importlib.util
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import twpaths  # noqa: E402   (the heavier modules load only for a builder's call)
import worker_clock  # noqa: E402
import worker_models  # noqa: E402

AGENT_TYPE = "tw-builder"
RUN_LINE = re.compile(r"^Builder run: ([\w.-]+)[ \t]*$", re.M)
READS = ("Read", "Grep", "Glob")
EDITS = ("Edit", "Write", "MultiEdit")
# Tools that run no command and write nothing of the tree's: the harness decides them as for any subagent.
QUIET_TOOLS = ("TodoWrite", "ToolSearch", "SendMessage", "TaskOutput", "BashOutput", "KillShell", "KillBash", "TaskStop")
LOG = "guard.log"
CLAIM = "agent.txt"
MODELS = tuple(worker_models.MODELS["claude"])
GAME = ("- No game is open for you. To play, start one yourself: node trainworld/checks/play.mjs start <city|file.save> "
        "--port <your Vite port> (it keeps running between your calls), and play.mjs stop it before you report.")


class Refused(Exception):
    pass


def runs_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "claude" / "builders"


def trees_dir():
    return twpaths.maps() / ".tw-trees"


def _hooks_module():
    """.claude/hooks/orchestrator.py of this checkout, which knows where Claude Code keeps a subagent's transcript."""
    path = Path(os.path.abspath(__file__)).parents[2] / ".claude" / "hooks" / "orchestrator.py"
    spec = importlib.util.spec_from_file_location("orchestrator_hooks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def first_prompt(path):
    """The prompt the agent was started with: the first prompt entry at the top of its transcript."""
    import reports
    es = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in itertools.islice(f, 20):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    es.append(e)
    except OSError:
        return ""
    return reports.first_prompt_text(es)


def claim(run, agent_id):
    """The run belongs to the first agent that calls a tool in it: two builders never share one run."""
    p = run / CLAIM
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(agent_id)
        return
    except FileExistsError:
        pass
    owner = p.read_text(encoding="utf-8").strip()
    if owner != agent_id:
        raise Refused(f"run {run.name} is builder {owner}'s; a new builder needs its own run (builder.py new)")


def bound_run(data):
    """(run folder, state, tree) of the builder making this call, or Refused with what the orchestrator should do."""
    agent_id = str(data.get("agent_id") or "")
    if not agent_id:
        raise Refused("the call carries no agent id")
    m = RUN_LINE.search(first_prompt(_hooks_module()._agent_transcript(data)))
    if not m:
        raise Refused("this builder's prompt has no 'Builder run: <run>' line; start builders with the Agent call "
                      "`builder.py new` prints")
    run, state, tree = run_paths(m.group(1))
    claim(run, agent_id)
    return run, state, tree


def valid_name(name):
    return re.fullmatch(r"[\w.][\w.-]*", name or "") and not name.endswith(".")


def child(root, name):
    if not valid_name(name):
        raise Refused(f"invalid builder folder {name!r}")
    path = root / name
    if path.resolve() != root.resolve() / name:
        raise Refused(f"redirected builder folder {path}")
    return path


def run_paths(name):
    run = child(runs_dir(), name)
    state = _read_state(run)
    if state.get("kind") != "builder" or not name.startswith(f"{state.get('name')}-"):
        raise Refused(f"no builder run {run} (builder.py new makes it)")
    tree = child(trees_dir(), state.get("tree"))
    if not (tree / ".git").exists():
        raise Refused(f"its tree {tree} is gone")
    return run, state, tree


def _tree_guard():
    sys.path.insert(0, str(HERE / "ops"))
    import tree_guard
    return tree_guard


def git_bash():
    git = shutil.which("git")
    if git:
        for parent in Path(git).resolve().parents:
            bash = parent / "bin" / "bash.exe"
            if bash.is_file():
                return str(bash)
    raise Refused("Git Bash not found")


def bash_refusal(data, tree, diagnosis=False):
    """Why a claude_agent.py worker on this tree would be refused the command, or None."""
    import claude_agent
    import worker_allowlist
    why = _tree_guard().refusal({**data, "cwd": str(tree)}, True)
    if why:
        return why
    cmd = (data.get("tool_input") or {}).get("command") or ""
    return worker_allowlist.claude_rules_refusal(cmd, claude_agent.worker_allow_rules(tree.name),
                                                 claude_agent.worker_deny_rules(tree.name), diagnosis=diagnosis)


NO_PATHCONV = "MSYS_NO_PATHCONV"


def launcher(run):
    import worker_allowlist
    root = twpaths.maps()
    python = shlex.quote((root / worker_allowlist.VENV_PY).as_posix())
    script = shlex.quote((root / "trainworld/tools/builder.py").as_posix())
    # Only the outer Git Bash must treat the command as opaque, even when it starts with /c/.
    return f"{NO_PATHCONV}=1 {python} {script} run {run.name} -- "


APOSTROPHE = """'"'"'"""


def launch_rule(run):
    return (f"- Every Bash call must use this exact form: {launcher(run)}'git status --short'\n"
            "  Replace only the text inside the single quotes. Keep pipes and && inside. Use double quotes inside, "
            f"or spell a literal apostrophe as {APOSTROPHE}. The launcher starts in your tree.")


def inner_command(raw, run):
    prefix = launcher(run) + "'"
    if not raw.startswith(prefix) or not raw.endswith("'"):
        return None
    body = raw[len(prefix):-1]
    if not body.strip() or "'" in body.replace(APOSTROPHE, "") or "\0" in body:
        return None
    return body.replace(APOSTROPHE, "'")


def check_launch(data, run, tree, diagnosis=False):
    command = inner_command(data["tool_input"]["command"], run)
    if command is None:
        return launch_rule(run)
    inner = {**data, "tool_input": {**data["tool_input"], "command": command}}
    return bash_refusal(inner, tree, diagnosis)


# twpaths.lower_probe does the same for the venv's Python; node has no start-up hook of ours.
NODE_PROBE = re.compile(r"\bnode(\.exe)?\s+(-\S+\s+)*[\"']?\S*%s" % twpaths.SCRATCH, re.I)


def launch(name, command):
    import gemini_agent
    run, state, tree = run_paths(name)
    env = gemini_agent.worker_env(run, tree, task=state.get("task"), diagnosis="diagnosis" in state)
    env.pop(NO_PATHCONV, None)
    flags = subprocess.CREATE_NO_WINDOW | (subprocess.IDLE_PRIORITY_CLASS if NODE_PROBE.search(command) else 0)
    # Windows needs explicit handles here or the nested Git Bash can lose the tool's output pipes.
    return subprocess.run([git_bash(), "-c", command], cwd=tree, env=env, stdout=sys.stdout, stderr=sys.stderr,
                          creationflags=flags).returncode


def _local(path):
    """A file tool's path as Windows reads it, normalised for comparing; None when it isn't absolute."""
    p = str(path or "").replace("\\", "/")
    if re.match(r"/[a-zA-Z]/", p):
        p = p[1] + ":" + p[2:]
    if not re.match(r"[a-zA-Z]:/", p):
        return None
    return os.path.normcase(os.path.normpath(p))


def _under(path, folder):
    """path relative to folder (both from _local), or None when it is outside."""
    root = os.path.normcase(os.path.normpath(str(folder)))
    if path == root:
        return ""
    return path[len(root) + 1:] if path.startswith(root + os.sep) else None


def edit_refusal(data, tree):
    """Why a builder may not write this file, or None: inside its tree (not a protected path) or its scratch folder."""
    import worker_allowlist
    why = _tree_guard().refusal({**data, "cwd": str(tree)}, True)   # the links to shared folders, the bookkeeping docs
    if why:
        return why
    raw = (data.get("tool_input") or {}).get("file_path") or ""
    path = _local(raw)
    if path is None:
        return f"give the file's full path ({raw})"
    rel = _under(path, tree)
    if rel is not None:
        return (f"{raw} is a file a worker doesn't write (bookkeeping docs, .git, .claude, shared folders): say in your "
                "report what should change there") if worker_allowlist.protected_path(rel) else None
    if _under(path, _local(worker_allowlist.scratch_dir(tree.name))) is not None:
        return None
    return f"{raw} is outside your tree {tree} and your scratch folder {worker_allowlist.scratch_dir(tree.name)}"


def _parse_local(s):
    try:
        return time.mktime(time.strptime(str(s or ""), "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None


def _session_lines(run):
    """guard.log lines since the last `SubagentHandback allow`, plus whether there was one."""
    try:
        lines = (run / LOG).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], False
    handback_idx = None
    for i, line in enumerate(lines):
        parts = line.split(None, 4)
        if len(parts) >= 4 and parts[2] == "SubagentHandback" and parts[3] == "allow":
            handback_idx = i
    return (lines[handback_idx + 1:], True) if handback_idx is not None else (lines, False)


def _session_start(lines, had_handback, state, now):
    """Epoch seconds when the current builder session began: first guard.log line after the last
    `SubagentHandback allow` (or `now` if that handback is the last line, i.e. first call after resume),
    else state['started']."""
    if had_handback:
        for line in lines:
            t = _parse_local(line[:19])
            if t is not None:
                return t
        return now
    return _parse_local(state.get("started"))


STALE_GRACE_S = 10 * 60   # grace past worker_clock hard stop before a handback-less builder counts as dead


def _read_state(run):
    try:
        return json.loads((Path(run) / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def session_open(run, state=None, now=None):
    """Whether a builder run has an open session (no SubagentHandback allow yet, or guard.log lines after the last one),
    bounded by its worker_clock hard stop + grace so a crashed builder cannot block finish/land forever."""
    run = Path(run)
    lines, had_handback = _session_lines(run)
    if had_handback and not lines:
        return False
    state = _read_state(run) if state is None else state
    now = time.time() if now is None else now
    start = _session_start(lines, had_handback, state, now)
    if start is not None:
        limit = state.get("timeout") or worker_clock.LIMIT_MIN
        _, _, stop_at = worker_clock.times(start, limit)
        if now >= stop_at + STALE_GRACE_S:
            return False
    return True


def last_life(run, state=None):
    """Epoch seconds of guard.log's last timestamped line, else state['started'] (None if neither parses)."""
    run = Path(run)
    try:
        lines = (run / LOG).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines):
        t = _parse_local(line[:19])
        if t is not None:
            return t
    state = _read_state(run) if state is None else state
    return _parse_local(state.get("started"))


def _clock_phase(run, state, now=None):
    """(phase, limit_min, limit_epoch) for this session: 'work', 'warn', 'wrap-up', or 'stop'.
    'warn' is returned only until guard.log records a 'time warning' line in the current session."""
    limit = state.get("timeout")
    if not limit or limit <= 0:
        return "work", None, None
    now = time.time() if now is None else now
    lines, had_handback = _session_lines(run)
    start = _session_start(lines, had_handback, state, now)
    if start is None:
        return "work", None, None
    warn_at, limit_at, stop_at = worker_clock.times(start, limit)
    if now >= stop_at:
        return "stop", limit, limit_at
    if now >= limit_at:
        return "wrap-up", limit, limit_at
    if now >= warn_at and not any(" time warning" in ln for ln in lines):
        return "warn", limit, limit_at
    return "work", limit, limit_at


def read_refusal(data):
    """Why a builder may not Read, Grep or Glob this target, or None: never the orchestrator's inbox folder."""
    import inbox
    ti = data.get("tool_input") or {}
    idir = _local(inbox.inbox_dir())
    maps = _local(twpaths.maps())
    for key in ("file_path", "path", "pattern", "glob"):
        raw = str(ti.get(key) or "")
        if not raw:
            continue
        if inbox.INBOX_DIR_NAME in raw.replace("\\", "/").lower() or (key == "glob" and "inbox-" in raw.lower()):
            return f"{raw} is inside the orchestrator's inbox folder, which workers may not read"
        loc = _local(raw)
        if loc and idir and (_under(loc, idir) is not None or (_under(idir, loc) is not None and (not maps or _under(loc, maps) is None))):
            return f"{raw} is inside the orchestrator's inbox folder, which workers may not read"
    return None


def judge(data, log):
    """(decision, reason, optional warning and stop flag) for a builder's call, None for no decision (and for anyone else's call)."""
    if data.get("agent_type") != AGENT_TYPE:
        return None
    name = str(data.get("tool_name") or "")
    ti = data.get("tool_input") or {}
    import reports
    if reports.delivery_kind(name, ti):
        if why := reports.report_refusal(ti.get("message", "")):
            return "deny", why
    if name in QUIET_TOOLS:
        return None
    if name in READS:
        why = read_refusal(data)
        if why:
            return "deny", f"Refused: {why}."
    try:
        run, state, tree = bound_run(data)
    except Refused as e:
        if name in READS:   # reads need no tree, and its first read is the prompt file that ties it to one
            return "allow", ""
        if name == "SubagentHandback":   # a builder started wrong can still say so
            return None
        return "deny", f"Refused: {e}."
    log.append(run)
    try:
        import gemini_agent
        gemini_agent.pump_spinning(run, tree, state.get("name") or run.name, state.get("task"))
    except Exception as e:  # noqa: BLE001 (must never change or block a builder verdict)
        write_log(run, f"pump_spinning failed ({type(e).__name__}: {e})")
    now_t = time.time()
    phase, limit, limit_at = _clock_phase(run, state, now_t)
    expired = phase in ("stop", "wrap-up")
    if name == "SubagentHandback":
        import gemini_agent
        if expired and "diagnosis" not in state:
            return "allow", ""
        held = gemini_agent.report_held(tree, lambda m: write_log(run, f"report gate: {m}"), state,
                                        text=ti.get("message"), run_dir=run, kind="claude")
        verdict = ("allow", "")
        if held:
            prior = sum(1 for ln in _session_lines(run)[0] if " report held: " in ln)
            write_log(run, f"report held: {held.splitlines()[0]}")
            if expired or prior + 1 >= gemini_agent.MAX_HOLDS:
                write_log(run, f"report held {prior + 1} times; allowing handback")
                message = gemini_agent.held_stop_report(ti.get("message"), held, expired=expired)
                return "allow", "", None, False, {**ti, "message": message}
            verdict = ("deny", gemini_agent.held_prompt(held))
    elif phase == "stop":
        return "deny", "the run's hard stop has passed: call SubagentHandback now with what you have", None, True
    elif phase == "wrap-up":
        if name in READS:
            return "allow", ""
        import gemini_agent
        note = gemini_agent.notes_file(tree, state.get("task"), state.get("name"))
        if name in EDITS and (p := _local(ti.get("file_path"))) and p == _local(note):
            why = edit_refusal(data, tree)
            return ("deny", f"Refused: {why}.") if why else ("allow", "")
        return "deny", gemini_agent.wrapup_prompt(worker_clock.limit_reason(limit), note)

    elif name in READS:
        verdict = ("allow", "")
    elif name == "Bash":
        import worker_allowlist
        why = check_launch(data, run, tree, diagnosis="diagnosis" in state)
        if why and not why.endswith(worker_allowlist.COPY_COMMAND):
            why += ". Don't work around it: stop and say which command and why you need it."
        verdict = ("deny", why) if why else ("allow", "")
    elif name in EDITS:
        why = edit_refusal(data, tree)
        verdict = ("deny", f"Refused: {why}.") if why else ("allow", "")
    else:
        verdict = ("deny", f"Refused: {name} is not a builder's tool (builder.py QUIET_TOOLS lists the ones that run nothing).")

    if phase == "warn":
        import gemini_agent
        note = gemini_agent.notes_file(tree, state.get("task"), state.get("name"))
        write_log(run, "time warning")
        return (*verdict, worker_clock.warning((limit_at - now_t) / 60, limit_at, note))
    return verdict


def write_log(run, text, *, required=False):
    try:
        with open(run / LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))} {text}\n")
    except OSError:
        if required:
            raise


def _summary(data, run):
    ti = data.get("tool_input") or {}
    what = ti.get("command") or ti.get("file_path") or ti.get("pattern") or ""
    if data.get("tool_name") == "Bash":
        what = inner_command(str(what), run) or what
    return " ".join(str(what).split())[:200]


def hook():
    # Fail closed for a builder: its calls are judged here and nowhere else (the orchestrator's auto mode would allow
    # what no worker may run), so a call this hook can't read or check is refused, unlike orchestrator.py's hooks, which
    # fail open. tw-builder.md also sets onFailure: block, for a crash or a timeout. Anyone else's call gets no decision.
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except ValueError as e:
        print(json.dumps(_out("deny", f"builder.py hook could not read the call ({e}); retry it")))
        return 0
    runs = []
    try:
        verdict = judge(data, runs)
    except Exception as e:
        if data.get("agent_type") != AGENT_TYPE:
            return 0
        verdict = ("deny", f"builder.py hook could not check this call ({type(e).__name__}: {e}); retry it, or tell "
                           "the orchestrator")
    if runs:
        write_log(runs[0], f"{data.get('tool_name')} {verdict[0] if verdict else '-'} {_summary(data, runs[0])}"
                           + (f" | {verdict[1][:300]}" if verdict and verdict[0] == "deny" else ""))
    if verdict:
        print(json.dumps(_out(*verdict)))
    return 0


def _out(decision, reason, context=None, stop=False, updated=None):
    out = {"hookEventName": "PreToolUse", "permissionDecision": decision}
    if reason:
        out["permissionDecisionReason"] = reason
    if context:
        out["additionalContext"] = context
    if updated is not None:
        out["updatedInput"] = updated
    res = {"hookSpecificOutput": out}
    if stop:
        res["continue"] = False
        res["stopReason"] = reason
    return res


def agent_prompt(run, tree):
    """The Agent call's prompt: short, as the orchestrator writes it out; prompt.md holds the rest."""
    return (f"Builder run: {run.name}\nTree: {Path(tree).as_posix()}\n"
            f"Read {(run / 'prompt.md').as_posix()} first: it holds your worker rules and your brief.")


def new(a):
    import claude_agent
    import gemini_agent
    tree = child(trees_dir(), a.tree)
    if why := gemini_agent.tree_unready(tree, refresh=True, new_tree=a.new_tree):
        print(why)
        return 1
    run = child(runs_dir(), f"{a.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    run.mkdir(parents=True)
    state = {"name": a.name, "kind": "builder", "started": gemini_agent.now(), "tree": a.tree, "task": a.task,
             "model": a.model, "timeout": getattr(a, "timeout", worker_clock.LIMIT_MIN)}
    state_path = run / "state.json"
    prep = argparse.Namespace(new_tree=a.new_tree, tree=a.tree, task=a.task, name=a.name, model=a.model, brief=a.brief,
                              game=None, timeout=None, diagnosis=getattr(a, "diagnosis", False))
    brief, _ = gemini_agent.prepare_run(prep, tree, run, state, state_path, lambda m: write_log(run, m))
    with open(run / "prompt.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(claude_agent.worker_prompt(a.name, tree, a.tree, a.task, brief, launch_rule(run) + "\n" + GAME))
    gemini_agent.save_json(state_path, state)
    effort = worker_models.claude_effort(a.model)
    print(f"Builder run {run}. Start it with the Agent tool:\n"
          f"  subagent_type: {AGENT_TYPE}\n  model: {a.model}\n" + (f"  effort: {effort}\n" if effort else "")
          + f"  description: {a.name}: {a.task or 'no task'}\n"
          "  prompt:\n" + "".join(f"    {line}\n" for line in agent_prompt(run, tree).splitlines())
          + "Message it while it runs, or resume it once it has stopped, with SendMessage to the agent id the call returns.")
    return 0


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:2] == ["hook"]:
        return hook()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("name")
    n.add_argument("--brief", required=True)
    n.add_argument("--task")
    n.add_argument("--tree")
    n.add_argument("--new-tree", action="store_true")
    n.add_argument("--diagnosis", action="store_true")
    n.add_argument("--model", default="opus", type=worker_models.worker_model, choices=MODELS)
    n.add_argument("--timeout", type=int, default=worker_clock.LIMIT_MIN)
    sub.add_parser("hook")
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("command")
    c = sub.add_parser("close")
    c.add_argument("run")
    c.add_argument("--why", required=True)
    a = ap.parse_args()
    try:
        if a.cmd == "run":
            return launch(a.run, a.command)
        if a.cmd == "close":
            run, _, _ = run_paths(a.run)
            if not a.why.strip() or a.why.splitlines() != [a.why]:
                ap.error("--why must be one nonempty line")
            write_log(run, f"SubagentHandback allow orchestrator close: {a.why.strip()}", required=True)
            return 0
        a.tree = a.tree or a.name
        if not valid_name(a.name):
            ap.error("invalid builder name")
        if not Path(a.brief).is_file():
            ap.error(f"no brief file at {a.brief}")
        return new(a)
    except (OSError, Refused, RuntimeError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
