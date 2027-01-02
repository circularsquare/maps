"""Run a Gemini code agent (Antigravity CLI, agy) on a brief in its own worktree, the way a Claude subagent works (T-4252).

    venv\Scripts\python.exe trainworld/tools/gemini_agent.py start <name> --brief <file> [--task T-1234] [--tree <tree>]
        [--new-tree] [--timeout MIN] [--model neon|carbon|hydrogen|helium] [--effort low|medium|high] [--trial]
        [--game <city|file.save>] [--diagnosis]
    --diagnosis allows temporary prints and named reruns in a failed build's tree, with a source comparison at report.
    venv\Scripts\python.exe trainworld/tools/gemini_agent.py resume <name> [--note "what changed"] [--timeout MIN]
    venv\Scripts\python.exe trainworld/tools/gemini_agent.py say <name> "message"   (also answers a waiting question)
    venv\Scripts\python.exe trainworld/tools/gemini_agent.py list [--all]
    venv\Scripts\python.exe trainworld/tools/gemini_agent.py stop <name>

resume continues the conversation of the latest run of <name> (as the write-up does, agy --conversation) in the same tree,
model, effort, game and run folder, with the note as what changed (review findings, a new allow rule); one run record, so
no new try (claude_agent.py resume works the same way).

say appends a message to <run dir>/messages.jsonl for a live run (status running and its runner process alive); the runner delivers
unread messages as soon as the current tool call ends (interrupting the turn and continuing the same conversation) or at a turn
end / before taking a report, without counting them as nudges. Messages still unread when the run ends appear in the report
footer, and list shows "N unread".

A worker can also ask a question mid-run with `question.py '<question>'` (T-6014): it writes question.json and waits on
reply.json while the runner's 5-second stop_check sends `[question, automatic]` to the orchestrator's inbox and turns
the next `say` (within 15 minutes, or 3 minutes before wrap-up) into the reply.

list shows live runs and runs started in the last 24 h (local time), oldest first; a "running" run whose runner process is
gone shows as dead?. --all lists every run.

start returns at once and the run goes on detached (agy, up to --timeout minutes; warned, then notes and report only,
then stopped; worker_clock.py). Its tree is
maps/.tw-trees/<tree> (default: the name), made with agent-tree.mjs when --new-tree is given. With --task it marks
the task on the board (tasks.py start). The run claims no cores of its own (T-5048): agent_cargo.py and the checks claim
for what they run, the --game test game too (checks/cores.mjs).
A refusal (a command rule, agent_cargo.py's gates) is the refused call's answer and the session goes on (T-5754); a
report that arrives while sim/ changed since its last passing compile check (agent_cargo.py checked) goes back to the same
session as a message (T-5755). Only the time limit or `stop` ends a session: warned first, then at the limit the same
conversation is resumed as trainworld-scribe (file tools for notes/<task>.md only, no commands) for its notes and report
until the hard stop (worker_clock.py).
The report, the agent's final answer (the last agent_response step in agy.log, without interim lines) plus one footer line
(files changed, refused calls, log), lands in the agent report inbox (reports.py, kind "gemini") and is announced as a
`[report, automatic]` message; a run that fails or times out reports that too. Everything agy printed is in
artifacts/trainworld/gemini/agents/<name>-<time>/agy.log (agy's own log beside it; steps.txt lists each tool call).
For the first runs (notes/agent-rounds.json, her 11-25) the same conversation is then asked which permissions
it lacked or didn't need, and the answer goes in the report under "Permissions"; --trial runs ask but don't count.

A game (T-4261, --game): agy and everything a tool call starts sit in a job object that is killed when the call ends, so an
agent can't keep a Vite or a play.mjs game alive between calls. With --game the runner (outside that job) starts the tree's
Vite (checks/dev-nowatch.mjs, a free port in 6100-6199) and `play.mjs start <game> --port P --idle <timeout>` before
the session, tells the agent in its prompt (port; use play.mjs do|sim|edits|reload|status|sleep only), and in its finally (a failure or
timeout too; `stop` does it after killing the runner) runs `play.mjs stop --port P` and ends the Vite's process tree, the
pids and port recorded in state.json, nothing broader. If the game can't be opened the agent is told and works without.
The runner dying hard leaves the game to its --idle stop. Quoted arguments pass the command rules (agy_session.ARG: "..."
without $ or backtick, '...'): git grep -e "a" -e "b", git grep -E "a|b", play.mjs do '<js>'; an unquoted | ; & ( ) { } is
still refused. Trees, runs, venv and cores.py are the main maps root's (tools/twpaths.py), also from a worktree's copy of
this file.

What the agent can do (agy 1.5 on Windows 10, which has no terminal sandbox):
- Its tools are only those of the custom agent trainworld-coder (written to ~/.gemini/config/agents/ each run): read,
  write and edit files, run a command. No subagents, browser, web search, MCP or scheduling.
- Commands: only those matching an allow rule in settings.json of its run (git status/diff/log/show/blame/ls-files/
  grep, Get-ChildItem, the typecheck, node trainworld/checks/<x>.mjs, and the Python commands in worker_allowlist.py,
  shared with claude_agent.py), one per call, no chaining or redirection. Anything else is refused by agy, and deny
  rules (worker_allowlist.agy_deny_rules: git commit, push, stash, reset, checkout and the like, aws, taskkill, tools/ops
  but bench_hold.ps1, tools/aws, smoke, 8800) also beat the global grants in ~/.gemini/config/config.json. agent-tree.mjs is not denied
  there, and a global grant allows it whole, so agent-tree.mjs itself checks worker commands
  (workerRefusal, TW_WORKER_RUN). Refused in the git
  reads too (T-4404, also as abbreviations and with quotes inside): -O / --open-files-in-pager (runs a program),
  --output (writes a file), --ext-diff and --textconv (run a configured driver), --no-index (reads anywhere), and any
  option before the subcommand (-c, --config-env, -C, --exec-path, --git-dir, --work-tree, -p).
- File writes: inside its tree and its scratch folder only (not through the tree's links to the main tree's data,
  node_modules, venv and artifacts, which PROTECTED denies by name; anywhere else agy asks and print mode refuses), and
  not to TASKS, DECISIONS, ARCHIVE, LINES, TODO, the handoff, asks.json, the CLAUDE.md and GEMINI.md files, .git,
  .agents, .codex or .claude, nor the temp folder.
Not enforced: an allowed command runs whatever the tree holds, so an agent that edits a check, package.json or build.rs
can run anything as Anita's user. The rules in GEMINI.md and trainworld/CLAUDE.md are asked, not enforced.
"""
import argparse
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TextIO

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import agent_cargo  # noqa: E402
import agent_tokens  # noqa: E402
import brief  # noqa: E402
import agy_session  # noqa: E402
import git_rm_guard  # noqa: E402
import handoff  # noqa: E402
import inbox  # noqa: E402
import question  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402
import twpaths  # noqa: E402
import win_pin  # noqa: E402
import worker_allowlist  # noqa: E402
import worker_clock  # noqa: E402
import worker_messages  # noqa: E402
import worker_models  # noqa: E402
from worker_messages import (  # noqa: E402
    INTERRUPTED, MESSAGE_PROMPT, _waiting_question, deliver, load_json, now, pump_question, runs_in,
    save_json, task_pool, unread,
)
from worker_messages import MESSAGES as MESSAGES, messages as messages  # noqa: E402

TW = HERE.parent


def trees_dir():
    return twpaths.maps() / ".tw-trees"


def runs_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "gemini" / "agents"


UI_KIND = "UI, text, CSS"
GAME_DEFAULT_KINDS = (UI_KIND, "App logic", "Edit speed")
MARK = "END OF REPORT"
AGENT = "trainworld-coder"
TOOLS = ["view_file", "write_to_file", "replace_file_content", "run_command", "command_status"]
AGENT_BODY = """You are a code agent working unattended in a git worktree of Anita's maps repository, for the trainworld
orchestrator. Follow the worker rules and command limits in the user prompt. Work carefully, change only what the task
needs, and finish with the report asked for."""
PROTECTED = [*twpaths.BOOKKEEPING, *worker_allowlist.JUNCTIONS]


def temp_dirs():
    """Every Claude scratchpad sits in the temp folder, which agy lets any agent write to unless denied."""
    dirs = {Path(tempfile.gettempdir()).resolve().as_posix()}
    if os.environ.get("LOCALAPPDATA"):
        dirs.add((Path(os.environ["LOCALAPPDATA"]) / "Temp").as_posix())
    return dirs


def settings(tree=None, diagnosis=False):
    """agy settings for the worker on the tree named `tree` (a name, as --tree takes it)."""
    SAFE, SEP, ARG = agy_session.SAFE, agy_session.SEP, agy_session.ARG
    # agy resolves junctions before matching. Deny the local parent instead so the link's target
    # stays outside the workspace with just the worker's own scratch grant.
    protected = [trees_dir().joinpath(tree, "artifacts").as_posix() if tree and p == "artifacts/trainworld" else p
                 for p in PROTECTED]
    return {
        "agentMode": "accept-edits",
        "toolPermission": "request-review",
        "permissions": {
            "allow": agy_session.read_rules() + [git_rm_guard.agy_allow_rule(),
                r"command(regex:npm run check --prefix trainworld%sapp)" % SEP,
                *worker_allowlist.agy_allow(SEP, ARG, tree),
                *worker_allowlist.agy_write(tree),
                *worker_allowlist.agy_more_allow(SEP, ARG),
                *worker_allowlist.agy_checks(SEP, SAFE, tree),
                *worker_allowlist.agy_tree_allow(SEP, tree),
                # play.mjs calls are JS in quotes: do 'act.camera([1,2], 3)' (T-4261)
                r"command(regex:node trainworld%schecks%splay\.mjs( %s*)?)" % (SEP, SEP, ARG),
                "read_file(%s)" % twpaths.maps().as_posix(),
            ],
            "deny": worker_allowlist.agy_deny_rules(agent_tree=False, ops_deny=False)
                    + git_rm_guard.agy_deny_rules() + [r"command(regex:cargo( .*)?)"]
                    + worker_allowlist.agy_deny()
                    + (["command(regex:%s)" % worker_allowlist.DIAGNOSIS_OTHER_TESTS] if diagnosis else [])
                    + ["write_file(%s)" % p for p in sorted(temp_dirs()) + protected],
        },
    }


WORKER_RULES = """Worker rules (your brief says how you get `trainworld/CLAUDE.md`; read `SPEC.md`, `docs/` and `wiki/` only on demand, for what your task touches):
- Verify before claiming: only report file paths, symbols, behaviour, and test/command results you directly observed after your final edit.
- Your working directory is your own git worktree, {tree} (branch tw/{tree_name}). Edit files only inside it and leave changes uncommitted (the orchestrator lands them). Before editing, check `git status` and leave other agents' files alone.
- Never commit, push, stash, reset, checkout, `git clean`, or run `aws` / anything reaching an AWS account.
""" + f"- Copy a file or folder from maps or temp with `{worker_allowlist.COPY_COMMAND}` (existing parent, no overwrite or merge)."

WORKER_STYLE = """- One copy per rule; comments only for *why* (not *what* or history); nothing may open a window on Anita's screen (`CREATE_NO_WINDOW` / `windowsHide: true`).
- Before adding or changing text a player reads, read `trainworld/docs/text-style.md`; before a changelog item, `trainworld/docs/changelog-style.md`."""

WORKER_DELETE = ("- Use `git rm trainworld/<file>` for a committed file and "
                 "`node trainworld/checks/agent-tree.mjs delete {tree_name} trainworld/<file> ...` for untracked files you added.")

WORKER_CORES = (
    "- Cargo runs, checks and the test game claim their cores when they run, and wait until the computer has room. "
    "Nobody reserves cores. For the pipeline or a script that starts its own browser, claim by hand under your tree's name: "
    "`venv/Scripts/python.exe cores.py claim <1-8> {tree_name}`, then `release {tree_name}`. Don't run tasks.py or handoff.py."
)
WORKER_REPORT = """- When you're done, reply with your report: {report_lines} (what you changed and where, check results, every in-game
  string you added or changed as old -> new, anything for Anita). End the reply with the line {mark}."""

PROMPT = (
    'You are Gemini agent "{name}", one of the trainworld orchestrator\'s code agents, running unattended.\n\n'
    + WORKER_RULES + "\n" + WORKER_DELETE + "\n"
    + "- Grep `TASKS.md` for your task id rather than reading it; exclude `i18n/` when grepping (`git grep ... -- ':!trainworld/app/src/i18n'`).\n"
    + WORKER_STYLE + "\n\n"
    + """This run:
- These commands run, one per call (no chaining with ; && |, no redirection), from the working directory:
    git status | diff | log | show | blame | ls-files | grep, with arguments (git grep is your search)
    Get-ChildItem (or ls, dir) to list folders; read files with your file tool
    npm run check --prefix trainworld/app        (the typecheck)
{py_commands}
    node trainworld/checks/<check>.mjs ...       (a Vite of your own on a port in 6100-6199, never 8800)
  Search for alternatives with several -e patterns or one pattern in double quotes: git grep -n -e "a" -e "b" dir/,
  git grep -n -E "a|b" dir/ (single quotes work too; a | outside quotes is a pipe and is refused).
  Anything else is refused, and a refused command ends your turn; you will be told to carry on.
""" + worker_messages.QUESTION_LINE + """{game}
"""
    + WORKER_CORES + "\n"
    + """- The file tools can't write to TASKS.md, DECISIONS.md, ARCHIVE.md, LINES.md, TODO.md, notes/handoff.md,
  notes/asks.json, the CLAUDE.md and GEMINI.md files or anything under .claude: say in your report what should change
  there. Detail goes in trainworld/notes/{note} in your tree (create if needed).
"""
    + WORKER_REPORT + "\n\nThe brief:\n\n{brief}\n"
)


def hidden():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def sh(cmd, cwd=None, timeout=600):
    r = subprocess.run(cmd, cwd=str(cwd or twpaths.maps()), capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, **hidden())
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def end_tree(pid):
    """End pid and every process descended from it (by parent pid, never by name). Killing a runner alone leaves its
    agent working (T-5694)."""
    return sh(["taskkill", "/F", "/T", "/PID", str(pid)], timeout=60)


def final_reply(log_path, res, marker):
    """The last agent_response step carrying marker in agy.log, so interim tool-call lines stay out of the report."""
    steps = []
    by_idx = {}
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("## ") and " user message " in line:
                    by_idx = {}
                    continue
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "step_update":
                    s = ev.get("step_update") or {}
                    if s.get("step_type") == "agent_response" and s.get("text_delta"):
                        idx = s.get("step_index")
                        if idx not in by_idx:
                            by_idx[idx] = len(steps)
                            steps.append([])
                        steps[by_idx[idx]].append(s["text_delta"])
                elif ev.get("event") == "result":
                    by_idx = {}
    except OSError:
        pass
    for chunks in reversed(steps):
        body = "".join(chunks)
        i = body.rfind(marker)
        if i >= 0:
            return body[:i].rstrip()
    return agy_session.reply_text(res, marker)


def _refused_calls(sess):
    return [step["args"] for step in sess.refused()] if sess else []


def summary(sess, tree, minutes, undelivered=0, questions=None):
    code, out = sh(["git", "-C", str(tree), "status", "--short"])
    changed = len([l for l in out.splitlines() if l.strip()]) if code == 0 else "?"
    parts = ["%s files changed in its tree" % changed, "%d min" % minutes, "%d turns" % (sess.turns if sess else 0)]
    parts.extend(worker_messages.footer_parts(_refused_calls(sess), undelivered, questions))
    return ", ".join(parts)


GAME_TEXT = """- A game is open for you: {what}, paused, on :{port}, in a Vite and a headless Chrome that this run started outside your\n  tool calls and stops when you finish. Use only play.mjs do | sim | edits | reload | status | sleep, with calls in quotes (one game\n  in your tree, so --port is optional). Don't run play.mjs start, stop or serve, or your own Vite for it: a process you\n  start in a tool call ends with the call. For another city or save, or to pick up your latest edits, use play.mjs reload [<city|file.save>].\n  Use play.mjs sleep to give cores back until reload. Unsaved edits are lost.\n  UI games start with 1 core, others with 3. Use play.mjs reload --cores 1 to wait for less or --cores 3 for trips. Changing a queued count goes to the back.\n  Check play.mjs status. For stale code or a failed load, restart your Vite and page with\n  node trainworld/checks/play.mjs reload --fresh. If the game fails, keep working and report what you could not check."""
GAME_NONE = "- No game is open for you. A process you start in a tool call ends with the call, so play.mjs can't keep a game here."
GAME_FAILED = "- A game could not be opened for you (" + "{err}" + "). Work without one and say so in your report."


def play_dir():
    return Path(tempfile.gettempdir()) / "tw-play"


def free_port():
    """A port in 6100-6199 that nothing listens on and no play.mjs game has a state file for."""
    base = random.randrange(100)
    for i in range(100):
        port = 6100 + (base + i) % 100
        if (play_dir() / ("%d.json" % port)).exists():
            continue
        busy = False
        for host, fam in (("127.0.0.1", socket.AF_INET), ("::1", socket.AF_INET6)):
            try:
                with socket.socket(fam, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    busy = busy or s.connect_ex((host, port)) == 0
            except OSError:
                pass
        if not busy:
            return port
    raise RuntimeError("no free port in 6100-6199")


def _play_error(out, vite_log):
    """First line of play.mjs output (the actual failure reason, not truncated from the tail) plus any Vite client error."""
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
    head = lines[0][:240] if lines else "(no output)"
    vite_err = ""
    try:
        raw = Path(vite_log).read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        hits = [ln.strip() for ln in raw.splitlines() if "[Unhandled error]" in ln or "[console.error]" in ln]
        if hits:
            vite_err = " | vite: " + hits[0][:200]
    except OSError:
        pass
    return (head + vite_err)[:400]


def _resolve_game(tree, what):
    """Resolve a .save path against tree and the maps root; a bare name like T-007-real-nyc.save is a kept test save."""
    if not what or not what.lower().endswith(".save"):
        return what
    p = Path(what)
    if p.is_absolute():
        return str(p)
    maps = twpaths.maps()
    candidates = [tree / what, maps / what]
    if len(p.parts) == 1:
        candidates.append(maps / "artifacts" / "trainworld" / "saves" / what)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    return what


def open_game(tree, what, timeout_min, run_dir, say, banner_task=None, *, brief=""):
    """T-4261: agy's job object ends everything a tool call starts, so the harness (outside that job) starts the agent's Vite
    and its play.mjs game, and close_game stops them. Returns the cleanup record and worker instructions."""
    target = _resolve_game(tree, what)
    port = free_port()
    vite_log = run_dir / "vite.log"
    with open(vite_log, "w", encoding="utf-8") as log:
        vite = subprocess.Popen(["node", str(tree / "trainworld" / "checks" / "dev-nowatch.mjs"), str(port), "--hosted"], cwd=str(tree),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                creationflags=0x08000000 | 0x200)   # CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP
    game = {"port": port, "vite_pid": vite.pid, "vite_born": run_history.born(vite.pid)}
    say("vite pid %d on :%d" % (vite.pid, port))
    try:
        t0 = time.time()
        while True:
            if vite.poll() is not None:
                raise RuntimeError("Vite exited (%s); see vite.log" % vite.returncode)
            try:
                urllib.request.urlopen("http://localhost:%d/" % port, timeout=5).close()
                break
            except Exception:
                if time.time() - t0 > 120:
                    raise RuntimeError("Vite not answering after 120 s")
                time.sleep(1)
        cmd = ["node", "trainworld/checks/play.mjs", "start", target, "--port", str(port),
               "--idle", str(timeout_min), "--timeout", "150", "--vite-pid", str(vite.pid)]
        if agent_tokens.kind_of(brief) == UI_KIND:
            cmd += ["--cores", "1"]
        if banner_task:
            cmd += ["--banner-task", banner_task]
        code, out = sh(cmd, cwd=tree, timeout=240)
        summary_out = out.partition("\n")[0].strip()[:240] or "(no output)"
        say("play.mjs start: exit %d %s" % (code, summary_out))
        loading = re.match(r"still loading after \d+ s\b", summary_out)
        if code != 0 or not (summary_out.startswith("ready:") or loading):
            raise RuntimeError("play.mjs start: " + _play_error(out, vite_log))
    except Exception:
        close_game(tree, game, say)
        raise
    instructions = GAME_TEXT.format(what=what, port=port)
    if banner_task:
        instructions += "\n  Its opening banners are covered by %s." % banner_task
    if loading:
        instructions += "\n  The game is still loading. Your first play.mjs do or reload call waits for it."
    return game, instructions


def _stop_play(tree, port, say):
    try:
        code, out = sh(["node", "trainworld/checks/play.mjs", "stop", "--port", str(port)], cwd=tree, timeout=90)
        say("play.mjs stop :%d: exit %d %s" % (port, code, out.strip()[-200:]))
        return code == 0
    except Exception as ex:
        say("play.mjs stop :%d failed: %s" % (port, ex))
        return False


def tree_game_ports(tree, say=None):
    """Ports of open play.mjs games belonging to `tree`, via `play.mjs status` (which verifies each PID)."""
    pdir = play_dir()
    if not pdir.is_dir() or not any(pdir.glob("*.json")):
        return []
    try:
        code, out = sh(["node", "trainworld/checks/play.mjs", "status"], cwd=tree, timeout=60)
    except Exception as ex:
        if say:
            say("play.mjs status failed: %s" % ex)
        return []
    if code != 0:
        if say:
            say("play.mjs status: exit %d %s" % (code, out.strip()[-200:]))
        return []
    want = os.path.normcase(os.path.normpath(str(Path(tree).resolve())))
    ports = []
    for line in out.splitlines():
        head, sep, gtree = line.rpartition(", tree ")
        if not sep:
            continue
        m = re.match(r"^:(\d+)\s", head)
        if not m:
            continue
        if os.path.normcase(os.path.normpath(str(Path(gtree.strip()).resolve()))) == want:
            port = int(m.group(1))
            if port not in ports:
                ports.append(port)
    return sorted(ports)


def close_other_games(tree, skip_port, say):
    """Stop open play.mjs games on `tree` other than skip_port; return (port, ok) pairs."""
    results = []
    for port in tree_game_ports(tree, say):
        if port == skip_port:
            continue
        results.append((port, _stop_play(tree, port, say)))
    return results


def close_game(tree, game, say):
    """Stop the game (play.mjs stop ends its Chrome) and the Vite, by the pids and port this run recorded, nothing broader."""
    if not game:
        return
    _stop_play(tree, game["port"], say)
    vite_pid = game.get("vite_pid")
    if run_history.same_process(vite_pid, game.get("vite_born")):
        try:
            code, out = end_tree(vite_pid)
            say("vite stop: exit %d" % code)
        except Exception as ex:
            say("vite stop failed: %s" % ex)
    elif vite_pid:
        say("vite pid %s not stopped: not running, or not the process this run started" % vite_pid)


TREE_MARKER = "tw-copied-game-json.json"   # written last by agent-tree.mjs new (overlap.mjs's setup-complete marker)


def tree_unready(tree, *, refresh=False, new_tree=False):
    """Why a tree cannot run a worker yet. Refresh before detaching so the caller sees warnings and failures."""
    # The runner records its own PID before prepare_run checks the tree again.
    if run := run_history.busy_trees(twpaths.main(), exclude_pid=os.getpid()).get(tree.name.lower()):
        return f"wait for {run}"
    if new_tree:
        return None
    if not (tree / ".git").exists():
        return "no tree at %s (make it with agent-tree.mjs new, or pass --new-tree)" % tree
    git_dir = handoff.git(tree, "rev-parse", "--absolute-git-dir")
    if not git_dir or not (Path(git_dir) / TREE_MARKER).is_file():
        return ("tree at %s is half-made (missing %s from agent-tree.mjs new; "
                "remove with agent-tree.mjs remove %s and remake with agent-tree.mjs new)"
                % (tree, TREE_MARKER, Path(tree).name))
    for marker, operation in (("tw-finish", "landing"), ("rebase-merge", "rebase"), ("rebase-apply", "rebase"),
                              ("MERGE_HEAD", "merge"), ("CHERRY_PICK_HEAD", "cherry-pick"), ("REVERT_HEAD", "revert")):
        if (Path(git_dir) / marker).exists():
            return f"{tree.name} has a {operation} in progress ({marker})"
    if not refresh:
        return None
    made_at = Path(git_dir) / "tw-made-at"   # agent-tree.mjs new <name> <commit>
    if made_at.is_file():
        print(f"{tree.name} was made at {made_at.read_text(encoding='utf-8').strip()[:9]}: not moved to master")
        return None
    ahead, behind = handoff.master_counts(tree)
    if behind == "?":
        return f"could not compare {tree} with master"
    if not behind:
        return None
    dirty = handoff.git(tree, "status", "--porcelain", "--untracked-files=normal") if not ahead else ""
    if dirty is None:
        return f"could not check for uncommitted files in {tree}"
    if ahead or dirty:
        if behind > 100:
            print(f"warning: {tree.name} is {behind} commits behind master and has local work, starting unchanged")
        return None
    try:
        code, out = sh(["git", "merge", "--ff-only", "master"], cwd=tree)
    except subprocess.TimeoutExpired as ex:
        detail = ex.stderr or ex.stdout or ""
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        return f"git merge --ff-only master timed out in {tree}: {detail.strip()}"
    except OSError as ex:
        return f"could not run git merge in {tree}: {ex}"
    if code:
        return f"git merge --ff-only master failed in {tree} (exit {code}): {out.strip()}"
    return None


DIAGNOSIS_RULES = f"""You are diagnosing a failed run in the builder's tree. Prove the cause and fix nothing.
You may add temporary prints and run agent_cargo.py test <full Rust test path> at most {agent_cargo.DIAGNOSIS_RUNS} times
in all. Copy the full names from the failures. Matching is exact. No other test runners, wasm or figures.
Before reporting, remove every change you made so each source file is exactly as
you found it, including the builder's uncommitted work. Notes may differ. Otherwise your report is held.
In {reports.REPORT_LINES} give the premise the failed run assumed, the observation that tests it (quote the
print output), and what the next run should change."""


def diagnosis_start(a, tree, run_dir):
    current = run_dir.resolve()
    builds = (r for r in run_history.runner_runs(twpaths.main(), run_history.ALL_RUN_DIRS)
              if (r.get("tree") or "").lower() == a.tree.lower() and "diagnosis" not in r
              and Path(r["dir"]).resolve() != current)
    build = max(builds, key=lambda r: run_history.latest_start(r) or 0, default=None)
    if not build or not build.get("model"):
        raise RuntimeError(f"No build model found for tree {a.tree}")
    builder = build["model"]
    expected = worker_models.worker_model(worker_models.checker(builder))
    if worker_models.worker_model(a.model) != expected:
        raise RuntimeError(f"A diagnosis of {builder} in {a.tree} requires --model {expected}")
    start = run_history.tree_snapshot(tree)
    if start is None:
        raise RuntimeError(f"Git could not snapshot {a.tree} for diagnosis")
    return {"builder": builder, "start": start}


def prepare_run(a, tree, run_dir, state, state_path, say):
    """Create/check tree, mark task on the board, copy brief, and open --game if requested."""
    if a.new_tree:
        code, out = sh(["node", str(TW / "checks" / "agent-tree.mjs"), "new", a.tree])
        say("agent-tree new: exit %d\n%s" % (code, out))
        if code != 0:
            raise RuntimeError("agent-tree.mjs new %s failed: %s" % (a.tree, out.strip()[-300:]))
    # Detached runs and builders already checked before creating the run folder.
    why = tree_unready(tree, refresh=getattr(a, "cmd", None) == "run" and not a.run_dir)
    if why:
        raise RuntimeError(why)
    if getattr(a, "diagnosis", False) and not state.get("diagnosis"):
        # A refused runner also saves its state on exit. It must never become the next diagnosis's builder.
        state["diagnosis"] = {}
        state["diagnosis"] = diagnosis_start(a, tree, run_dir)
        save_json(state_path, state)
    if a.task:
        code, out = sh([str(twpaths.maps() / "venv" / "Scripts" / "python.exe"), str(TW / "tools" / "tasks.py"), "start", a.task, "--agent", a.name,
                        "--model", a.model, "--tree", a.tree])
        say("tasks.py start: exit %d %s" % (code, out.strip()))
    brief = Path(a.brief).read_text(encoding="utf-8", errors="replace")
    if "diagnosis" in state and not brief.endswith(DIAGNOSIS_RULES):
        brief += "\n\n" + DIAGNOSIS_RULES
    (run_dir / "brief.md").write_text(brief, encoding="utf-8")
    Path(worker_allowlist.scratch_dir(a.tree)).mkdir(parents=True, exist_ok=True)
    game_text = GAME_NONE
    if a.game:
        try:
            state["game"], game_text = open_game(
                tree, a.game, a.timeout, run_dir, say, banner_task=getattr(a, "banner_task", None), brief=brief
            )
            save_json(state_path, state)
        except Exception as ex:   # the run goes on without a game, and the agent is told
            say("game: %s: %s" % (type(ex).__name__, ex))
            game_text = GAME_FAILED.format(err=str(ex)[-400:])
    return brief, game_text


# Inbox pipe/token env vars are the orchestrator's only; workers never inherit them (T-6002).
STRIPPED_ENV = ("CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_CODE_MESSAGING_TOKEN")


def worker_env(run_dir, tree, base=None, task=None, pool=None, question=None, diagnosis=False):
    """TW_WORKER_RUN scopes agent_cargo.py's rerun count to this run.
    TW_WORKER_TASK names the notes file agent_cargo.py's gates point to; TW_CLAIM_PID anchors hand claims in cores.py so
    child claims nest inside them; TW_CORE_POOL tags world workers' claims under cores.py POOLS.
    The write guard (twpaths.writable) lets the worker's Python change only its tree, scratch folder and a few shared files.
    The venv's Scripts come first on PATH, so a bare `python` is the venv's guarded one (worker_allowlist.BARE_PY)."""
    env = dict(os.environ if base is None else base, TW_WORKER_RUN=Path(run_dir).name,
               TW_CLAIM_PID=str(os.getpid()), **{twpaths.WORKER_TREE: str(tree)})
    for k in [k for k in env if k.upper() in STRIPPED_ENV]:
        env.pop(k, None)
    if diagnosis:
        env[twpaths.WORKER_DIAGNOSIS] = "1"
    else:
        env.pop(twpaths.WORKER_DIAGNOSIS, None)
    env.pop(twpaths.WORKER_REVIEW, None)
    if task:
        env["TW_WORKER_TASK"] = task
        import close_check
        if not diagnosis and close_check.review_pending(twpaths.main(), task, Path(tree).name, any_stage=True):
            env[twpaths.WORKER_REVIEW] = "1"
    p = task_pool(task, pool)
    if p:
        env["TW_CORE_POOL"] = p
    else:
        env.pop("TW_CORE_POOL", None)
    if question:
        env[twpaths.WORKER_QUESTION] = str(question)
        env[twpaths.WORKER_DELIVERED] = str(Path(run_dir) / worker_messages.DELIVERED)
    else:
        env.pop(twpaths.WORKER_QUESTION, None)
        env.pop(twpaths.WORKER_DELIVERED, None)
    return twpaths.dedupe_path(env, worker_allowlist.venv_scripts())


# T-5577: no worker ends without notes and a report. At the limit (worker_clock.py) the runner ends the working session
# and resumes the same conversation until the hard stop with file tools for its notes file only (no commands).
SCRIBE = "trainworld-scribe"
SCRIBE_TOOLS = ["view_file", "write_to_file", "replace_file_content"]
SCRIBE_BODY = """You are a code agent whose working session has been stopped. You can only read and write your task's notes
file. Write down what you learned there, then give your report as asked."""
WRAPUP_PROMPT = """The runner has stopped your work: {why}.
You can no longer run commands. Your only tools now read and write {note_path}.
Write down there everything the next agent needs: what you changed and where, what works, what still fails and how, what
you tried and ruled out, the shape of any test you took out, and what you would do next. Edit the file, don't start over
if it has content. Then reply with your report: {report_lines} (what you changed and where, check results, every in-game
string you added or changed as old -> new, anything for Anita), saying that the run was stopped and why. End the reply
with the line {mark}."""


RESUME_PROMPT = """The orchestrator has resumed you. {changed}
Carry on with your task from where you stopped, in the same tree and under the same worker rules, with {timeout} minutes.
Your cores.py claim ended with the last session; claim again before heavy work.
{game}
When you're done, reply with your report: {report_lines}, covering the whole task, and end it with the line {mark}."""


def resume_closing(a, state):
    return [] if "diagnosis" in state else brief.closing_lines(trees_dir() / a.tree, a.task)


def resume_prompt(a, game_text, state):
    prompt = RESUME_PROMPT.format(changed="What changed: %s" % a.note if a.note else "Try the refused step again.",
                                  timeout=a.timeout, game=game_text, report_lines=reports.REPORT_LINES, mark=MARK)
    return "\n".join([prompt, *resume_closing(a, state)])


def continued(state, note, at):
    """The run record reopened for a resume: still one run, so one try, and the wait since it stopped is no agent time."""
    over = ("ended", "report", "changed", "changed_from", "cost_usd", "num_turns", "game", "questions")
    stopped = run_history.local_epoch(state.get("ended"))
    idle = max(0, run_history.local_epoch(at) - stopped) if stopped else 0
    return {**{k: v for k, v in state.items() if k not in over},
            "status": "running", "pid": os.getpid(), "born": run_history.born(os.getpid()),
            "resumed": at, "idle_s": state.get("idle_s", 0) + idle,
            "continued": [*state.get("continued", []), {"at": at, "after": state.get("status"), "note": note}]}


def set_aside(run_dir, n, names):
    """Keep the earlier session's output, and clear the flag that would keep the resumed one unwarned."""
    for name in names:
        p = run_dir / name
        if p.exists():
            p.replace(run_dir / ("%s-%d%s" % (p.stem, n, p.suffix)))
    (run_dir / "warned.flag").unlink(missing_ok=True)


def all_changed(before, now_changed):
    """Files a run changed across its sessions; None when either session's list is unknown."""
    return None if None in (before, now_changed) else sorted({*before, *now_changed})


def notes_file(tree, task, name):
    return Path(tree) / "trainworld" / "notes" / ("%s.md" % (task or name))


def rerun_notes(tree, task, name):
    """The "Before rerun" sections of the worker's notes (agent_cargo.py asks for one after a run with failing tests)."""
    try:
        return agent_cargo.rerun_sections(notes_file(tree, task, name).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def with_rerun_notes(text, before, tree, task, name):
    """The report with the sections written this session after it, so the orchestrator reads them without opening the notes."""
    new = [s for s in rerun_notes(tree, task, name) if s not in before]
    if not new:
        return text.strip()
    return text.strip() + "\n\nBefore its reruns (from notes/%s.md):\n\n%s" % (task or name, "\n\n".join(new))


def runner_report(text, status, foot, before, tree, task, name, state=None, say=None):
    """Even a timeout or exhausted retry must leave a usable run state and a bounded inbox entry."""
    if status == "timeout" and state and "diagnosis" in state:
        if held := report_held(tree, say, state):
            text = held_stop_report(text, held, expired=True)
    if reason := reports.report_refusal(text):
        return f"Fate: left: {reason}", "failed"
    # Generated context must not cost a worker a report that fits.
    for body in (with_rerun_notes(text, before, tree, task, name), text):
        report = body + "\n\n" + foot
        if not reports.report_refusal(report):
            return report, status
    return text, status


MAX_HOLDS = 2
HELD_PROMPT = """Your report was not taken yet: {why}
Carry on in this session, then reply with your report again, ending with the line {mark}."""


def held_stop_report(report_text, why, expired=False):
    head = ("Diagnosis stopped before cleanup" if expired else "Report held %d times (run ended)" % MAX_HOLDS)
    head += ": " + why
    body = (report_text or "").strip()
    combined = "%s\n\n%s" % (head, body) if body else head
    return head if reports.report_refusal(combined) else combined


def report_held(tree, say, state=None, text=None, run_dir=None, kind=None):
    """Diagnoses leave sources unchanged. Builds pass the sim gate before the first done draft is reviewed."""
    if state and "diagnosis" in state:
        changed = run_history.changed_since(tree, state["diagnosis"].get("start"))
        if changed is None:
            return "Git could not compare the tree with the start of the diagnosis. Check the tree and report again."
        if changed:
            return ("A diagnosis leaves the code as it found it. These files differ from the start: "
                    + ", ".join(changed) + ". Take your changes out of them and report again.")
        return None
    try:
        r = subprocess.run([sys.executable, str(HERE / "agent_cargo.py"), "--tree", Path(tree).name, "checked"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, **hidden())
    except (OSError, subprocess.TimeoutExpired) as ex:
        say("report gate: %s: %s" % (type(ex).__name__, ex))
    else:
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        if r.returncode == 1:
            return out or "sim/ changed since its last passing compile check"
        if r.returncode:
            say("report gate exited %d: %s" % (r.returncode, out[-400:]))
    if text and run_dir and state:
        return draft_hold(tree, say, worker_messages.task_ids(state.get("task")), text, Path(run_dir), kind)


def draft_hold(tree, say, ids, text, run_dir, kind):
    marker = run_dir / "close-check-draft.txt"
    if not ids or not tasks.fate_done(text) or marker.exists():
        return None
    draft = run_dir / "report-draft.md"
    lines = []
    hold = None
    try:
        draft.write_text(text, encoding="utf-8")
        for tid in ids:
            cmd = [sys.executable, str(HERE / "close_check.py"), tid, "--tree", str(tree),
                   "--draft", str(draft), "--builder", kind]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=660, **hidden())
                line = (r.stdout.strip() or r.stderr.strip() or f"{tid}: close check exited {r.returncode}").splitlines()[-1]
                if r.returncode == 1 and r.stdout.strip():
                    hold = (f"{line}\nIf the plan covers it, fix it the way the plan says. If the plan doesn't settle it, "
                            "ask (question.py) or say so in your report. Where the check differs from the plan, follow "
                            "the plan. If you think the check is wrong, say why in your report. It runs once. "
                            "Your next report goes to the orchestrator.")
            except (OSError, subprocess.TimeoutExpired) as ex:
                line = f"{tid}: draft close check failed: {ex}"
            lines.append(line)
            if hold:
                break
            say(line)
        marker.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as ex:
        say(f"draft close check: {ex}")
        return None
    return hold


def held_prompt(why):
    return HELD_PROMPT.format(why=why, mark=MARK)


SPINNING_TOLD = "spinning-told.json"
SPINNING_KEY_MAX = 80


def pump_spinning(run_dir, tree, name, task):
    """Send [spinning, automatic] when a test filter in this run reaches RERUN_SOFT (3) or RERUN_HARD (6)."""
    run_dir, tree = Path(run_dir), Path(tree)
    log_path = agent_cargo.runs_log(str(tree / "trainworld" / "sim"))
    entries = agent_cargo.read_runs(log_path)
    streaks = {k: n for k, n in agent_cargo.streaks(entries, run_dir.name).items()
               if n >= agent_cargo.RERUN_SOFT}
    told_path = run_dir / SPINNING_TOLD
    raw_told = load_json(told_path, [])
    told = set(raw_told) if isinstance(raw_told, list) else set()
    now_tags = set()
    to_send = []
    for key, n in streaks.items():
        hard = n >= agent_cargo.RERUN_HARD
        tag = "\t".join((key, "hard" if hard else "soft"))
        now_tags.add(tag)
        if tag not in told:
            clipped = " ".join(str(key).split())[:SPINNING_KEY_MAX]
            msg = (f"[spinning, automatic] {name} ({task or 'no task'}) ran `agent_cargo.py test {clipped}` {n} times "
                   f"in a row without a pass{'; the cap now refuses it' if hard else ''}; diagnose (1-failure rule) "
                   "or stop it")
            to_send.append(msg)
    if to_send:
        board = str(HERE.parent / "board")
        if board not in sys.path:
            sys.path.insert(0, board)
        import actions
        tw = twpaths.main()
        roles = actions.task_roles(tw, task)
        for msg in to_send:
            inbox.send(msg, tw=tw, roles=roles)
    if now_tags != told:
        save_json(told_path, sorted(now_tags))
    return to_send


def turn_end(reported, run_dir, state, state_path, sess, tree, say, until=None, holds=None):
    """Deliver waiting orchestrator messages and hold reports up to MAX_HOLDS times."""
    held = None
    if reported:
        reply = final_reply(run_dir / "agy.log", {}, MARK)
        held = reports.report_refusal(reply) or report_held(tree, say, state, text=reply, run_dir=run_dir, kind="gemini")
    if held:
        say("report held: %s" % held.splitlines()[0])
        if holds is not None:
            holds.append(held)
            if len(holds) >= MAX_HOLDS:
                say("report held %d times; ending run" % len(holds))
                return None
    if not unread(run_dir, state) and not held:
        return None
    if until is not None and time.time() >= until:
        if getattr(sess, "stop_check", None):
            sess.stop_check()
        sess.ended = "stopped"
        return None
    parts = deliver(run_dir, state, sess.note, say)
    return followup_prompt(parts, held, reported)


def followup_prompt(parts, held, reported):
    if held:
        parts.append(held_prompt(held))
    elif reported:
        parts.append(MESSAGE_PROMPT.format(mark=MARK))
    else:
        parts.append(agy_session.CARRY_ON)
    return "\n\n".join(parts)


def release_cores(tree_name, say):
    """A worker claims by hand under its tree's name (worker_allowlist.py_runs): its claim ends with its run."""
    code, out = sh([sys.executable, str(twpaths.maps() / "cores.py"), "release", tree_name], timeout=60)
    say("cores.py release %s: %s" % (tree_name, out.strip()[-200:] or code))


def wrapup_prompt(why, note_path):
    return WRAPUP_PROMPT.format(why=why, note_path=note_path, report_lines=reports.REPORT_LINES, mark=MARK)


def scribe_settings(note_path):
    """agy settings for the wrap-up: no commands; the file tools write the notes file only (anything else needs a review
    nobody gives, so print mode refuses it)."""
    p = Path(note_path).as_posix()
    return {"agentMode": "", "toolPermission": "request-review",
            "permissions": {"allow": ["write_file(%s)" % p, "read_file(%s)" % p],
                            "deny": worker_allowlist.agy_deny_rules() + [r"command(regex:.*)"]}}


@dataclass
class Run:
    run_dir: Path
    state_path: Path
    state: dict
    changed_before: Optional[list]
    log: TextIO
    t0: float

    def say(self, msg):
        self.log.write("%s %s\n" % (now(), msg))
        self.log.flush()


def _new_run_dir(parent, name):
    return parent / ("%s-%s" % (name, time.strftime("%Y%m%d-%H%M%S")))


def open_run(a, runs_dir, aside, *, hook=False, **extra):
    win_pin.pin_self()
    run_dir = Path(a.run_dir) if a.run_dir else _new_run_dir(runs_dir, a.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"
    if a.resume:
        old = load_json(state_path, {})
        worker_messages.migrate_count(run_dir, old)
        changed_before = old.get("changed")
        state = {**continued(old, a.note, now()), "timeout": a.timeout}
        set_aside(run_dir, len(state["continued"]), (*aside, "report.md", question.QUESTION, question.REPLY))
    else:
        changed_before = []
        state = {"name": a.name, "pid": os.getpid(), "born": run_history.born(os.getpid()),
                 "status": "running", "started": now(), "tree": a.tree, "task": a.task, "model": a.model,
                 "effort": a.effort or None, "timeout": a.timeout, "game_arg": a.game,
                 "banner_task": getattr(a, "banner_task", None), "pool": getattr(a, "pool", None), **extra}
    if hook:
        state["hook"] = True
    save_json(state_path, state)
    log = open(run_dir / "runner.txt", "a", encoding="utf-8")
    return Run(run_dir, state_path, state, changed_before, log, time.time())


def end_work(run, a, tree, before, started):
    close_game(tree, run.state.get("game"), run.say)
    release_cores(a.tree, run.say)
    changed = run_history.changed_since(tree, before) if started else []
    run.state["changed"] = all_changed(run.changed_before, changed)
    return round((time.time() - run.t0) / 60)


def finish_run(run, a, tree, text, status, foot, notes_before, *, kind, agent_id, description, **fields):
    with run.log:
        report, status = runner_report(text, status, foot, notes_before, tree, a.task, a.name, run.state, run.say)
        with open(run.run_dir / "report.md", "w", encoding="utf-8", newline="\n") as f:
            f.write(report + "\n")
        box = reports.Box(str(twpaths.main()))
        rec = box.add(a.name, report, task=a.task, tree=a.tree, kind=kind, session=kind, model=a.model,
                      agent_id=agent_id, description=description)
        run.state.update(status=status, ended=now(), report=rec["id"], **fields)
        save_json(run.state_path, run.state)
        box.announce(rec, status)
        run.say("report %s, status %s" % (rec["id"], status))
    return status


def run(a):
    ctx = open_run(a, runs_dir(), ("agy.log", "steps.txt"), trial=a.trial)
    tree = trees_dir() / a.tree
    run_dir, state_path, state, say, t0 = ctx.run_dir, ctx.state_path, ctx.state, ctx.say, ctx.t0
    sess, wrap, text, status = None, None, "", "failed"
    before, started = None, False
    notes_before = rerun_notes(tree, a.task, a.name)
    try:
        brief, game_text = prepare_run(a, tree, run_dir, state, state_path, say)
        before, started = run_history.tree_snapshot(tree), True
        settings_path = run_dir / "settings.json"
        save_json(settings_path, settings(a.tree, diagnosis="diagnosis" in state))
        agy_session.ensure_agent(AGENT, "Code agent for trainworld/tools/gemini_agent.py (files, search, commands)",
                                 TOOLS, AGENT_BODY)
        prompt = resume_prompt(a, game_text, state) if a.resume else PROMPT.format(
            name=a.name, tree=tree, tree_name=a.tree, mark=MARK, brief=brief, game=game_text,
            py_commands="\n".join("    " + l for l in worker_allowlist.prompt_lines(a.tree)),
            note=(a.task + ".md") if a.task else "T-xxxx.md", report_lines=reports.REPORT_LINES)
        env = worker_env(run_dir, tree, task=a.task, pool=getattr(a, "pool", None),
                         question=run_dir / question.QUESTION, diagnosis="diagnosis" in state)
        def on_conversation(cid):
            state["conversation"] = cid
            save_json(state_path, state)

        sess = agy_session.Session(tree, run_dir / "agy.log", model=a.model, agent=AGENT,
                                   effort=a.effort or None, settings=settings_path,
                                   conversation=state.get("conversation"),
                                   cli_log=run_dir / "agy-cli.log", env=env,
                                   on_conversation=on_conversation)
        warn_at, until, deadline = worker_clock.times(t0, a.timeout)
        note = notes_file(tree, a.task, a.name)
        why = []
        warned = [False]
        last_q = [0.0]

        def check():
            now_t = time.time()
            if now_t - last_q[0] >= 2.0:
                last_q[0] = now_t
                pump_question(run_dir, state, state_path, a, until, say, sess=sess)
                pump_spinning(run_dir, tree, a.name, a.task)
            if not why:
                if now_t >= until:
                    why.append(worker_clock.limit_reason(a.timeout))
                elif sess.conversation and not sess.busy:
                    if now_t >= warn_at and not warned[0]:
                        warned[0] = True
                        why.append("warn")
                    if unread(run_dir, state):
                        why.append("message")
            return bool(why)
        sess.stop_check = check
        agy_pid = sess.start()
        say("agy started, pid %s" % agy_pid)
        holds = []
        while True:
            res, nudges = agy_session.work(
                sess, prompt, MARK, deadline,
                after=lambda reported: turn_end(reported, run_dir, state, state_path, sess, tree, say,
                                                until=until, holds=holds),
            )
            if sess.ended == "stopped" and why and set(why) <= {"warn", "message"} and sess.conversation:
                warn_now = "warn" in why
                if warn_now:
                    say("time warning given")
                old_steps, old_turns, cid = sess.steps, sess.turns, sess.conversation
                # Already at a quiet moment (not busy); a 20 s grace lets agy start another tool call before the job kill.
                sess.close(grace=0)
                why.clear()
                sess = agy_session.Session(tree, run_dir / "agy.log", model=a.model, agent=AGENT,
                                           effort=a.effort or None, settings=settings_path,
                                           conversation=cid, cli_log=run_dir / "agy-cli.log", env=env,
                                           on_conversation=on_conversation)
                sess.steps = old_steps
                sess.turns = old_turns
                sess.stop_check = check
                agy_pid = sess.start()
                # Mark delivered before the new turn starts so its first stop_check cannot see the same unread messages.
                msg_parts = deliver(run_dir, state, sess.note, say)
                parts = list(msg_parts)
                if warn_now:
                    left_min = max(1, round((until - time.time()) / 60))
                    parts.append(worker_clock.warning(left_min, until, note))
                if msg_parts:
                    parts.append(INTERRUPTED)
                else:
                    parts.append("Carry on in this session and end with your report as the instructions say.")
                reason = "+".join((["time warning"] if warn_now else []) + (["message"] if msg_parts else [])) or "message"
                say("agy restarted for %s, pid %s" % (reason, agy_pid))
                prompt = "\n\n".join(parts) if msg_parts else "\n".join(parts)
                continue
            break
        say("work done: nudges %d, ended %s, conversation %s" % (nudges, sess.ended, sess.conversation))
        if len(holds) >= MAX_HOLDS:
            report = final_reply(run_dir / "agy.log", res, MARK) if res is not None else ""
            text, status = held_stop_report(report, holds[-1]), "failed"
        elif sess.ended == "stopped" and sess.conversation:
            say("stopping for the write-up: %s" % why[0])
            sess.close()
            scribe_path = run_dir / "scribe-settings.json"
            save_json(scribe_path, scribe_settings(note))
            agy_session.ensure_agent(SCRIBE, "Write-up after a stopped trainworld worker (gemini_agent.py)", SCRIBE_TOOLS,
                                     SCRIBE_BODY)
            wrap = agy_session.Session(tree, run_dir / "agy.log", model=a.model, agent=SCRIBE, settings=scribe_path,
                                       conversation=sess.conversation, cli_log=run_dir / "agy-cli.log", env=env)
            wrap.start()
            res2, _ = agy_session.work(wrap, wrapup_prompt(why[0], note), MARK, deadline, max_nudges=2)
            status = "timeout"
            if res2 is not None and MARK in (res2.get("response") or ""):
                text = final_reply(run_dir / "agy.log", res2, MARK)
            else:
                text = "Stopped (%s); the write-up gave no report (%s). Its last words: %s" % (
                    why[0], wrap.ended or "no closing line", (wrap.partial or sess.partial).strip()[-1500:])
        elif res is not None and sess.ended != "stopped" and MARK in (res.get("response") or ""):
            text, status = final_reply(run_dir / "agy.log", res, MARK), "done"
        elif sess.ended == "timeout":
            text, status = "Timed out after %d min. Its last words: %s" % (a.timeout, sess.partial.strip()[-1500:]), "timeout"
        else:
            last = agy_session.reply_text(res, MARK) if res else sess.partial.strip()
            text = "Stopped without a report (%s, %d nudges). Its last words: %s" % (sess.ended or "no closing line",
                                                                                     nudges, last[-1500:])
        if status == "done" and worker_messages.permissions_asked("gemini", a.name, a.task, trial=a.trial):
            prompt = worker_messages.permissions_prompt(_refused_calls(sess))
            ans, _ = agy_session.work(sess, prompt, worker_messages.ANS_MARK,
                                      min(deadline + 600, time.time() + 600), max_nudges=2)
            answer = final_reply(run_dir / "agy.log", ans, worker_messages.ANS_MARK) if ans else ""
            text += worker_messages.permissions_section(answer)
    except Exception as ex:      # the orchestrator hears about every failure through the inbox
        say("error: %s: %s" % (type(ex).__name__, ex))
        text = text or "Failed before finishing: %s" % ex
    finally:
        for s in (sess, wrap):
            if s:
                s.close()
        minutes = end_work(ctx, a, tree, before, started)
        undelivered = len(unread(run_dir, state))
        foot = "(Gemini agent %s, %s, tree %s: %s. Log: %s)" % (a.name, a.model, a.tree,
                                                                 summary(sess, tree, minutes, undelivered,
                                                                         state.get("questions")),
                                                                 run_dir / "agy.log")
        if sess:
            with open(run_dir / "steps.txt", "w", encoding="utf-8") as f:
                for s in sess.steps:
                    f.write("%s %s %s %s\n" % (s["state"], s["name"], s["args"], s["error"]))
        conversation = sess.conversation if sess else None
        finish_run(ctx, a, tree, text, status, foot, notes_before, kind="gemini",
                   agent_id="gemini-%s-%s" % (a.name, conversation or run_dir.name),
                   description="Gemini agent %s in tree %s%s" % (a.name, a.tree, " (trial)" if a.trial else ""))


def release_from_board(name, tw=None):
    """Best-effort board release when a worker is stopped; never breaks stop or reporting."""
    try:
        reports.Box(str(tw or TW)).release_from_board([name])
    except Exception:
        pass


def runs():
    return runs_in(runs_dir())


RECENT_H = 24      # `list` without --all: live runs and those started this long ago at most (T-5500)
LIST_CAP = 40      # lines `list` prints without --all, newest kept


def run_rows(runs_dir, all_=False, now_t=None):
    """(rows in start order, count left out). Each row's "state" is state.json's status, except "dead?" for a "running"
    one whose runner pid is gone (a killed runner never writes its end). Without all_, only live runs and runs started in
    the last RECENT_H hours."""
    now_t = time.time() if now_t is None else now_t
    rows, left = [], 0
    for r in runs_in(runs_dir):
        t = run_history.latest_start(r)
        live = run_history.run_alive(r)
        if not (all_ or live or (t is not None and now_t - t < RECENT_H * 3600)):
            left += 1
            continue
        r["state"] = "dead?" if r.get("status") == "running" and not live else r.get("status")
        r["t"] = t or 0.0
        rows.append(r)
    rows.sort(key=lambda r: r["t"])
    return rows, left


def list_runs(runs_dir, all_=False):
    rows, left = run_rows(runs_dir, all_)
    if not all_ and len(rows) > LIST_CAP:
        left, rows = left + len(rows) - LIST_CAP, rows[-LIST_CAP:]
    for r in rows:
        n = len(unread(r["dir"], r)) if r.get("dir") else 0
        tail = "  %d unread" % n if n else ""
        if r["state"] == "running" and _waiting_question(r):
            tail += "  question waiting"
        print("%-14s %-8s %s  tree %s  %s  %s%s" % (r.get("name"), r["state"], r.get("started", ""),
                                                    r.get("tree"), r.get("task") or "", r.get("report") or "", tail))
    if not rows:
        print("no runs" + ("" if all_ else " running or started in the last %d h" % RECENT_H))
    if left:
        print("%d older run(s) not shown: list --all" % left)


def spawn_detached(run_dir, args):
    out = open(run_dir / "runner-console.txt", "w", encoding="utf-8")
    # CREATE_NO_WINDOW, not DETACHED_PROCESS: a detached process has no console, so the venv's python.exe redirector and
    # every console program the run starts would each open a window on her screen; a hidden console is inherited.
    flags = 0x08000000 | 0x200 | 0x01000000  # CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP, CREATE_BREAKAWAY_FROM_JOB
    env = {k: v for k, v in os.environ.items() if k.upper() not in STRIPPED_ENV}
    kw = dict(cwd=str(twpaths.maps()), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, close_fds=True, env=env)
    try:
        subprocess.Popen(args, creationflags=flags, **kw)
    except OSError:                       # a job that forbids breakaway: still detached from this console
        subprocess.Popen(args, creationflags=flags & ~0x01000000, **kw)


def run_args(script, a, run_dir):
    """The command line of the detached `run` that start and resume spawn (claude_agent.py adds its --account)."""
    args = [sys.executable, str(Path(os.path.abspath(script))), "run", a.name, "--brief", str(Path(os.path.abspath(a.brief))),
            "--tree", a.tree, "--timeout", str(a.timeout), "--model", a.model, "--run-dir", str(run_dir)]
    if a.task:
        args += ["--task", a.task]
    if a.effort:
        args += ["--effort", a.effort]
    if a.new_tree:
        args.append("--new-tree")
    if getattr(a, "diagnosis", False):
        args.append("--diagnosis")
    if a.game:
        args += ["--game", a.game]
    if getattr(a, "banner_task", None):
        args += ["--banner-task", a.banner_task]
    if getattr(a, "pool", None):
        args += ["--pool", a.pool]
    return args


def start_run(a, runs_dir, script, label, extra=()):
    if why := tree_unready(trees_dir() / a.tree, refresh=True, new_tree=a.new_tree):
        print(f"can't start {a.name}: {why}")
        return 1
    win_pin.pin_self()
    run_dir = _new_run_dir(runs_dir, a.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    spawn_detached(run_dir, [*run_args(script, a, run_dir), *extra])
    print("started %s agent %s in tree %s, up to %d min; its report arrives in the inbox (reports.py list). "
          "Run folder: %s" % (label, a.name, a.tree, a.timeout, run_dir))
    return 0


def start(a):
    return start_run(a, runs_dir(), __file__, "Gemini", ["--trial"] if a.trial else [])


def resume_run(a, runs_dir, script, label, key, extra=lambda r: [], held=lambda r: None):
    """Spawn `run --resume` on the latest run of a.name, in its own folder; `key` names the state field holding the
    conversation (agy) or session (claude) it continues, and `held` says why another process still has it."""
    mine = [r for r in runs_in(runs_dir) if r.get("name") == a.name]
    if not mine:
        print("no %s agent run named %s" % (label, a.name))
        return 1
    r = max(mine, key=lambda r: run_history.latest_start(r) or 0)
    why = ("it is still running" if run_history.run_alive(r) else
           "it has no %s" % key.replace("_", " ") if not r.get(key) else
           "its tree %s is gone" % r["tree"] if not (trees_dir() / r["tree"] / ".git").exists() else
           held(r) or tree_unready(trees_dir() / r["tree"], refresh=True))
    if why:
        print("can't resume %s: %s (run folder %s)" % (a.name, why, r["dir"]))
        return 1
    win_pin.pin_self()
    run_dir = Path(r["dir"])
    again = argparse.Namespace(name=a.name, brief=str(run_dir / "brief.md"), tree=r["tree"], task=r.get("task"),
                               model=r["model"], effort=r.get("effort"), game=r.get("game_arg"),
                               banner_task=r.get("banner_task"), pool=r.get("pool"),
                               new_tree=False, timeout=a.timeout or r.get("timeout") or worker_clock.LIMIT_MIN)
    for line in resume_closing(again, r):
        print(line, flush=True)
    # The child moves question.json aside as soon as it resumes.
    asked = worker_messages.question_for_answer(r, resume=True) if a.note else None
    args = run_args(script, again, run_dir) + extra(r) + ["--resume"] + (["--note=" + a.note] if a.note else [])
    root = tasks.Root(twpaths.main())
    with root.locked():
        board = root.board()
        if not tasks.board_allows(board, [a.name], a):
            return 2
        added = None
        if not any(row["name"] == a.name for row in board["agents"]):
            added = tasks.put_on_board(board, a.name, worker_messages.task_ids(again.task), again.model, again.tree)
            root.save_board(board)
        try:
            spawn_detached(run_dir, args)
        except OSError:
            if added:
                board["agents"].remove(added)
                root.save_board(board)
            raise
    if a.note:
        worker_messages.record_message(r, asked, a.note)
    print("resumed %s agent %s in tree %s, up to %d min; its report arrives in the inbox (reports.py list). "
          "Run folder: %s" % (label, a.name, again.tree, again.timeout, run_dir))
    return 0


def resume(a):
    return resume_run(a, runs_dir(), __file__, "Gemini", "conversation", extra=lambda r: ["--trial"] if r.get("trial") else [])


def stop_runs(runs_dir, name, kind, log_name, label, session=None, on_stop=None):
    live = [r for r in runs_in(runs_dir) if r.get("name") == name and r.get("status") == "running"]
    if not live:
        print("no running %s agent named %s" % (label, name))
        return 1
    for r in live:
        if run_history.run_alive(r):
            end_tree(r["pid"])
        if on_stop:
            on_stop(trees_dir() / r["tree"])
        close_game(trees_dir() / r["tree"], r.get("game"), lambda m: print(m))
        text = "Stopped by the orchestrator before it reported. Log: %s" % (Path(r["dir"]) / log_name)
        extra = {"session": session} if session else {}
        rec = reports.Box(str(TW)).add(name, text, task=r.get("task"), tree=r["tree"], kind=kind, model=r.get("model"),
                                       agent_id="%s-%s-%s" % (kind, name, Path(r["dir"]).name), **extra)
        r.update(status="stopped", ended=now(), report=rec["id"])
        d = r.pop("dir")
        save_json(Path(d) / "state.json", r)
        release_from_board(name)
        print("stopped %s (pid %s), report %s" % (name, r.get("pid"), rec["id"]))
    return 0


def stop(a):
    return stop_runs(runs_dir(), a.name, "gemini", "agy.log", "Gemini")


def say_cmd(a):
    return worker_messages.say_cmd(a, runs_dir(), "Gemini")


def parse_agent_cli(description, default_model, model_choices=None, add_extra=None, say=False, diagnosis_models=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("start", "run"):
        s = sub.add_parser(cmd)
        s.add_argument("name")
        s.add_argument("--brief", required=True)
        s.add_argument("--task")
        s.add_argument("--tree")
        s.add_argument("--new-tree", action="store_true")
        s.add_argument("--diagnosis", action="store_true")
        s.add_argument("--timeout", type=int, default=worker_clock.LIMIT_MIN, help="minutes")
        s.add_argument("--model", default=default_model, type=worker_models.cli_model, choices=model_choices)
        s.add_argument("--effort", default="", choices=("", "low", "medium", "high"),
                       help="reasoning effort (omitted unless passed)")
        s.add_argument("--game", help="a city id (nyc) or .save path: a game is opened for the agent before the run (play.mjs)")
        s.add_argument("--banner-task", help="open P1-P3 task id in TASKS.md covering opening red banners (play.mjs)")
        s.add_argument("--pool", help="core pool for cores.py (e.g. world; auto-set for tasks.WORLD_LINES)")
        if add_extra:
            add_extra(s)
        s.add_argument("--run-dir", help=argparse.SUPPRESS)
        s.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)   # what `resume` spawns, with --run-dir
        s.add_argument("--note", help=argparse.SUPPRESS)
    r = sub.add_parser("resume", help="continue the conversation of a stopped run")
    tasks.add_her_ok(r)
    r.add_argument("name")
    r.add_argument("--note", help="what changed: the review's findings, the allow rule added, or where a step's output is")
    r.add_argument("--timeout", type=int, help="minutes (default: the run's)")
    sub.add_parser("list").add_argument("--all", action="store_true",
                                        help="every run, not only live ones and the last %d h" % RECENT_H)
    t = sub.add_parser("stop")
    t.add_argument("name")
    if say:
        y = sub.add_parser("say", help="leave a message for a running worker (answers a waiting question within 5 s, else reaches it once its current tool call ends)")
        y.add_argument("name")
        y.add_argument("text")
    a = ap.parse_args()
    if a.cmd in ("start", "run"):
        if a.diagnosis and diagnosis_models is not None and a.model not in diagnosis_models:
            ap.error("This runner cannot diagnose with --model %s" % a.model)
        a.tree = a.tree or a.name
        if not re.fullmatch(r"[\w.-]+", a.name) or not re.fullmatch(r"[\w.-]+", a.tree):
            ap.error("name and tree: letters, digits, . _ - only")
        if not Path(a.brief).is_file():
            ap.error("no brief file at %s" % a.brief)
        if a.timeout <= 0:
            ap.error("--timeout must be positive")
        if a.pool:
            if str(TW.parent) not in sys.path:
                sys.path.append(str(TW.parent))
            import cores as _cores
            if a.pool not in _cores.POOLS:
                ap.error("unknown --pool %r (known: %s)" % (a.pool, ", ".join(sorted(_cores.POOLS))))
        if not a.game and not a.resume:
            try:
                brief_text = Path(a.brief).read_text(encoding="utf-8", errors="replace")
            except OSError:
                brief_text = ""
            if agent_tokens.kind_of(brief_text) in GAME_DEFAULT_KINDS:
                a.game = "nyc"
    return a


def main():
    a = parse_agent_cli(
        __doc__,
        default_model="neon",
        diagnosis_models=worker_models.MODELS["gemini"].values(),
        add_extra=lambda s: s.add_argument("--trial", action="store_true", help="a test run: not counted as a round"),
        say=True,
    )
    return dispatch(a, start, run, resume, stop, say_cmd, runs_dir)


def dispatch(a, start, run, resume, stop, say, runs_dir):
    if a.cmd == "list":
        list_runs(runs_dir(), a.all)
        return 0
    return {"start": start, "run": run, "resume": resume, "stop": stop, "say": say}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
