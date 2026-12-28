"""Run a GPT-6.3 Astra (Codex CLI) dev agent on a brief in its own worktree, mirroring claude_agent.py (T-6231).

    venv\\Scripts\\python.exe trainworld/tools/codex_agent.py run <name> --brief <file> [--task T-1234]
        [--tree <tree>] [--new-tree] [--model astra] [--effort low|medium|high]
        [--game <city|file.save>] [--timeout MIN] [--dry-run]
    venv\\Scripts\\python.exe trainworld/tools/codex_agent.py start <name> --brief <file> ...
    venv\\Scripts\\python.exe trainworld/tools/codex_agent.py resume <name> [--note "what changed"] [--timeout MIN]
    venv\\Scripts\\python.exe trainworld/tools/codex_agent.py list [--all]   (as gemini_agent.py list)
    venv\\Scripts\\python.exe trainworld/tools/codex_agent.py say <name> "<text>"
    venv\\Scripts\\python.exe trainworld/tools/codex_agent.py stop <name>

Invokes the npm Codex CLI (`@openai/codex`) via `codex_audit.codex_cmd` inside maps/.tw-trees/<tree> with
`--ignore-user-config`, `windows.sandbox="elevated"`, a permissions profile extending `:workspace` with bookkeeping
files read-only and `worker_allowlist.sandbox_roots` writable (absolute keys on both fresh and resume), and project execpolicy rules generated fresh
from `worker_allowlist.codex_rules` into `<tree>/.codex/rules/astra.rules` (cleaned up on exit). Trusted entry points
run outside the sandbox under their own guards; everything else runs inside Codex's workspace-write sandbox.
Saves state and logs under `artifacts/trainworld/codex/agents/`, posts the final reply via `reports.py add` (kind
"codex"), and records token usage via `agent_tokens.upsert`. Stops cleanly at Astra's usage limit (status "limit",
exit 3) and refuses `start`/`resume` while `artifacts/trainworld/codex/limit.json` is active. Stdlib only.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import agent_tokens  # noqa: E402
import claude_agent  # noqa: E402
import claude_audit  # noqa: E402
import codex_audit  # noqa: E402
import gemini_agent  # noqa: E402
import question  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import twpaths  # noqa: E402
import win_pin  # noqa: E402
import worker_allowlist  # noqa: E402
import worker_clock  # noqa: E402
import worker_messages  # noqa: E402


def trees_dir():
    return twpaths.maps() / ".tw-trees"


def runs_dir():
    return twpaths.maps() / "artifacts" / "trainworld" / "codex" / "agents"


MARK = "END OF REPORT"
TURN_EXIT_GRACE_S = 30
RULES_REL = Path(".codex") / "rules" / "astra.rules"
_NOTES_HEADING = re.compile(r"(?im)^##\s+Notes\s*$")

PROMPT = (
    'You are Astra agent "{name}", one of the trainworld orchestrator\'s code agents, running unattended.\n\n'
    + gemini_agent.WORKER_RULES + "\n"
    + "- Grep `TASKS.md` for your task id rather than reading it; exclude `i18n/` when grepping (`git grep ... -- ':!trainworld/app/src/i18n'`).\n"
    + gemini_agent.WORKER_STYLE + "\n\n"
    + """This run:
- Commands run in PowerShell inside a sandbox: writes are confined to your tree and your scratch folder, and network is off.
- Run each trusted entry point below as a command of its own (nothing before or after it with ;, |, && or a script block,
  no Start-Process, and no bare --): chained or with a bare --, it runs inside the sandbox and cannot reach the cores
  ledger (agent_cargo forms using -- run sandboxed):
    npm run check --prefix trainworld/app        (the typecheck)
{py_commands}
    node trainworld/checks/<check>.mjs ...       (the runner hosts the game when one is open; never 8800)
- Write your own browser check at {probe}. It runs outside the sandbox so it can claim cores and start headless
  Chrome against the hosted game. Save screenshots to scratch. Delete the check before reporting unless the brief keeps it.
- Bookkeeping files (TASKS.md, DECISIONS.md, ARCHIVE.md, LINES.md, TODO.md, notes/handoff.md, notes/asks.json,
  CLAUDE.md, GEMINI.md, everything under .claude) and shared folders (trainworld/data, trainworld/app/node_modules, artifacts/trainworld, venv)
  are read-only: say in your report what should change there. Detail goes in trainworld/notes/{note} in your tree
  (create if needed).
""" + worker_messages.QUESTION_LINE + """{game}
"""
    + gemini_agent.WORKER_CORES + "\n"
    + gemini_agent.WORKER_REPORT + "\n\nThe brief:\n\n{brief}\n"
)

WRAPUP_PROMPT = """The runner has stopped your work: {why}.
You are now in read-only mode and cannot edit files.
Write your concise report first ({report_lines}: what you changed, check results, what is left, Fate line), then add a
`## Notes` heading with the detailed notes to append to {note_path} (what you tried, what you found, and what is left
for the next run). End the whole reply with the line {mark}."""


def worker_prompt(name, tree, tree_name, task, brief, game_text):
    py_commands = "\n".join("    " + line for line in worker_allowlist.prompt_lines(tree_name))
    return PROMPT.format(
        name=name,
        tree=tree,
        tree_name=tree_name,
        mark=MARK,
        brief=brief,
        game=game_text,
        py_commands=py_commands,
        probe=worker_allowlist.probe_check(tree_name),
        note=(task + ".md") if task else "T-xxxx.md",
        report_lines=reports.REPORT_LINES,
    )


def wrapup_prompt(why, note_path):
    return WRAPUP_PROMPT.format(why=why, note_path=note_path, report_lines=reports.REPORT_LINES, mark=MARK)


def split_wrapup_notes(text):
    """Split a time-limit write-up into (report_body, notes_body) at the `## Notes` heading."""
    m = _NOTES_HEADING.search(text or "")
    if not m:
        return (text or "").strip(), ""
    return text[:m.start()].strip(), text[m.end():].strip()


def append_notes(note_path, notes_text):
    if not notes_text:
        return
    p = Path(note_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
    sep = "\n\n" if existing.strip() else ""
    claude_audit.write_utf8(p, existing.rstrip() + sep + notes_text.strip() + "\n")


def write_rules(tree, tree_name):
    p = Path(tree) / RULES_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    claude_audit.write_utf8(p, worker_allowlist.codex_rules(tree_name))
    return p


def cleanup_rules(tree):
    p = Path(tree) / RULES_REL
    try:
        if p.is_file():
            p.unlink()
    except OSError:
        pass
    for d in (p.parent, p.parent.parent):
        try:
            d.rmdir()
        except OSError:
            pass


def build_codex_cmd(node, codex_js, out_last, tree, run_dir, model=codex_audit.DEFAULT_MODEL, effort="",
                    resume=None, read_only=False):
    if read_only:
        return codex_audit.codex_cmd(
            node, codex_js, out_last, tree, model=model, effort=effort, resume=resume,
            sandbox="read-only", ignore_rules=True,
        )
    return codex_audit.codex_cmd(
        node, codex_js, out_last, tree, model=model, effort=effort, resume=resume,
        sandbox="workspace-write", ignore_rules=False,
        write_dirs=worker_allowlist.sandbox_roots(tree, run_dir),
        trust_dir=tree, read_only_paths=twpaths.BOOKKEEPING,
        hook_cmd=subprocess.list2cmdline([sys.executable, HERE / "worker_messages.py", "hook", run_dir]),
    )


def parse_result(rc, last_text, events_info, stderr_text, mark=MARK):
    cleaned = claude_agent._strip_marker(last_text, mark)
    errors = events_info.get("errors") or []
    if rc == 0 and cleaned and not errors:
        return True, cleaned
    detail = cleaned or (errors[-1] if errors else "") or (stderr_text or "").strip()[-1500:] or "(no output)"
    return False, "Codex exited %s: %s" % (rc, detail[-1500:])


def limit_report_text(hit, name):
    resets_at = hit.get("resets_at")
    if isinstance(resets_at, (int, float)):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(resets_at))
    else:
        when = hit.get("resets_text") or hit.get("message") or "unknown reset time"
    return (
        f"Stopped at Astra's usage limit until {when}; tree left as is; "
        f"resume with codex_agent.py resume {name} after that."
    )


def _turn_finished(log_path, last_path):
    """True once codex.jsonl records turn.completed and last.md holds non-empty text."""
    if not last_path.is_file():
        return False
    try:
        if not last_path.read_text(encoding="utf-8", errors="replace").strip():
            return False
    except OSError:
        return False
    return codex_audit.read_events(log_path)["completed"]


def _summary(tree, minutes, calls=None, tokens=None, rate_str="", refused=(), undelivered=0, questions=None,
             other_games=None):
    parts = ["%s files changed in its tree" % claude_agent._changed_file_count(tree), "%d min" % minutes]
    if calls:
        parts.append("%d calls" % calls)
    if tokens:
        parts.append("%dk peak tokens" % round(tokens / 1000))
    if rate_str:
        parts.append(rate_str)
    for flag, verb in ((True, "closed"), (False, "could not close")):
        ports = sorted(p for p, ok in (other_games or {}).items() if ok is flag)
        if ports:
            label = "port" if len(ports) == 1 else "ports"
            parts.append("%s game %s %s" % (verb, label, ", ".join(":%d" % p for p in ports)))
    parts.extend(worker_messages.footer_parts(refused, undelivered, questions))
    return ", ".join(parts)


def _iso_utc(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _record_tokens(a, brief, thread_id, agent_id, rollout, t0, started_iso, changed, say):
    if not rollout or not rollout.get("calls"):
        return
    try:
        main = str(twpaths.main())
        rec = {
            "task": a.task,
            "kind": agent_tokens.kind_of(brief),
            "line": agent_tokens.task_line(main, a.task) if a.task else "",
            "model": a.model,
            "tokens": rollout["tokens"],
            "final": rollout["final"],
            "calls": rollout["calls"],
            "minutes": round((time.time() - t0) / 60, 1),
            "compacted": False,
            "agent_id": agent_id,
            "session": thread_id,
            "name": a.name,
            "start": started_iso,
            "at": _iso_utc(time.time()),
            "changed": run_history.edited_sources(main, changed),
        }
        agent_tokens.upsert(main, rec)
    except Exception as ex:
        say("agent_tokens.upsert failed: %s: %s" % (type(ex).__name__, ex))


def _dry_run(a, tree):
    node, codex_js = codex_audit.find_codex()
    brief = Path(a.brief).read_text(encoding="utf-8", errors="replace")
    game_text = gemini_agent.GAME_TEXT.format(what=a.game, port=6100) if a.game else gemini_agent.GAME_NONE
    prompt = worker_prompt(a.name, tree, a.tree, a.task, brief, game_text)
    dry_dir = runs_dir() / f"{a.name}-dry-run"
    cmd = build_codex_cmd(node, codex_js, dry_dir / "last.md", tree, dry_dir, model=a.model, effort=a.effort)
    print("CMD:", " ".join(cmd))
    print("CWD:", tree, "" if (tree / ".git").exists() else "(new tree)" if a.new_tree else "(missing)")
    print("RUNS_DIR:", runs_dir())
    print("TIMEOUT_MIN:", a.timeout)
    if a.game:
        print("GAME:", a.game)
    print("RULES:\n" + worker_allowlist.codex_rules(a.tree))
    print("PROMPT:\n" + prompt)
    return 0


def run(a):
    tree = trees_dir() / a.tree
    if a.dry_run:
        return _dry_run(a, tree)

    blocked = codex_audit.limit_until()
    if blocked:
        sys.stderr.write(blocked + "\n")
        return 3

    node, codex_js = codex_audit.find_codex()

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
        "effort": a.effort or None,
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
        gemini_agent.set_aside(
            run_dir, len(state["continued"]),
            ("codex.jsonl", "codex-stderr.txt", "last.md", "codex-wrapup.jsonl", "codex-wrapup-last.md",
             "codex-wrapup-stderr.txt", "codex-perm.jsonl", "codex-perm-stderr.txt", "codex-perm-last.md",
             "report.md", question.QUESTION, question.REPLY),
        )
    state["hook"] = True
    gemini_agent.save_json(state_path, state)
    runner_log = open(run_dir / "runner.txt", "a", encoding="utf-8")

    def say(msg):
        runner_log.write("%s %s\n" % (gemini_agent.now(), msg))
        runner_log.flush()

    t0 = time.time()
    started_iso = _iso_utc(t0)
    brief = ""
    text, status = "", "failed"
    thread_id = state.get("thread_id") or ""
    log_path = run_dir / "codex.jsonl"
    stderr_path = run_dir / "codex-stderr.txt"
    last_path = run_dir / "last.md"
    before, started = None, False
    rollout = None
    notes_before = gemini_agent.rerun_notes(tree, a.task, a.name)
    other_games = {}

    def close_extra_games():
        for port, ok in gemini_agent.close_other_games(tree, (state.get("game") or {}).get("port"), say):
            other_games[port] = ok

    try:
        brief, game_text = gemini_agent.prepare_run(a, tree, run_dir, state, state_path, say)
        before, started = run_history.tree_snapshot(tree), True
        write_rules(tree, a.tree)
        for root in worker_allowlist.sandbox_roots(tree, run_dir):
            root.mkdir(parents=True, exist_ok=True)
        if a.resume:
            prompt = gemini_agent.resume_prompt(a, game_text, state)
        else:
            prompt = worker_prompt(a.name, tree, a.tree, a.task, brief, game_text)
        say("%s codex exec (model=%s, timeout=%dm)" % ("resuming" if a.resume else "starting", a.model, a.timeout))

        warn_at, until, stop = worker_clock.times(t0, a.timeout)
        run_env = gemini_agent.worker_env(
            run_dir, tree, task=a.task, pool=getattr(a, "pool", None), question=run_dir / question.QUESTION,
        )
        run_env["TW_WORKER_WARN_AT"] = str(warn_at)
        run_env["TW_WORKER_DEADLINE"] = str(until)
        run_env["TW_WORKER_WARNED"] = str(run_dir / "warned.flag")
        run_env[twpaths.SANDBOXED_RUN] = "1"
        resume_now = bool(a.resume)
        holds = []
        timed_out = False
        limit_hit = False
        done = False

        def remember_thread(events):
            nonlocal thread_id
            if events["thread_id"] and events["thread_id"] != thread_id:
                thread_id = state["thread_id"] = events["thread_id"]
                gemini_agent.save_json(state_path, state)

        def _read_only_turn(tag, prompt, mark, seconds):
            nonlocal rollout
            events = run_dir / f"codex-{tag}.jsonl"
            stderr = run_dir / f"codex-{tag}-stderr.txt"
            last = run_dir / f"codex-{tag}-last.md"
            cmd = build_codex_cmd(
                node, codex_js, last, tree, run_dir, model=a.model, effort=a.effort,
                resume=thread_id, read_only=True,
            )
            rc, expired = codex_audit.run_codex(cmd, prompt, tree, events, stderr, seconds)
            info = codex_audit.read_events(events)
            err = stderr.read_text(encoding="utf-8", errors="replace") if stderr.is_file() else ""
            rollout = codex_audit.read_rollout_stats(thread_id, since=started_iso) or rollout
            hit = codex_audit.detect_limit(info, rollout["rate_limits"] if rollout else None, err)
            if hit is not None:
                codex_audit.record_limit(hit)
                say("usage limit reached during %s" % tag)
                return False, ""
            if expired:
                return False, "%s timed out after %d s" % (tag, seconds)
            say("%s exited %d" % (tag, rc))
            raw = last.read_text(encoding="utf-8", errors="replace") if last.is_file() else ""
            return parse_result(rc, raw, info, err, mark)

        def tick():
            if not thread_id:
                remember_thread(codex_audit.read_events(log_path))
            worker_messages.pump_question(run_dir, state, state_path, a, until, say, runner="codex_agent.py")
            gemini_agent.pump_spinning(run_dir, tree, a.name, a.task)

        while True:
            last_path.unlink(missing_ok=True)
            cmd = build_codex_cmd(
                node, codex_js, last_path, tree, run_dir, model=a.model, effort=a.effort,
                resume=thread_id if resume_now else None,
            )
            rc, timed_out = claude_agent.run_until(
                cmd, prompt, tree, run_env, run_dir, until,
                tick=tick,
                out_name="codex.jsonl", err_name="codex-stderr.txt",
                done_check=lambda: _turn_finished(log_path, last_path),
                grace=TURN_EXIT_GRACE_S,
                on_grace_end=lambda waited: say(
                    "codex stayed alive %d s after turn.completed and last.md; ended its process tree" % round(waited)
                ),
                before_end_job=close_extra_games,
            )
            events_info = codex_audit.read_events(log_path)
            remember_thread(events_info)
            if timed_out:
                break
            say("codex exited %s" % rc)
            rollout = codex_audit.read_rollout_stats(thread_id, since=started_iso)
            rate_limits = rollout["rate_limits"] if rollout else None
            stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
            hit = codex_audit.detect_limit(events_info, rate_limits, stderr_text)
            if hit is not None:
                codex_audit.record_limit(hit)
                say("usage limit reached: %s" % codex_audit.format_limit_line(hit))
                text = limit_report_text(hit, a.name)
                status = "limit"
                limit_hit = True
                break
            raw = last_path.read_text(encoding="utf-8", errors="replace") if last_path.is_file() else ""
            done, text = parse_result(rc, raw, events_info, stderr_text)
            held = done and (reports.report_refusal(text) or gemini_agent.report_held(
                tree, say, state, text=text, run_dir=run_dir, kind="codex"))
            if held:
                say("report held: %s" % held.splitlines()[0])
                holds.append(held)
                if len(holds) >= gemini_agent.MAX_HOLDS or not thread_id:
                    say("report held %d times; ending run" % len(holds))
                    text, done = gemini_agent.held_stop_report(text, held), False
                    break
            elif rc != 0 or events_info["errors"] or not thread_id or not worker_messages.unread(run_dir, state):
                break
            if time.time() >= until:
                timed_out = True
                break
            parts = worker_messages.deliver(run_dir, state, say, say)
            prompt, resume_now = gemini_agent.followup_prompt(parts, held, done), True

        if limit_hit:
            pass
        elif timed_out:
            why = worker_clock.limit_reason(a.timeout)
            say("stopping for the write-up: %s" % why)
            note = gemini_agent.notes_file(tree, a.task, a.name)
            wtext, wdone = "", False
            if thread_id:
                wrap_s = max(60, int(stop - time.time()))
                wdone, wtext = _read_only_turn("wrapup", wrapup_prompt(why, note), MARK, wrap_s)
                if wdone:
                    wtext, notes_body = split_wrapup_notes(wtext)
                    if notes_body:
                        append_notes(note, notes_body)
            else:
                wtext = "no thread_id recorded before timeout"
            status = "timeout"
            text = wtext if wdone else "Stopped (%s); the write-up gave no report. %s" % (why, wtext)
        else:
            status = "done" if done else "failed"
        if status == "done" and thread_id and worker_messages.permissions_asked("codex", a.name, a.task):
            prompt = worker_messages.permissions_prompt(rollout["refused"] if rollout else [])
            answered, answer = _read_only_turn("perm", prompt, worker_messages.ANS_MARK, 600)
            text += worker_messages.permissions_section(answer if answered else "")
    except Exception as ex:
        say("error: %s: %s" % (type(ex).__name__, ex))
        text = text or ("Failed before finishing: %s" % ex)
    finally:
        cleanup_rules(tree)
        gemini_agent.close_game(tree, state.get("game"), say)
        close_extra_games()
        gemini_agent.release_cores(a.tree, say)
        state["changed"] = gemini_agent.all_changed(
            changed_before, run_history.changed_since(tree, before) if started else [],
        )
        if thread_id and rollout is None:
            rollout = codex_audit.read_rollout_stats(thread_id, since=started_iso)
        rate_str = codex_audit.format_rate_limits(rollout["rate_limits"] if rollout else None)
        minutes = round((time.time() - t0) / 60)
        agent_id = "codex-%s-%s" % (a.name, thread_id or run_dir.name)
        _record_tokens(a, brief, thread_id, agent_id, rollout, t0, started_iso, state["changed"], say)
        foot = "(Astra agent %s, %s, tree %s: %s. Log: %s)" % (
            a.name,
            a.model,
            a.tree,
            _summary(
                tree, minutes,
                calls=rollout["calls"] if rollout else None,
                tokens=rollout["tokens"] if rollout else None,
                rate_str=rate_str,
                refused=rollout["refused"] if rollout else [],
                undelivered=len(worker_messages.unread(run_dir, state)),
                questions=state.get("questions"),
                other_games=other_games,
            ),
            log_path,
        )
        report, status = gemini_agent.runner_report(text, status, foot, notes_before, tree, a.task, a.name)
        claude_audit.write_utf8(run_dir / "report.md", report + "\n")
        box = reports.Box(str(twpaths.main()))
        rec = box.add(
            a.name,
            report,
            task=a.task,
            tree=a.tree,
            kind="codex",
            session="codex",
            model=a.model,
            agent_id=agent_id,
            description="Astra agent %s in tree %s" % (a.name, a.tree),
        )
        state.update(
            status=status,
            ended=gemini_agent.now(),
            report=rec["id"],
            thread_id=thread_id or None,
        )
        gemini_agent.save_json(state_path, state)
        box.announce(rec, status)
        say("report %s, status %s" % (rec["id"], status))
        runner_log.close()

    return 0 if status == "done" else (3 if status == "limit" else 1)


def start(a):
    tree = trees_dir() / a.tree
    if a.dry_run:
        return _dry_run(a, tree)
    blocked = codex_audit.limit_until()
    if blocked:
        sys.stderr.write(blocked + "\n")
        return 3
    return gemini_agent.start_run(a, runs_dir(), __file__, "Astra")


def resume(a):
    blocked = codex_audit.limit_until()
    if blocked:
        sys.stderr.write(blocked + "\n")
        return 3
    return gemini_agent.resume_run(
        a, runs_dir(), __file__, "Astra", "thread_id",
        held=lambda r: claude_agent.session_held(r["thread_id"], flags=("",)),
    )


def _on_stop(tree):
    cleanup_rules(tree)
    gemini_agent.close_other_games(tree, None, print)


def stop(a):
    return gemini_agent.stop_runs(runs_dir(), a.name, "codex", "codex.jsonl", "Astra",
                                  session="codex", on_stop=_on_stop)


def _add_codex_args(s):
    s.add_argument("--dry-run", action="store_true", help="print command, rules and prompt info without running codex")


def main():
    a = gemini_agent.parse_agent_cli(
        __doc__, default_model=codex_audit.DEFAULT_MODEL, add_extra=_add_codex_args, say=True, diagnosis_models=(),
    )
    if a.cmd in ("start", "run"):
        return start(a) if a.cmd == "start" else run(a)
    if a.cmd == "resume":
        return resume(a)
    if a.cmd == "stop":
        return stop(a)
    if a.cmd == "say":
        return worker_messages.say_cmd(a, runs_dir(), "Astra")
    gemini_agent.list_runs(runs_dir(), a.all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
