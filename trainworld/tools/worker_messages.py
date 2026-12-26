"""Messages and questions shared by unattended workers and their PostToolUse hooks."""
import json
import os
import sys
import time
from pathlib import Path

import question
import twpaths
import worker_clock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import shared_lock  # noqa: E402

QUESTION_LINE = """- When the brief or plan leaves a choice open that matters, or the code disagrees with the plan, ask before you guess
  or stop: `venv/Scripts/python.exe trainworld/tools/question.py '<what is unclear, the options, which you would pick
  and why>'` (single quotes, no ' inside). It waits up to 15 minutes and prints the orchestrator's answer; then carry
  on in this session.
"""
DELIVERED = "delivered.json"
MESSAGES = "messages.jsonl"
MESSAGE_PROMPT = ("Your report was not taken yet. Act on the message in this session, then reply with your report "
                  "again, covering the whole task, ending with the line {mark}.")
ACT = ("Act on the message in this session. If it doesn't change your task, carry on where you were. "
       "End with your report as the instructions say.")
INTERRUPTED = ("The orchestrator interrupted your turn to give you the message above. Anything you had running "
               "in the background was stopped. " + ACT)


ASK_ROUNDS = 3
ANS_MARK = "END OF ANSWER"
PERMISSIONS_ASK = """One more question from Anita for the first few runs of each kind of agent. Were there permissions
you should have had that you didn't, or permissions you had that you shouldn't? Answer from what happened in this run,
in a few lines, without running anything.{refused}
End the reply with the line {mark}."""


def call_preview(call, path=None):
    width = 60
    text = " ".join(str(call).splitlines())
    if path and text.strip():
        # Keep the denied filename visible even when the command starts with a long source path.
        prefix = text.split()[0][:width // 2] + " "
        room = width - len(prefix)
        text = prefix + (path if len(path) <= room else "..." + path[-(room - 3):])
    return text[:width]


def footer_parts(refused, undelivered=0, questions=None):
    parts = []
    if refused:
        parts.append("%d refused (%s)" % (len(refused), "; ".join(map(call_preview, refused[:4]))))
    if undelivered:
        parts.append("%d message%s not delivered" % (undelivered, "" if undelivered == 1 else "s"))
    if questions:
        n = len(questions)
        m = sum(1 for q in questions if q.get("reply") == "answer")
        parts.append("%d question%s (%d answered)" % (n, "" if n == 1 else "s", m))
    return parts


def permissions_prompt(refused):
    line = "\nRefused calls included " + "; ".join(map(call_preview, refused)) if refused else ""
    return PERMISSIONS_ASK.format(mark=ANS_MARK, refused=line)


def permissions_section(answer):
    return "\n\nPermissions\n" + (answer or "(no answer)")


def rounds_path():
    return twpaths.main() / "notes" / "agent-rounds.json"


def permissions_due(kind, rounds=None):
    if rounds is None:
        rounds = load_json(rounds_path(), {})
    return rounds.get(kind, {}).get("asked", 0) < ASK_ROUNDS


def permissions_asked(kind, name, task, *, trial=False):
    """Claim the round before asking so overlapping workers cannot both take the last one."""
    due = permissions_due(kind)
    if trial or not due:
        return due
    path = rounds_path()
    with shared_lock.held("agent-rounds", root=twpaths.main()):
        rounds = load_json(path, {})
        if not permissions_due(kind, rounds):
            return False
        entry = rounds.setdefault(kind, {"asked": 0, "runs": []})
        entry["asked"] += 1
        entry["runs"].append({"name": name, "task": task, "at": now()})
        save_json(path, rounds)
        return True


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    shared_lock.replace_atomic(tmp, path)


def task_ids(task):
    return list(dict.fromkeys(t.strip() for t in str(task or "").split(",") if t.strip()))


def task_pool(task, explicit=None):
    """Core pool for a worker run: explicit --pool, else 'world' when any task id is on tasks.WORLD_LINES."""
    if explicit:
        return explicit
    if not task:
        return None
    try:
        import tasks
        r = tasks.Root(str(twpaths.main()))
        for tid in task_ids(task):
            block = tasks.task_block(r, tid)
            if block and tasks.world_task(block.splitlines()[0]):
                return "world"
    except (OSError, twpaths.Refused):
        pass
    return None


def runs_in(runs_dir):
    out = []
    for p in sorted(Path(runs_dir).glob("*/state.json")):
        st = load_json(p, {})
        st["dir"] = str(p.parent)
        out.append(st)
    return out


def messages(run_dir):
    """Complete JSON lines in <run_dir>/messages.jsonl; a trailing line without a newline is still being written."""
    try:
        raw = (Path(run_dir) / MESSAGES).read_bytes()
    except OSError:
        return []
    out = []
    for line in raw.split(b"\n")[:-1]:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def delivered(run_dir, state):
    try:
        return json.loads((Path(run_dir) / DELIVERED).read_bytes())
    except FileNotFoundError:
        return state.get("messages_delivered", 0)


def migrate_count(run_dir, state):
    if "messages_delivered" in state:
        mark_delivered(run_dir, delivered(run_dir, state))
        del state["messages_delivered"]


def mark_delivered(run_dir, n):
    save_json(Path(run_dir) / DELIVERED, n)


def unread(run_dir, state):
    return messages(run_dir)[delivered(run_dir, state):]


def _waiting_question(state):
    qs = state.get("questions") or []
    return bool(qs) and not qs[-1].get("reply")


def ask_roles(a):
    return ("world", "main") if task_pool(getattr(a, "task", None), getattr(a, "pool", None)) == "world" else ("main", "world")


def _question_text(q):
    return " ".join(str(q.get("text") or "").split())


def question_msg(a, q, until, runner, q_path=None, replaced=False):
    raw = _question_text(q)
    clipped = len(raw) > question.TEXT_MAX
    body = raw[:question.TEXT_MAX]
    wait_end = min(time.time() + question.WAIT_MIN * 60, until - question.END_BEFORE_S)
    hhmm = time.strftime("%H:%M", time.localtime(wait_end))
    rep = " (replaces earlier question)" if replaced else ""
    msg = (
        '[question, automatic] %s (%s)%s: "%s" | '
        'answer: venv\\Scripts\\python.exe trainworld/tools/%s say %s "<answer>" | if unanswered by %s, it reports and a resume answers it'
        % (a.name, getattr(a, "task", None) or "-", rep, body, runner, a.name, hhmm)
    )
    if clipped and q_path:
        msg += " | full text: %s" % q_path
    return msg


def pump_question(run_dir, state, state_path, a, until, say, sess=None, runner="gemini_agent.py"):
    """Forward a worker's question.json to the orchestrator's inbox and write reply.json on say or timeout (T-6014)."""
    import inbox
    run_dir = Path(run_dir)
    q_path = run_dir / question.QUESTION
    q = load_json(q_path, None)
    if not isinstance(q, dict) or not isinstance(q.get("n"), int):
        return
    qs = state.setdefault("questions", [])
    reply_path = run_dir / question.REPLY
    note = sess.note if sess is not None else (lambda _m: None)

    if not qs or qs[-1].get("n") != q["n"]:
        prev = qs[-1] if qs and not qs[-1].get("reply") else None
        replaced = prev is not None
        if replaced:
            prev["reply"] = "replaced"
            save_json(reply_path, {"n": prev["n"], "at": now(), "text": "Replaced by your next question."})
            say("question %d: replaced" % prev["n"])
            note("question %d: replaced" % prev["n"])
        now_t = time.time()
        entry = {"n": q["n"], "asked": now(), "asked_at": now_t, "seen": len(messages(run_dir))}
        qs.append(entry)
        if now_t >= until - question.END_BEFORE_S:
            entry["sent_to"] = "skipped"
            entry["reply"] = "none"
            save_json(reply_path, {"n": q["n"], "at": now(), "text": question.NO_ANSWER})
            save_json(state_path, state)
            say("question %d: none" % q["n"])
            note("question %d: none" % q["n"])
            return
        save_json(state_path, state)
        sent = inbox.send(question_msg(a, q, until, runner, q_path=q_path, replaced=replaced), roles=ask_roles(a))
        entry["sent_to"] = sent or "backlog"
        save_json(state_path, state)
        say("question %d: sent to %s" % (q["n"], entry["sent_to"]))
        note("question %d: sent to %s" % (q["n"], entry["sent_to"]))
        return

    entry = qs[-1]
    if entry.get("reply"):
        return
    msgs = messages(run_dir)
    if len(msgs) > entry.get("seen", 0):
        start = delivered(run_dir, state)
        waiting = msgs[start:]
        mark_delivered(run_dir, len(msgs))
        parts = ["Answer from the orchestrator (%s):\n%s" % (m.get("at", ""), m.get("text", "")) for m in waiting]
        parts.append("Carry on with your task in this session.")
        entry["reply"] = "answer"
        save_json(reply_path, {"n": entry["n"], "at": now(), "text": "\n\n".join(parts)})
        save_json(state_path, state)
        say("question %d: answer" % entry["n"])
        note("question %d: answer" % entry["n"])
        return
    asked_at = entry.get("asked_at")
    if asked_at is None:
        import run_history
        asked_at = run_history.local_epoch(entry.get("asked")) or 0
    if time.time() >= min(asked_at + question.WAIT_MIN * 60, until - question.END_BEFORE_S):
        entry["reply"] = "none"
        save_json(reply_path, {"n": entry["n"], "at": now(), "text": question.NO_ANSWER})
        save_json(state_path, state)
        say("question %d: none" % entry["n"])
        note("question %d: none" % entry["n"])


def deliver(run_dir, state, note, say):
    start = delivered(run_dir, state)
    waiting = messages(run_dir)[start:]
    if not waiting:
        return []
    mark_delivered(run_dir, start + len(waiting))
    parts = []
    for i, m in enumerate(waiting, start + 1):
        text = m.get("text", "")
        snippet = " ".join(text.splitlines())[:200]
        note("orchestrator message %d: %s" % (i, snippet))
        parts.append("A message from the orchestrator (%s):\n%s" % (m.get("at", ""), text))
    say("delivered %d message(s)" % len(waiting))
    return parts


def question_for_answer(state, resume=False):
    qs = state.get("questions") or []
    if not _waiting_question(state) and not (resume and qs and qs[-1].get("reply") == "none"):
        return None
    n = qs[-1]["n"]
    q = load_json(Path(state["dir"]) / question.QUESTION, {})
    text = _question_text(q) if isinstance(q, dict) and q.get("n") == n else ""
    return n, text[:question.TEXT_MAX] or "[question text unavailable]"


def record_message(state, asked, message):
    import tasks
    ids = task_ids(state.get("task"))
    if not ids:
        print("no task on this run: the message is on no plan")
        return
    source = f"to {state['name']}"
    body = " ".join(message.splitlines())
    if asked:
        n, text = asked
        source = f"answering {state['name']}'s question {n}"
        body += f' Question: "{text}"'
    stamp = time.strftime("%m-%d %H:%M")
    line = f"{tasks.PLAN_CALL}{stamp} (orchestrator, {source}):** {body}"
    try:
        root = tasks.Root(str(twpaths.main()))
    except (OSError, twpaths.Refused) as exc:
        print(f"plan: {exc}, add the message by hand")
        return
    # One answer can apply to several plans. They share one wait for the landing.
    deadline = time.monotonic() + tasks.PLAN_WAIT_SECONDS
    for tid in ids:
        print(tasks.add_plan_call(root, tid, line, f"{tid}: mid-build call {source}.", deadline=deadline))


def say_cmd(a, runs_dir, label):
    import run_history
    mine = [r for r in runs_in(runs_dir) if r.get("name") == a.name]
    if not mine:
        print("no %s agent run named %s" % (label, a.name))
        return 1
    r = max(mine, key=lambda r: run_history.latest_start(r) or 0)
    live = run_history.run_alive(r)
    if not live:
        st = "dead?" if r.get("status") == "running" else (r.get("status") or "unknown")
        print('%s is not running (%s, run folder %s): use resume %s --note "..."' % (a.name, st, r["dir"], a.name))
        return 1
    if label != "Gemini" and not r.get("hook"):
        print("%s started before say reached %s: it gets messages at its next resume" % (a.name, label))
        return 1
    run_dir = Path(r["dir"])
    asked = question_for_answer(r)
    line = json.dumps({"at": now(), "text": a.text}, ensure_ascii=False) + "\n"
    with open(run_dir / MESSAGES, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)
    n = len(unread(run_dir, r))
    if asked:
        print("message left for %s: a question is waiting, so it gets this within 5 seconds as its answer. "
              "Run folder: %s" % (a.name, run_dir))
    else:
        print("message left for %s (%d unread); it reaches the worker within seconds of its current "
              "tool call ending (a long test holds it), in the same conversation. Run folder: %s" % (a.name, n, run_dir))
    record_message(r, asked, a.text)
    return 0


def hook_messages(run_dir):
    if not (run_dir / MESSAGES).exists():
        return []
    # Parallel tool calls can finish together. Windows removes the lock even if the hook dies.
    lock = run_dir / (DELIVERED + ".lock")
    with os.fdopen(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_TEMPORARY | os.O_WRONLY), "w"):
        q = load_json(run_dir / question.QUESTION, {})
        reply = load_json(run_dir / question.REPLY, {})
        if q.get("n", 0) > reply.get("n", 0):
            return []
        return deliver(run_dir, {}, lambda _: None, lambda _: None)


def hook(run_dir):
    try:
        json.load(sys.stdin)
        warning = worker_clock.warn_once(os.environ)
        try:
            parts = hook_messages(run_dir)
        except FileExistsError:
            parts = []
        if parts:
            parts.append(ACT)
        if warning:
            parts.append(warning)
        if parts:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse",
                                                     "additionalContext": "\n\n".join(parts)}}))
    except Exception:
        pass


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "hook":
    hook(Path(sys.argv[2]))
