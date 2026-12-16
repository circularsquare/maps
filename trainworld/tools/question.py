"""Ask the orchestrator a question mid-run and wait for its answer (T-6014).

Use when a plan gap or a choice the brief leaves open matters and you would otherwise guess or stop:

    venv/Scripts/python.exe trainworld/tools/question.py '<what is unclear, the options, which you would pick and why>'

Use single quotes with no single quote inside. The runner forwards the question to the orchestrator's inbox and turns
the orchestrator's next `gemini_agent.py say`, `codex_agent.py say` or `claude_agent.py say` into the reply printed here.
Every say and resume note goes at the top of the task's plan on master, in send order.
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import twpaths  # noqa: E402

QUESTION = "question.json"
REPLY = "reply.json"
WAIT_MIN = 15
END_BEFORE_S = 180
TEXT_MAX = 600
MIN_CHARS = 20
POLL_S = 2
NO_ANSWER = (
    'No answer from the orchestrator in time. Don\'t guess: write the question and what you would have '
    'done under "Asked, no answer" in your notes, finish what doesn\'t depend on it, and report, with the question on '
    'its own line starting "Question:".'
)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    q_env = os.environ.get(twpaths.WORKER_QUESTION, "").strip()
    if not q_env:
        print("question.py works only inside a Neon, Astra or Claude worker run; stop and report your question instead")
        return 2
    args = sys.argv[1:] if argv is None else argv
    text = " ".join(args).strip()
    if len(text) < MIN_CHARS:
        print("say what is unclear, the options and which you would pick")
        return 2
    q_path = Path(q_env)
    prev = _read_json(q_path)
    n = prev["n"] + 1 if isinstance(prev, dict) and isinstance(prev.get("n"), int) else 1
    payload = {"n": n, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "text": text}
    tmp = q_path.with_name(q_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    os.replace(tmp, q_path)

    reply_path = q_path.with_name(REPLY)
    deadline = time.time() + (WAIT_MIN + 2) * 60
    while True:
        rep = _read_json(reply_path)
        if isinstance(rep, dict) and rep.get("n") == n:
            print(rep.get("text", ""))
            return 0
        if time.time() >= deadline:
            print(NO_ANSWER)
            return 0
        time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main())
