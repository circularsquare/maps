# T-6014 plan: a Neon worker asks a question and waits for the answer

Read-only round (Opus, 2026-12-09), written against master ebb54b560. Paths are under `trainworld/tools/` unless they
start with `docs/`, `notes/` or `trainworld/`. Line numbers are master's; the worker re-greps every number.

Her words (12-09): "we should figure out a way to let neon workers ask questions. that seems like the only real
solution." Then: "ok ideally this is built as an instant diret message." Her ask lifts the tooling freeze
(docs/orchestrator.md:20, freeze to 12-14; TASKS.md T-6014 says so).

## Context

- **How a Neon worker runs** (gemini_agent.py `run`, :680-815). One detached runner process drives one agy process
  through `agy_session.Session`. A run is one conversation that goes on until the worker writes its report or the
  runner stops it 5 minutes before its timeout (`stop_at`, `WRAPUP_BEFORE_MIN`).
- **Why `say` misses a long run** (T-5995): `turn_end` (:623-658) delivers unread messages only when a turn ends. A
  worker that works through a whole run in one turn never sees them. T-5978's run got neither of two messages
  (artifacts/trainworld/review/t5978-spin-diagnosis-2026-12-09.md:20: `messages_delivered: 1`).
- **Why workers guess.** The brief's plan line says "where the code disagrees with it, stop and report rather than
  build a fix of your own" (brief.py:227-233). A worker that stops loses its run, so on a small gap it fills it
  instead. T-5970 rewrote a rule instead of asking (notes/T-5970-design.md:49).
- **The runner already wakes every 5 seconds mid-turn.** `Session.turn` waits on agy's output at most 5 s at a time
  when a `stop_check` is set (agy_session.py:259) and calls `stop_check` on every pass (:255). The runner sets it to
  its `check` closure (gemini_agent.py:731-735). That is the hook this plan uses, so nothing new has to poll on the
  runner's side.
- **A command may block for half an hour.** agy_session.py has no per-command limit, only the run's deadline. Across
  every Neon run's agy.log (45,864 `run_command` calls), the longest finished command ran 2,021 s, about 34 minutes
  (`agent_cargo.py test --demand`, real-network-tram-track-20261203-1018), synchronously. `command_status` was never
  called, so agy never pushed a long command into the background. A 20-minute wait is inside what has already worked.
- **The direct message already exists** (T-6002, 2daa6d3cb). `inbox.send(text)` (inbox.py:82-113) posts one user
  message into the active orchestrator's Claude Code session pipe. It tries world data first, then trainworld, and
  appends to `%USERPROFILE%\.trainworld-inbox\inbox-unsent.jsonl` when neither answers; `handoff.py status` flushes
  that backlog. The pipe token lives only in that folder and the orchestrator's own environment. Workers never get it:
  `STRIPPED_ENV` (gemini_agent.py:453) is removed from the runner's and the worker's environment, and builder.py
  refuses reads of the folder (builder.py `read_refusal`).
- **Tagged messages are already never her word** (docs/orchestrator.md:90): "a message that starts with an automatic
  tag such as `[rebuildq, automatic]` comes from a program". The Fable review of messaging listed "workers messaging
  the orchestrator mid-run" as a bad fit because "that hands workers the user's voice"
  (artifacts/trainworld/review/instant-messaging-fable-2026-12-09.md:79). This plan answers that with the same tag
  rule: the runner, never the worker, sends; one clipped line; a fixed `[question, automatic]` tag.

## 1. Simplest model and invariant

- **Model: a question is a blocking command whose answer is the orchestrator's next `say`.**
  - The worker runs `python trainworld/tools/question.py '<question>'`. It writes the question to one file the runner
    named, then waits on the reply file, and prints the reply as its output. The same conversation carries on.
  - The runner, in the `check` it already runs every 5 seconds mid-turn, sees the new question and sends it to the
    orchestrator at once with `inbox.send`, to the trainworld orchestrator first (world data first for a task on a
    world line).
  - The orchestrator answers with the existing `gemini_agent.py say <name> "<answer>"`. While a question waits, the
    runner hands every unread message to the waiting command as its reply, within 5 seconds, instead of holding them
    for the turn end.
  - With no answer within 20 minutes (or 3 minutes before the run's wrap-up, whichever is first), the runner writes a
    "no answer" reply. The worker records the question in its notes, finishes what doesn't depend on it, and reports
    with the question.
- **Invariant:**
  - The worker's side only writes one file (the question) and reads one (the reply). It never holds the pipe token and
    never sends anything itself.
  - Every question is sent once, and every question gets exactly one reply: an answer or "no answer".
  - A `say` message is delivered once: as a waiting question's reply, or at a turn end, as today (one counter,
    `messages_delivered`, for both).
  - One question at a time: a new question replaces a waiting one (it is sent, marked as replacing it).
- **Why nothing simpler works.**
  - *The worker calls `inbox.send` itself from `question.py`.* Fewer moving parts (no runner hook), but the worker's
    own process would then read the pipe token, which T-6002 keeps from workers. The runner already holds no token in
    its environment either; it reads the inbox file as the orchestrator's tools do.
  - *A board-watch line instead of a direct message* (reports.py, board/watch.py). The watch polls every 10 s and only
    reaches a session that has a watch armed, and she asked for "an instant direct message". The board watch is left
    unchanged: no `question:` line, since the message is the one channel and `list` shows a waiting question.
  - *A separate `answer` command.* It would be a second message channel next to `say`. Making `say` the answer keeps
    one way to talk to a running worker, and also delivers any `say` the orchestrator sent earlier in the turn (the
    T-5978 case, when that worker asks).
  - *The worker stops and is resumed with the answer* (`resume --note`). That is today's path. It costs a new agy
    process, loses the in-turn context, and `stop` loses the conversation altogether.
  - *Pause the run's clock while it waits.* `deadline` is passed by value into `agy_session.work` and `Session.turn`,
    so pausing means a second, mutable clock in agy_session.py. The wait counts as run time instead, capped at 20
    minutes. When the orchestrator is around it answers in a minute or two. When it is away, the run carries on with
    its other work after 20 minutes, which is no worse than today's stop.

## 2. Steps (one landing)

**Step 1. `question.py` (new, about 60 lines): the worker's one command**

```
venv/Scripts/python.exe trainworld/tools/question.py '<question>'
```

1. Constants this file owns, imported by gemini_agent.py: `QUESTION = "question.json"`, `REPLY = "reply.json"`,
   `WAIT_MIN = 20`, `END_BEFORE_S = 180`, `NO_ANSWER` (the text below), `TEXT_MAX = 600` (characters sent in the
   message; the full text stays in the file).
2. The question file is `os.environ[twpaths.WORKER_QUESTION]`. Not set (a Claude worker, a tw-builder, the
   orchestrator): print "question.py works only inside a Gemini worker run; stop and report your question instead" and
   exit 2.
3. Empty question or one under 20 characters: exit 2 with "say what is unclear, the options and which you would pick".
4. `n` = the old question file's `n` + 1 (1 if none). Write `{"n", "at", "text"}` to the question file through a
   `.tmp` and `os.replace` (the write guard allows the file and the `.tmp` beside it, twpaths.py:205-206).
5. Wait: every 2 s, read the reply file beside the question file (same folder, `REPLY`). When its `n` equals ours,
   print its `text` and exit 0. Backstop: after `WAIT_MIN + 2` minutes with no reply, print `NO_ANSWER` and exit 0.
   (The runner writes the reply in every normal case. If the runner dies, its job object kills agy and this command
   with it, agy_session.py:175.)
6. `NO_ANSWER`: "No answer from the orchestrator in time. Don't guess: write the question and what you would have
   done under "Asked, no answer" in your notes, finish what doesn't depend on it, and report, with the question on its
   own line starting "Question:"."
7. Docstring: what it is for (a plan gap or a choice the brief leaves open that matters), the single-quote form, and
   that the answer comes from the orchestrator's `say`.

**Step 2. twpaths.py: the question file is the worker's to write**

- `WORKER_QUESTION = "TW_WORKER_QUESTION"` beside `WORKER_TREE` (:31), and `WORKER_FLAGS = ("TW_WORKER_WARNED",
  WORKER_QUESTION)` (:32). Comment: "the question file a Gemini run names (question.py)".

**Step 3. gemini_agent.py: the runner sends the question and writes the reply**

1. `worker_env(..., question=None)` (:456): when given, `env[twpaths.WORKER_QUESTION] = str(question)`. Only `run`
   passes it (`run_dir / question.QUESTION`, at :717). builder.py:162, claude_agent.py:479 and test_cores.py:224-228
   pass nothing, so a tw-builder or Claude worker never gets a question file and `question.py` refuses there (step
   1.2).
2. New `pump_question(run_dir, state, state_path, a, until, say)`, called first thing in `run`'s `check` closure
   (:731), throttled to once per 2 s (the closure runs once per agy output line too):
   - Read the question file (`load_json`; missing or half-written: nothing to do).
   - **A new question** (`n` not the last entry of `state["questions"]`): append `{"n", "asked": now(),
     "seen": len(messages(run_dir))}` to `state["questions"]`, save state, then
     `sent = inbox.send(question_msg(...), roles=ask_roles(a))` and record `"sent_to": sent or "backlog"`. A replaced
     waiting question gets the reply "Replaced by your next question." first, so it too gets exactly one reply.
   - **A waiting question** (last entry has no `"reply"`):
     - `len(messages(run_dir)) > entry["seen"]`: a `say` arrived after the question. The reply is every unread
       message (`unread(run_dir, state)`), each as "Answer from the orchestrator (<at>):\n<text>", then "Carry on with
       your task in this session." Advance `state["messages_delivered"]`, so `turn_end` doesn't deliver them again.
       `entry["reply"] = "answer"`.
     - Else, once `time.time() >= min(asked + question.WAIT_MIN * 60, until - question.END_BEFORE_S)`: the reply is
       `question.NO_ANSWER`, `entry["reply"] = "none"`.
     - Write the reply file `{"n", "at", "text"}` through `.tmp` and `os.replace`, save state, `say("question <n>:
       <reply kind>")`, and `sess.note(...)` so agy.log shows it.
   - Messages unread when the question was asked are part of the reply, but only a message after the question ends
     the wait (`seen`), so an old note never passes for an answer.
3. `question_msg(a, q, until)`: one line, built like rebuildq's `_job_msg`:
   `[question, automatic] <name> (<task or ->): "<question collapsed to one line, clipped to TEXT_MAX>" | answer:
   venv\Scripts\python.exe trainworld/tools/gemini_agent.py say <name> "<answer>" | waits until <HH:MM>`, plus
   ` | full text: <question file>` when clipped.
4. `ask_roles(a)`: `("world", "main")` when `task_pool(a.task, a.pool) == "world"` (:435, the same test that tags a
   world worker's cores), else `("main", "world")`.
5. `set_aside` (:518): also moves `question.QUESTION` and `question.REPLY` aside on a resume (:693's names), and
   `continued` (:508) drops `"questions"`, so a resumed run counts its questions from 1 again.
6. `summary` (:260): adds "N questions (M answered)" when the run asked any.
7. `list_runs` (:866-868): a live run whose last question has no reply shows "  question waiting" (beside "N unread").
8. `say_cmd` (:995-997): when the run's last question waits, print "message left for <name>: a question is waiting,
   so it gets this within 5 seconds as its answer" instead of the turn-end wording.
9. `PROMPT` (:160-176), "This run:", one new bullet (section 7 below). Module docstring: one paragraph after the `say`
   one (:15-17), and the usage line `say` (:7) says it also answers a waiting question.

**Step 4. inbox.py: a sender picks the order; the backlog head is no longer the queue's**

1. `send(text, tw=None, roles=ROLES_ORDER)` (:82): loops over `roles`. The fallback note is added when the role that
   answered is not `roles[0]`, naming that first role: `FALLBACK_NOTE = "the {} orchestrator's inbox did not answer;
   pass it on if it isn't yours"` with `NAMES = {"world": "world-data", "main": "trainworld"}`. The default order
   gives today's text exactly.
2. The backlog flush head (:168) becomes `BACKLOG_HEAD = "[inbox, automatic] unsent messages:"`, since questions can
   sit there too. `MSG_PREFIX` moves to rebuildq.py as its own literal (:360 `MSG_PREFIX = "[rebuildq, automatic]"`);
   inbox.py no longer has one.
3. handoff.py:509, :523: "unsent queue messages:" becomes "unsent messages:".

**Step 5. Tests**

- **test_gemini_agent.py** (beside the T-5995 tests; `testroot` run dir, `inbox.send` patched to a list):
  - `test_question_sent_once_to_trainworld_first`: a question file with n=1, `pump_question` twice → one send, roles
    `("main", "world")`, the text starts `[question, automatic] t1 (T-1): "` and holds the `say` command.
  - `test_world_task_question_goes_to_world_first`: same with `a.pool = "world"` → `("world", "main")`.
  - `test_say_after_question_is_the_reply`: one message before the question and one after → the reply holds both,
    `messages_delivered` is 2, and `turn_end(False, ...)` afterwards returns None (nothing delivered twice).
  - `test_old_message_alone_is_not_an_answer`: one message before the question only → no reply yet.
  - `test_no_answer_after_wait_or_before_wrapup`: time patched past `WAIT_MIN`, and separately `until` 2 minutes
    away → reply is `NO_ANSWER`, `reply: "none"`.
  - `test_new_question_replaces_waiting_one`: n=1 waiting, n=2 written → n=1 gets "Replaced...", n=2 is sent.
  - `test_question_round_trip` (the check of the done command): start `question.py` as a real subprocess with
    `TW_WORKER_QUESTION` set into the test root, wait for its question file, call `pump_question` with a `say` line
    added, and assert the subprocess prints the answer and exits 0 within 10 s.
  - `test_question_refused_outside_a_run`: no env var → exit 2 and the "only inside a Gemini worker run" line.
  - `test_worker_env_question_only_for_gemini_run`: `worker_env(..., question=p)` sets it; without, no key.
- **test_inbox.py**: :140 uses `inbox.FALLBACK_NOTE.format("world-data")`; :215 asserts `BACKLOG_HEAD`; new
  `test_send_roles_order`: roles `("main", "world")` with both recorded → "main", no fallback note; main stale →
  "world", note names "trainworld".
- **test_builder.py** `test_allowed_bash_runs_from_the_tree_with_the_worker_env` (:94): add that the env has no
  `TW_WORKER_QUESTION`.
- **test_twpaths.py**, new `test_a_worker_run_writes_its_question_file`, copying
  `test_a_worker_run_writes_only_agent_cargos_files_in_its_git_dir` (:110) and its `run_child` harness:
  `[("write", "outside/question.json"), ("write", "outside/question.json.tmp"), ("write", "outside/reply.json")]` with
  `TW_WORKER_QUESTION=<base>/outside/question.json` → `["ok", "ok", "refused"]`.

**Step 6. Docs**

- **docs/orchestrator-ref.md:47**, after "...for a Neon worker (read at its next turn end, before its report is
  taken)": "A Neon worker can also ask: its question reaches you at once as a `[question, automatic]` message, and
  your next `say` to it is its answer, within seconds (it waits up to 20 minutes, then reports with the question)."
- **docs/code-map.md:524**: add `question.py` to the list, "a Neon worker's question to the orchestrator".
- **notes/T-6014.md**: the worker's notes, and a pointer here.

## 3. Readers, found by search (owner first)

| Thing | Owner | Readers |
|---|---|---|
| `twpaths.WORKER_FLAGS` (+ `WORKER_QUESTION`) | twpaths.py:32 | twpaths.py:217 `writable()` (the only reader). `TW_WORKER_WARNED` is set by claude_agent.py:482 and read by ops/tree_guard.py:98: unchanged |
| `gemini_agent.worker_env` (new `question=`) | gemini_agent.py:456 | gemini_agent.py:717 (`run`, passes it); builder.py:162 (tw-builder Bash env: no question); claude_agent.py:479 (no question); test_cores.py:224-228; test_inbox.py:229 (strip test); test_builder.py:94 |
| `messages_delivered` / `unread` (pump also advances it) | gemini_agent.py:619-645 | `turn_end` :633-645; `list_runs` :867; `say_cmd` :995; `run`'s finally :796 (undelivered count in the footer); test_gemini_agent.py:79-80 |
| `run`'s `check` closure, i.e. `sess.stop_check` (pump added) | gemini_agent.py:731-735 | agy_session.py:243, :255 (`Session.turn`, every output line or 5 s); gemini_agent.py:637-638 (`turn_end`, at a stop) |
| `state.json` `"questions"` (new) | gemini_agent.py `pump_question` | `summary` :260, `list_runs` :866, `say_cmd` :985-997, `continued` :508 (drops it). run_history.py and agent_tokens.py read other keys only |
| `set_aside` names | gemini_agent.py:518, called :693 | adds question.json, reply.json |
| `inbox.send` (new `roles=`) | inbox.py:82 | rebuildq.py:405, :449, :524, :696 (default order, unchanged); test_inbox.py:106-155; new: gemini_agent.py `pump_question` |
| `inbox.FALLBACK_NOTE` (now a format string) | inbox.py:23 | inbox.py:99; test_inbox.py:140 |
| `inbox.MSG_PREFIX` (moves to rebuildq.py) | inbox.py:21 | inbox.py:168 (becomes `BACKLOG_HEAD`); rebuildq.py:360; test_inbox.py:215. test_inbox.py:106-155 and test_rebuildq.py use the literal text: unchanged |
| "unsent queue messages:" | handoff.py:509, :523 | printed only |
| `PROMPT` (one new bullet) | gemini_agent.py:150 | `run` :713 (fresh runs; a resume uses `RESUME_PROMPT`, and the conversation already has the bullet) |
| worker allow rules | worker_allowlist.py:146 (`trainworld/tools/<name>.py`) | `question.py` is allowed already for both runners, checked: `worker_allowlist.py "venv/Scripts/python.exe trainworld/tools/question.py 'does \`route_runs\` stay? (a) yes; (b) no'" --tree t6014` → "gemini: allowed, claude: allowed". The same text in double quotes with backticks is refused (ARG: no $ or backtick inside "..."), hence single quotes in the prompt line |
| board watch, reports.py | board/watch.py, reports.py | unchanged: no new line kind |

## 4. What the player will see

Nothing; this is agent tooling. **What the orchestrator sees:** when a Neon worker hits a gap, a one-line message
starting `[question, automatic] t5970 (T-5970): "..."` arrives in its session at once, with the `say` command to answer
it and the time the worker stops waiting. It answers with `gemini_agent.py say`, and the worker carries on in the same
run within seconds. `gemini_agent.py list` shows "question waiting" on such a run, and each report's footer says how
many questions the run asked and how many were answered. A question asked while no orchestrator's inbox answers
waits in the backlog and shows up at the next `handoff.py status` under "unsent messages:". **What Anita sees:** fewer
workers guessing past a plan gap, and fewer reruns. When the orchestrator answers a question, that exchange happens
in its session, so a short turn may appear under her last message there (the Fable review's "each message costs a
turn"). No player text, no changelog item.

## 5. Edit time, derived state

- No game code is touched. The runner's added work is one small file read every 2 s during a turn.
- **Derived state:** `state.json` `"questions"` is a record of what was asked and answered; the reply file is written
  once per question. Nothing is repaired after the fact.

## 6. Production files

- **New:** tools/question.py.
- **Changed:** tools/gemini_agent.py, tools/twpaths.py, tools/inbox.py, tools/rebuildq.py (one line), tools/handoff.py
  (two strings).
- **Tests:** tools/test_gemini_agent.py, tools/test_inbox.py, tools/test_builder.py, tools/test_twpaths.py.
- **Docs and notes:** docs/orchestrator-ref.md (:47), docs/code-map.md (:524), notes/T-6014.md.
- **Untouched:** agy_session.py, claude_agent.py, builder.py, worker_allowlist.py, board/watch.py, reports.py,
  brief.py, GEMINI.md, trainworld/CLAUDE.md, docs/orchestrator.md (its :90 rule on automatic tags covers the new tag).

## 7. What makes workers use it (the wording)

Workers read `PROMPT` (gemini_agent.py:150) at the start of every run; GEMINI.md and trainworld/CLAUDE.md are read on
demand, and Gemini orchestrators read GEMINI.md too. So one bullet goes in `PROMPT`'s "This run:" list, after the
commands:

> - When the brief or plan leaves a choice open that matters, or the code disagrees with the plan, ask before you guess
>   or stop: `venv/Scripts/python.exe trainworld/tools/question.py '<what is unclear, the options, which you would pick
>   and why>'` (single quotes, no ' inside). It waits up to 20 minutes and prints the orchestrator's answer; then carry
>   on in this session.

Where a brief says "stop and report" on a plan gap (brief.py:227-233), this bullet makes "ask first" the step before
it, so brief.py's wording stays as it is. A Claude worker that runs it is told to stop and report instead (step 1.2).

## 8. Done command and checks

- **Commands** (all allowed for Gemini, checked with `tools/worker_allowlist.py ... --tree t6014`):
  - `venv/Scripts/python.exe -m unittest trainworld/tools/test_gemini_agent.py trainworld/tools/test_inbox.py
    trainworld/tools/test_builder.py trainworld/tools/test_cores.py trainworld/tools/test_twpaths.py
    trainworld/tools/test_rebuildq.py`
  - `node trainworld/checks/gates.mjs --change tooling`
- **Small check of the done command:** `test_question_round_trip` runs the real `question.py` as a subprocess against
  the real `pump_question`. If it shows the answer printed and exit 0 within 10 s, the worker side and the runner side
  agree on files, `n` and text.
- **Live check, the orchestrator's, after landing** (a worker can't run gemini_agent.py, REFUSED_SCRIPTS): a `--trial`
  Neon run on a fresh tree, `--timeout 15`, with the brief "Run question.py with the question 'trial: which colour
  should I report, blue or green? I would pick blue.', then report the answer you got." Answer it with `say <name>
  "green"`. Pass: the message arrives in the orchestrator's session within about 10 s of the worker's call, and the
  report says green. About 10 minutes.
- **Stop rules:**
  - If `test_question_round_trip` needs more than one retry to pass on Windows (a file being replaced while read),
    stop and report the error text. Don't add sleeps or retries beyond `load_json`'s.
  - Don't change agy_session.py. If the pump can't be reached from `check` as written, stop and report why.
- **Budget row:** Tooling (unit tests and the gates; no game run, no benchmarks).

## 9. Estimate and builder

- **Similar landings, launch to landing:**
  - T-5995 `say` (+114/-16): Neon run started 13:59, landed 14:18, about 20 min;
  - T-6002 the inbox (+455/-141): Neon run started 16:19, landed 17:17, about 60 min with 4 resumes;
  - T-5754/T-5755 worker flow (+292/-142): Opus, 36 min of work.
- **This task:** about +250/-20, about 110 of them tests. **About 70 minutes** launch to landing, one landing, plus
  the 10-minute live check after it.
- **Builder:** Gemini Neon. Agent tooling outside world data gets no audit before landing (docs/orchestrator.md:17);
  inbox.py is shared with world data's queue, but its change keeps the default order and text, which test_inbox and
  test_rebuildq cover.
- **Overlap:** gemini_agent.py, inbox.py, rebuildq.py, handoff.py. Not alongside another change to `run`, `turn_end`
  or `worker_env`, or to inbox.py/rebuildq.py's messaging (the Fable list's follow-ups to T-6002). The one that lands
  second re-greps.

## For the orchestrator

- **Decided here, not a question for her:**
  - The wait counts as run time (20-minute cap, ending 3 minutes before the wrap-up). Pausing the clock needs a second,
    mutable deadline in agy_session.py.
  - No answer means record, finish what doesn't depend on it, and report with the question. It never means guess.
  - Twenty minutes is a guess at "long enough for a busy orchestrator, short enough not to idle a 90-minute run". She
    may want another number.
- **Not in this landing:**
  - `claude_agent.py` workers (the fallback runner since 12-09). Claude Code's Bash tool ends a call after 2 minutes by
    default (10 at most), so a 20-minute blocking wait needs a different shape there. Its `run_until` already polls
    every 5 s, so `pump_question` can be called from it later; `question.py` stays the one command. tw-builders are
    reached by SendMessage and report with a question.
  - A `say` outside a question still waits for a turn end (T-5978's case). This plan makes a waiting question carry
    any such message, and nothing more.
  - A Gemini orchestrator (Antigravity) has no pipe: questions reach it only through the backlog at `handoff.py
    status`, and an unloaded Claude session may have no pipe either (notes/handoff-world.md:9). The worker then gets
    "no answer" after 20 minutes, which is today's outcome.
- **Tell Anita after landing:** Neon workers can now ask the orchestrator a question mid-run and get the answer in the
  same run, within seconds when the orchestrator is there (20-minute wait otherwise). Nothing for her to test.

VERDICT: simplest
edit time ok (no game code)
derived state: none (state.json "questions" is a record, written once per question)
visible: none to players; the orchestrator gets `[question, automatic]` messages and answers with say
limits: ok (WAIT_MIN 20 and END_BEFORE_S 180 are stated as guesses; no fixed speed number)
gaps: claude_agent.py workers, say outside a question, Gemini or unloaded orchestrators without a pipe
