# T-6194 plan: a message to a running Neon worker interrupts its turn

Her 12-11: "the highest leverage thing here would be to make the message to neon worker interrupt them". Change
kind: tooling. One landing.

## What agy can do (survey, agy 1.5.29, read-only)

1. **Input mid-turn: not in print mode as documented.** `agy --help`: stream-json "reads one NDJSON message per line
   from stdin and runs a turn for each". The binary's own strings name only one input event, `user`
   (`printmode.StreamInputUserMessage`); anything else is "not supported yet" or ignored. No control or interrupt
   event, no watched file. The interactive CLI has a setting for it: `"queuedMessages": "send-immediately"` in
   settings.json (changelog 1.2.14: the message "joins the current turn and the agent reads it after its current
   step"). `--settings` takes settings.json keys, but whether print mode's stream reader honours it is unknown
   (its strings sit in the TUI's store package). Probe A below settles it in 5 minutes. `agy acp` (a genuine
   subcommand) has `session/cancel` and `session/resume`, but moving the runner onto ACP is a new driver, not this task.
2. **Cancel at a tool boundary and continue the same conversation: yes, and the runner already does it.** T-6032's
   time warning (gemini_agent.run, the `why == ["warn"]` branch) waits for a quiet moment (`sess.busy` false: no tool
   step ACTIVE), ends the session, starts a new `agy_session.Session(conversation=cid)` and sends the warning. The
   conversation lives in agy's SQLite file (`~/.gemini/antigravity-cli/conversations/<id>.db`, WAL), written as
   steps happen: t6150's file was last written 22 s before its 16:05 stop, WAL empty. The changelog says cancelled
   or interrupted tool calls go back to the agent as errors, so a cut turn is a known state for agy.
3. **Why "stop loses the conversation"**: that was the id, never agy. Before T-5867 (landed 12-08, bb18049c6) the
   runner saved the conversation id only in its `finally`, which `stop`'s `taskkill /F /T` never reaches. Now
   `on_conversation` saves it on agy's init event: t6150's state.json kept `397174cf-...` after today's stop. The
   handoff line "Only a person knows: gemini_agent.py stop loses the run's conversation" is stale. What is still
   unproven live: no stopped Gemini run has been resumed since (no state.json has `"after": "stopped"`), and the
   T-6032 warn restart has never fired (no "time warning given" in any runner.txt). The done check proves it.

All of this stays inside her rule: the genuine agy, its own `--conversation` flag, and ending a process we started.

## Simplest model and invariant

**Invariant: an unread message reaches the worker at the first moment no tool call is running, in the same
conversation.** At a turn end that is turn_end (today). Mid-turn it is the warn path, with a second reason: check()
sees an unread message while not busy, the turn ends as "stopped", and the runner continues the conversation with
the message as the next user turn. One restart path for both reasons, one delivery function for every place that
hands messages over, one count (`messages_delivered`) as today.

Nothing simpler works without probe A: agy offers no mid-turn input in print mode, and waiting for the turn end is
the fault. If probe A passes (a stdin line mid-turn is acted on before the turn's result), A is simpler (write the
message to stdin; agy delivers after its current step, no restart): stop and re-plan A, about 10 minutes.

## Changes

- **gemini_agent.py `deliver(run_dir, state, state_path, sess, say)`** (new): takes `unread`, bumps
  `messages_delivered`, saves state, notes "orchestrator message N: ..." in agy.log, returns the
  "A message from the orchestrator (<at>):\n<text>" parts. turn_end calls it instead of its own loop. pump_question
  keeps its own answer wording (a question's reply goes through reply.json, not a turn).
- **gemini_agent.py `run()`, check()**: inside `if not why:` after the limit and warn tests, a third:
  unread messages, `sess.conversation` set, `not sess.busy` -> `why.append("message")`. After the limit nothing
  interrupts (why already holds the limit reason; such a message stays in the footer's "not delivered").
- **gemini_agent.py `run()`, the restart**: the `why == ["warn"]` branch becomes "why is only warn and/or message".
  It carries steps and turns as now, closes the session at once (`sess.close(grace=0)`: we picked the quiet
  moment; today's 20 s grace lets agy start its next tool call, which the job kill then cuts), starts the new
  Session on the same cid, and builds the prompt as: deliver()'s parts (mark delivered **before** the new turn is
  sent, or its first stop_check sees the same unread and loops), then the warning text if warned, then
  INTERRUPTED. One prompt even when both reasons fire together.
- **INTERRUPTED** (agent-facing): "The orchestrator interrupted your turn to give you the message above. Anything you
  had running in the background was stopped. Act on the message in this session; if it doesn't change your task,
  carry on where you were. End with your report as the instructions say." For warn alone, today's text stays.
- **say_cmd** printout: "message left for <name> (N unread); it reaches the worker within seconds of its current
  tool call ending (a long test holds it), in the same conversation. Run folder: ..." The subparser help and the
  docstring paragraph (lines 15-17) say the same.
- **docs/orchestrator-ref.md**, the "To tell a running worker something" sentence: "(it gets it as soon as its
  current tool call ends, mid-turn included)".

## Readers (git grep, pasted)

- gemini_agent.py:765 `turn_end` / :785-786 `messages_delivered`: folded into deliver(). test_gemini_agent.py:69,
  :166, :189, :389 call turn_end: signature unchanged, results unchanged.
- gemini_agent.py:703-705 pump_question bumps `messages_delivered` itself (answers): unchanged; it runs before the
  message test in check(), so an answer is never also an interruption.
- gemini_agent.py:887 warn test, :891 / :912 `sess.stop_check = check`, :901 the warn branch: the restart above.
- agy_session.py:210, :247, :259 `stop_check` (turn ends "stopped" when it returns true), :212 `busy`: unchanged.
- gemini_agent.py:1151, :1171 say_cmd text, :1208 subparser help, :7 and :15-17 docstring: wording.
- docs/orchestrator-ref.md:58: wording. question.py:8: unchanged (answers stay as they are).
- agy.log readers: final_reply resets on "## ... user message ..." (the new Session writes one per turn, as the
  warn path already does); agent_watch.py matches `## <time> (start|user message|closed)`: a restart adds one
  closed/start pair, as the warn path does.
- claude_agent.py shares parse_agent_cli, stop_runs, resume_run, continued: none of them change.

## Edge cases

- **A message during a long cargo test**: busy until that step is DONE, then delivered within 5 s (check() runs on
  each line or every 5 s). A full suite can hold it for minutes; that is the price of never cutting a tool call.
  No `--now` kill in this landing; file it only if a real wait hurts.
- **A command agy left running in the background** (run_command went async, polled with command_status): not busy,
  so the restart's job kill stops it. INTERRUPTED says so; the worker reruns it if still needed.
- **Two messages in a row**: both unread when the prompt is built go in one turn. One that lands after it was built
  interrupts again once the new turn is quiet; the first message is already in the conversation. One more restart
  (seconds), no extra rule.
- **A message right as the worker reports**: if the result event arrives first, turn_end delivers it with "report
  again" (T-5995, unchanged). If the interrupt wins mid-report-text, the cut report is dropped and the worker reports
  again after acting on the message. A message after work() returned stays in the footer as today.
- **A waiting question**: question.py is a running tool call, so busy; pump_question answers with the message.
- **Before agy's init event**: no conversation yet, so no interrupt; the first quiet moment after init delivers it.
- **The test game and hand core claims** live outside agy's job (runner-owned, TW_CLAIM_PID is the runner's pid),
  so they survive the restart.
- **The scribe wrap-up** (after the limit) never restarts for a message.

## Deletes

```
- turn_end's inline delivery loop (moved into deliver())
- the warn-only restart condition `why == ["warn"]` (one restart for warn and message)
- the 20 s close grace on the warn restart (grace 0, same as the message restart)
- "read when its current turn ends" / "next turn end" wording: say_cmd, subparser help, docstring, orchestrator-ref
```

## What the player will see

Nothing; tooling. The orchestrator's `say` to a Neon worker is acted on within seconds of the worker's current
command ending, in the same conversation, instead of at the end of a turn that can last an hour. No changelog item.

Edit time: none (runner only). Derived state: none new; `messages_delivered` stays the one count.

## Production files

- trainworld/tools/gemini_agent.py#deliver#turn_end#run#say_cmd#parse_agent_cli (and the module docstring)
- trainworld/tools/test_gemini_agent.py
- trainworld/docs/orchestrator-ref.md

## Done command and tests

Worker: `venv\Scripts\python.exe -m unittest trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py`,
then `node trainworld/checks/gates.mjs --change tooling`. Fixture: test_gemini_agent.py's FakeSession and the
FakeRunSession of `test_run_timeout_announces_once_with_report_id_and_no_report_text` (run() with Session, work,
prepare_run mocked). New tests must show:
1. check() with an unread message: returns false while a tool step is ACTIVE, true once it is DONE, why ["message"].
2. run(): a first work() ending "stopped" for a message makes a second Session with `conversation=<cid>`, whose
   first sent text holds the message and INTERRUPTED; `messages_delivered` is 1 before that turn is sent; steps and
   turns carried; exactly one restart.
3. Two messages waiting at the restart go in one turn; warn and a message together give one turn with both.
4. Past the limit a message causes no restart and the footer says "1 message not delivered".

**Before launch, orchestrator, 5 min (probe A)**: a scratchpad script runs agy_session.Session as trainworld-reader
with settings `{"queuedMessages": "send-immediately", ...}` and a prompt to run `git log -1` six times, one call
each; after the second tool DONE it writes a second user line ("stop and reply only: PINEAPPLE, END OF ANSWER").
Pass = PINEAPPLE appears before the first result event. Pass -> re-plan A; fail -> build this plan.

**At landing, orchestrator, about 10 min (live)**: a `--trial` worker on a throwaway brief ("note the value of SAFE
in agy_session.py, then run `git log -1` slowly ten times, then report"); after a few tool calls,
`gemini_agent.py say <name> "stop now and report the value of SAFE you read"`. Pass: agy.log shows the message
note within about 10 s of the next tool DONE, a new init with the same conversation id, and the report quotes SAFE
with no second read of agy_session.py in steps.txt. That also proves the T-6032 warn restart for the first time.
**If it fails** (agy refuses or forgets the killed conversation): try a graceful cancel with
CTRL_BREAK (agy reports `finished_reason: "interrupted"` on Ctrl+C), which needs agy started on the runner's hidden
console in its own process group instead of CREATE_NO_WINDOW; that is its own task, and it breaks the warn path
too, so say so to her. Next best after that: `say` at turn end (today) plus stop-and-new-run with the diagnosis.

## Estimate and builder

About **25 minutes** for one Neon worker (T-5995, +114/-16 in the same functions, was about 22 minutes plan to
landing; T-6032, the warn restart itself, about 10), plus 5 minutes probe A and 10 minutes live check for the
orchestrator. Neon is fine: the code copies the warn branch, the tests are mocks, and the worker edits its tree's
copy, not the runner that is running it (T-5867's note). Opus only if the fallback (CTRL_BREAK, console process
groups) is needed: a wrong flag there quietly pops windows on her screen or breaks every runner. The worker can't run
`gemini_agent.py` (REFUSED_SCRIPTS), so both live steps are the orchestrator's.

The orchestrator also rewrites the stale handoff line under "Only a person knows" (the worker can't write
handoff.md).

VERDICT: simplest (if probe A passes, A is simpler and replaces it)
