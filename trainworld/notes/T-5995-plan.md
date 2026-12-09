# T-5995 plan: message a running Neon worker (`gemini_agent.py say`)

Her 12-09: "yes lets file and do it"; "midturn isnt that important. just meant midsession". Change kind: tooling.

## Simplest model

- **One owner per piece.** The messages are `<run dir>/messages.jsonl`, one JSON line each (`{"at", "text"}`), written
  only by `say` (append, one write per line). How many the runner has delivered is one number, `messages_delivered`, in
  the run's state.json, which the runner already owns. Unread = the file's complete lines after that count. No flags,
  no second copy, no rename dance; a line still being written (no trailing newline) is skipped until the next look.
- **One delivery function at one place.** `agy_session.work` gets an optional `after(reported)` callback, asked at the
  end of every turn: it returns the next message to send, or None. None keeps today's behaviour (CARRY_ON / WRAP_UP
  nudges; a reply with the marker ends the work). gemini_agent's `turn_end(reported, ...)` is that callback and does both
  delivery points: report not given -> waiting messages + CARRY_ON (instead of the bare CARRY_ON, so the refusal advice
  stays); report given -> report_held (T-5755) and waiting messages together, then "reply with your report again".
  This also folds run()'s `while True` held-report loop into work(): report_held moves into turn_end, one loop not two.
- Message turns don't count as nudges. The wrap-up scribe, the permissions QUESTION and gemini_audit.py pass no `after`
  (unchanged). Messages still unread when the run ends go in the report footer ("1 message not delivered").

## Files changed

- `trainworld/tools/agy_session.py`: `work(..., after=None)` (about 10 lines).
- `trainworld/tools/gemini_agent.py`: `MESSAGES`, `messages(run_dir)`, `unread(run_dir, state)`, `turn_end(...)`
  (takes unread, bumps `messages_delivered`, save_json, `sess.note("orchestrator message N: <first 200 chars>")` in
  agy.log), `MESSAGE_PROMPT`; run() passes `after=lambda r: turn_end(r, ...)` and drops its held loop; `say_cmd(a)`;
  `list_runs` appends "  N unread" when N > 0; `summary()` takes the undelivered count; docstring usage + one paragraph.
  `parse_agent_cli(..., say=False)` adds the `say` subparser only when asked: claude_agent.py shares this parser and
  falls through to `list` for any unknown cmd, so an unconditional `say` there would silently list runs.
- `trainworld/tools/test_gemini_agent.py` (new).
- `trainworld/docs/orchestrator-ref.md` line 45 (the resume line): "To tell a running worker something: SendMessage for
  a builder, `gemini_agent.py say <name> "<text>"` for a Neon worker (read at its next turn end, before its report is
  taken); once ended, `resume <name> --note`."

`say <name> "<text>"`: latest run of that name (as resume_run picks it); live = status running and `alive(pid)`.
Live: append, print "message left for <name> (N unread); it is read when its current turn ends, at the latest before
its report is taken. Run folder: ...". Not live: write nothing, print "<name> is not running (<status>, run folder ...):
use resume <name> --note \"...\"", exit 1. Message wording (agent-facing, not player text):
"A message from the orchestrator (<time>):\n<text>" per message, then CARRY_ON, or after a report: "Your report was not
taken yet. Act on the message in this session, then reply with your report again, covering the whole task, ending
with the line END OF REPORT." A held report puts held_prompt's text after the messages instead.

## Readers (by search, pasted)

`grep report_held|held_prompt|agy_session.work(|CARRY_ON|WRAP_UP|list_runs|run_rows(` in tools/*.py:
- agy_session.py:331 `def work` / :339 CARRY_ON, WRAP_UP: the only definition; signature grows a keyword, default None.
- gemini_agent.py:635 main session (gets `after`), :655 scribe and :670 QUESTION (no `after`), :637-641 held loop (folded).
- gemini_audit.py:93 `agy_session.work(sess, prompt, MARK, ..., max_nudges=6)`: unchanged, no `after`.
- builder.py:232-233, claude_agent.py:495/502: call report_held/held_prompt directly; both stay as they are.
- claude_agent.py:613 `gemini_agent.parse_agent_cli(` and :622 `gemini_agent.list_runs(`: say off by default; list
  shows no unread for Claude runs (no messages file).
- handoff.py:116 `ga.run_rows(`: rows unchanged (unread is added in list_runs only).
- tests: test_claude_agent.py:156-163 (report_held, held_prompt, stop_reason: unchanged), test_builder.py:123-128 (mocks
  report_held: unchanged), test_orch_status.py:59-84 (run_rows/list_runs output: no messages file, so no new text).
- agy.log readers: gemini_agent.final_reply resets on `## ... user message ...` lines; agent_watch.py:283 matches
  `## <time> (start|user message|closed)`. The new note must not contain " user message " (it says "orchestrator message").
- state.json `messages_delivered`: continued() keeps it on resume (not in `over`), stop_runs rewrites state from the
  loaded dict (keeps it), set_aside doesn't move messages.jsonl, so a resumed run keeps one count and one file.

## Done command and tests

`venv\Scripts\python.exe -m unittest trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py trainworld/tools/test_orch_status.py trainworld/tools/test_builder.py`
A worker may run it: worker_allowlist.PY_MODULES has "unittest" (py_runs `-m (unittest|pytest|py_compile)`). It may
not run `gemini_agent.py` itself (REFUSED_SCRIPTS), which is right: `say` is the orchestrator's. Plus `ruff check` on
the two tools and `node trainworld/checks/gates.mjs --change tooling`. No game, no benchmarks.

test_gemini_agent.py, a FakeSession (scripted `turn(text, deadline)` results, records sent texts and `note()` lines),
report_held mocked:
1. Between turns: reply without marker, one message waiting -> next sent text holds the message and CARRY_ON; then a
   marker reply ends the work; `messages_delivered` 1; the note logged.
2. At the report: marker reply with a message waiting -> same session gets the message and "report again"; the second
   marker reply is the result; with report_held also returning a reason, one turn carries both.
3. `say` on a run that isn't live writes nothing and prints the resume --note pointer; on a live one (alive mocked)
   appends one line. 4. `list_runs` prints "1 unread". A half-written last line is not counted.

## Estimate

T-5753..T-5755 (one run, three runner tasks, +292/-142 lines) took about 38 minutes launch to landing. This is about
150 lines with the test: **about 35 minutes**, one run. A real agy check is not part of done (fake session only); the
orchestrator's first real `say` to a Neon worker is the live test.

## What the orchestrator and Anita see

The orchestrator types `gemini_agent.py say <name> "use the cheaper fixture"` and the Neon worker reads it when its
current turn ends, or, if it was about to report, before the report is taken, in the same conversation, the way
SendMessage reaches a builder. agy can work through a whole task in one turn, so "next turn end" is often the report;
nothing interrupts a turn. `gemini_agent.py list` shows "1 unread" next to a run with a message waiting, and the
report footer says when one never got read. Anita sees nothing new herself; her mid-session asks reach Neon workers
without waiting for them to end and be resumed.
