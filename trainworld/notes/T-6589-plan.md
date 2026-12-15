# T-6589 plan: claude_agent.py workers take messages and ask questions mid-run (and the other Claude gaps)

Written 12-14 against master 4ca726836 (T-6586 landed). Land after T-6587, which adds `worker_messages.footer_parts`,
`PERMISSIONS_ASK`, `permissions_due` / `permissions_asked` and notes/agent-rounds.json, all used here. Paths are under
`trainworld/tools/` unless they say otherwise. Neon's check passed this plan before the two additions below; her words
(12-14) put them in: what one kind of worker has, the others get too.

## Added after the check: Claude's refused count and permissions question
- **Refused calls**: `claude -p --output-format json` lists them as `permission_denials` (`tool_name`, `tool_input`).
  547 of 690 Claude run results have some (Bash 2,983, Write 59, PowerShell 38). Claude's footer counts none today,
  though TASKS.md said it did. Each invocation's own list is read from its stdout, so they add up over the loop, held
  reports and the write-up; nothing is stored.
- **Permissions question**: the first three Claude runs that end `done` are asked T-6587's `PERMISSIONS_ASK` (kind
  "claude"), with the refused list, in the same session. One owner of the text, rounds and file, as for Neon and Astra.

## Simplest model and invariant
- T-6586's invariant, unchanged: **each line of `<run dir>/messages.jsonl` reaches the worker exactly once**, counted
  in `delivered.json`, written only by the path handing lines over (the hook, the question pump, the runner at a turn
  end). A Claude run becomes a third caller of `worker_messages`; no new state.
- Claude Code already runs command hooks (tree_guard is a PreToolUse one), and a PostToolUse hook's
  `hookSpecificOutput.additionalContext` reaches the model, the form `worker_messages.hook` prints. So the same entry
  point is added as a PostToolUse hook. Nothing simpler: without a hook a message would wait for the turn's end.

## Changes
- **claude_agent.py**:
  - `worker_hooks(run_dir=None)`: given a run dir, adds a PostToolUse entry (matcher `.*`, timeout 10) running
    `<venv python> <maps>/trainworld/tools/worker_messages.py hook "<run dir>"`, posix paths like tree_guard's line.
    `worker_settings(tree, run_dir=None)` passes it on. builder.py, claude_play.py and the dry run pass none, so
    tw-builders get no hook and no question line (they have SendMessage).
  - `run`:
    - `worker_env(..., question=run_dir / question.QUESTION)`, which also sets `TW_WORKER_DELIVERED`.
    - `run_env["BASH_MAX_TIMEOUT_MS"] = (question.WAIT_MIN + 3) minutes`, so question.py's wait fits one Bash call.
    - The prompt gets `worker_messages.QUESTION_LINE` plus "give that Bash call a timeout of 1080000" (run only, not
      `worker_prompt`, which builder.py shares).
    - The resume `set_aside` adds `question.QUESTION` and `question.REPLY`; `state["hook"] = True` after the resume branch.
    - The tick runs `worker_messages.pump_question(..., runner="claude_agent.py")` beside `pump_spinning`.
    - Turn end: a session that ends with `done`, unread lines and time left is resumed with the `deliver` parts and
      `gemini_agent.followup_prompt(parts, held, done)`, the way codex_agent's loop does.
    - Each `claude -p` result's denials (new `denials(stdout)`: "Tool: command" texts, cut to 60 characters) are added
      to the run's list; `parse_result`'s tuple stays as it is.
    - A run ending `done` with a session id while `permissions_due("claude")` gets one more resume with
      `PERMISSIONS_ASK` (worker settings, up to 10 minutes, output to `claude-perm.json`, in the resume `set_aside` list).
      The answer is cut at `ANS_MARK` (`_strip_marker` takes the mark) and goes under "Permissions", "(no answer)" if
      none; `permissions_asked("claude", ...)` either way.
  - `_summary` adds `worker_messages.footer_parts(refused=..., undelivered=..., questions=state.get("questions"))`.
  - `main`: `parse_agent_cli(..., say=True)`; `say` goes to `worker_messages.say_cmd(a, runs_dir(), "Claude")`.
  - Docstring: say and question.py work for Claude workers.
- **worker_messages.py `say_cmd`**: the pre-hook check covers every runner but Neon (`label != "Gemini"`), not only
  Astra: a live run without `"hook"` gets "started before say reached <label>: it gets messages at its next resume".
- **question.py**: "only inside a Neon, Astra or Claude worker run"; the docstring names `claude_agent.py say`.
- **Docs**: docs/orchestrator/agents.md :70-72 (`claude_agent.py say` for Claude) and :82-83 ("A Neon worker's question"
  becomes any worker's). At landing the orchestrator changes trainworld/CLAUDE.md "A failing test" ("a Neon worker asks
  its question") to "a Neon, Astra or Claude worker" (a bookkeeping file).

## Readers, from a search
- `worker_hooks`: claude_agent.py:117, :162, :249; claude_play.py:84-86, :105; test_worker_allowlist.py:471;
  test_claude_agent.py:163; test_claude_play.py:131 (all without a run dir: unchanged).
- `worker_settings`: claude_agent.py:153, :353, :414; worker_allowlist.py:852; test_claude_agent.py:57, :110, :163;
  test_worker_allowlist.py:121, :220, :323. `worker_prompt`: claude_agent.py:190, :341, :411; builder.py:543.
- `say_cmd`: worker_messages.py:222, :234; gemini_agent.py:1030-1031, :1108; codex_agent.py:539;
  test_worker_messages.py:34, :74. `parse_agent_cli(say=)`: gemini_agent.py:1034, :1099; codex_agent.py:530.
- question.py text: question.py:8, :47; test_gemini_agent.py:536 (asserts the old text).
- `worker_env` / `WORKER_QUESTION`: gemini_agent.py:455-477; claude_agent.py:422; test_builder.py:114 (a builder's
  env has no question file: stays so).
- Claude resume `set_aside`: claude_agent.py:389-390. `parse_result`: claude_agent.py:284, :442, :472 (unchanged);
  `_summary`: claude_agent.py:328, :493. `_strip_marker`: claude_agent.py:204, :300; codex_agent.py:166. Time warning: tree_guard (PreToolUse) and the new hook both
  call `worker_clock.warn_once`, whose flag file keeps it to one warning.
- Owners: worker_messages (delivery, questions, footer parts), claude_agent.worker_hooks (Claude's hook list).

## Deletes
- worker_messages.say_cmd's Astra-only branch (folded into the general check). Nothing else.

## What the player will see
Nothing. No game change, no player text, no changelog item.

## Not asked for
- tw-builders (Claude subagents) keep SendMessage and get no question line. Give them question.py too? I'd leave it:
  SendMessage already reaches them, and their questions come back as reports.

## Edit time and derived state
- Not a game change. One Python start per Claude tool call (about 0.1 s), as for Astra.
- Derived state: none new; delivered.json stays the one count.

## Production files (for `--files`)
- trainworld/tools/claude_agent.py#worker_hooks#worker_settings#run#_summary#main#denials
- trainworld/tools/worker_messages.py#say_cmd
- trainworld/tools/question.py#main
- Tests: trainworld/tools/test_claude_agent.py, test_worker_messages.py, test_gemini_agent.py
- Docs: trainworld/docs/orchestrator/agents.md

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_claude_agent.py trainworld/tools/test_worker_messages.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_builder.py`, then `node trainworld/checks/gates.mjs --change tooling`.
- Tests must show: `worker_settings(tree, run_dir)` has the PostToolUse hook naming that run dir, and without a run dir
  has none; a run's env has the question and delivered files and the Bash timeout; a finished session with an unread
  line is resumed once with it and marks it delivered; `say_cmd` refuses a live Claude run without `"hook"`; the
  Claude footer counts questions and says "2 refused (...)" for two denials over two invocations; a done run with
  "claude" rounds left gets a Permissions section and bumps "claude" only (test root's notes/), none left: no extra
  resume. Patch `worker_messages.ASK_ROUNDS` to 0 in the other run tests, as T-6587 does for Astra.
- Fixtures: test_claude_agent.py `ResumeTests` (:203) for a faked run; test_codex_agent.py:215
  `test_resumed_worker_delivers_a_late_message_in_the_same_thread` for the turn-end resume.
- Live check (orchestrator, ~5 min): `claude_agent.py start t6589-live` with a brief to run `git status` three times,
  then `claude_agent.py say t6589-live "the word is PLUM"`; the report must contain PLUM.

## Estimate and builder
- Similar: T-6586 (Astra's say and question, +383/-258 with the move), T-6014 (Neon's, +225/-23). This reuses all of it:
  about +130/-15 with the two additions, **45-55 min**, not a 20-minute trivial launch. Builder: **Astra**, tooling. The builder can't start
  claude -p from its sandbox, so the live check is the orchestrator's.

VERDICT: simplest
