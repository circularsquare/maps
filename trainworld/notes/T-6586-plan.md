# T-6586 plan: Astra workers take messages and ask questions mid-run (and the other Astra gaps)

Written 12-14 against master 3c0b3b026 (T-6584 landed), revised after Neon's check (notes/T-6586-check.md) and the
spike. Paths are under `trainworld/tools/` unless they say otherwise. Codex facts come from the installed npm CLI 0.177.3:
its help text, `app-server generate-json-schema`, and strings in codex.exe, all in artifacts/trainworld/scratch/planner-t6586/.
The one spike that was run is spike_hook.py, whose results are in spike.out there.

## Plan check findings (T-6586-check.md "5. gaps", each checked against the code)
1. **The write guard would block delivered.json from the hook: right, folded.** The hook inherits the worker env, so
   `twpaths.writable()` (:206-224) lets it write only its tree, scratch and the `WORKER_FLAGS` files (:34, :219).
   `TW_WORKER_DELIVERED` joins `WORKER_FLAGS`, and `worker_env` sets it. The temp file is `delivered.json.tmp`, which the
   file prefix covers. A test was added in test_twpaths.py.
2. **Resume set aside no question files, and `"hook"` was lost: right, folded.** codex_agent.py :276-280 set aside no question
   files, while `continued` (gemini_agent.py :546) drops `questions`. A stale question.json would be sent again. Both files
   are now set aside, and `"hook"` is set after the resume branch.
3. **Tests and wrappers: right, folded.**
   - test_gemini_agent.py:536 asserts question.py's old text, so it changes with it.
   - gemini_agent keeps a one-argument `say_cmd(a)` (test :312, :564).
   - Claude's deny list has its own hand list of folders (claude_agent.py:67 `_PROTECTED_DIRS`). Rather than adding `.codex`
     to it, `worker_deny_rules` denies `<p>/**` for every protected entry, so `_PROTECTED_DIRS` goes.
4. **Cleanup on stop, and resuming only after a clean exec: right, folded.** codex `stop` takes the live runs' trees before
   `stop_runs` marks them stopped. The post-exec resume for unread lines needs `rc == 0`, no event errors, and a thread id.
5. **Done command form: right, folded.** The test files run by path.
- Also from the check: the tick reads codex.jsonl only until the thread id is known. Folded.

## How text reaches a running `codex exec` (settled)
- **A PostToolUse command hook, given on the command line.** The run passes
  `-c hooks.PostToolUse=[{hooks=[{type="command",command='<venv python> <tools>/worker_messages.py hook <run dir>'}]}]`
  together with `--dangerously-bypass-hook-trust`.
  - The spike's variant A (this form plus the flag) had the model repeat the hook's word after one tool call.
  - Variant C (no flag): the hook ran, but the model never saw its output. So the flag is required.
  - The hook prints `hookSpecificOutput.additionalContext`, the form tree_guard.py already uses for Claude's time warning.
  - The message arrives when the current tool call ends, as with Neon: no restart and no new run.
- **Sandbox facts from the spike:** Codex's sandbox already refuses writes to `<cwd>/.codex`, and `%TEMP%` is writable.
- **Rejected:**
  - `codex queue`: it serves daemon threads, and mid-turn mailbox pre-emption is "under development, off".
  - app-server `turn/steer`: real steering, but the runner would have to become a JSON-RPC client. Several landings.
  - Kill and `exec resume` at a quiet moment: it ends a turn, and it isn't needed now that the hook works.

## Simplest model and invariant
- **Each line of `<run dir>/messages.jsonl` reaches the worker exactly once.** The number delivered is stored once, in
  `<run dir>/delivered.json`. Only the path handing lines over writes it, never two at once:
  - the runner, at a turn end or restart;
  - the question pump, when it answers;
  - Astra's hook. The hook hands over nothing while a question waits (question.json n > reply.json n). That covers Codex
    polling the waiting question.py, or running a call beside it.
- **Why the count leaves state.json:** the runner holds state in memory and saves it whole, so a count the hook wrote
  there would be overwritten. That would be two owners of one number.
- **One module owns say, question and delivery for every runner**: the new `worker_messages.py`. gemini_agent.py and
  codex_agent.py call it, question.py stays the worker's side, and the hook is the module's `hook` entry point.

## Changes
- **worker_messages.py (new)**, moved from gemini_agent.py unchanged except where noted: `MESSAGES`, `MESSAGE_PROMPT`,
  `INTERRUPTED`, `messages`, `unread`, `_waiting_question`, `ask_roles`, `question_msg`, `pump_question`, `deliver`, `say_cmd`.
  - `DELIVERED = "delivered.json"`.
    - `delivered(run_dir, state)` reads the file. A run folder from before this landing has none, so it falls back to the
      old `state["messages_delivered"]`; a resumed old Neon run then doesn't get its messages twice.
    - `mark_delivered(run_dir, n)` writes `delivered.json.tmp`, then `os.replace`.
  - `question_msg` names the runner script it is given (`gemini_agent.py say` or `codex_agent.py say`).
  - `pump_question` writes delivered.json before reply.json, so a hook between the two writes can't send the answer twice.
  - `deliver` takes a `note` callable in place of `sess.note`, because Codex has no agy session.
  - `say_cmd(a, runs_dir, label)`. A live Astra run whose state lacks `"hook": true` (started before this landing) gets
    "started before say reached Astra: it gets messages at its next resume", and nothing is written.
  - `hook(run_dir)` (CLI `worker_messages.py hook <run dir>`) reads the hook JSON on stdin.
    - Unless a question waits, it marks unread lines delivered and prints PostToolUse additionalContext: the `deliver`
      text and the "act on it" sentence of `INTERRUPTED`.
    - It also prints the time warning, once (`worker_clock.warn_once`).
    - Nothing to say, or any error: print nothing and exit 0. A broken hook must never block a tool call.
  - `QUESTION_LINE`: the "ask before you guess" prompt line (now gemini_agent.PROMPT :194-197), shared by both prompts.
- **gemini_agent.py**:
  - Delete the moved code and import it from worker_messages. Keep the names tests use, and keep `say_cmd(a)` as a
    one-argument wrapper.
  - `worker_env` sets `TW_WORKER_DELIVERED` beside `TW_WORKER_QUESTION`.
  - `list_runs` and `turn_end` read the count through `delivered()`.
- **codex_agent.py**:
  - `run`:
    - `worker_env(..., question=run_dir / question.QUESTION)`. question.py's allow rule is already in
      `worker_allowlist.codex_rules` (it runs outside the sandbox).
    - The resume `set_aside` adds `question.QUESTION` and `question.REPLY`. `state["hook"] = True` is set after the resume branch.
    - The tick runs `pump_question` beside `pump_spinning`. While `thread_id` is empty, it also saves it from the
      `thread.started` event (`codex_audit.read_events`). A `stop` before the first exec ends can then still be resumed.
    - After an exec ends with `rc == 0`, no event errors, a thread id, unread lines and time left, the loop resumes the
      thread. The prompt is the `deliver` parts plus `MESSAGE_PROMPT` (when a report came) or the carry-on line. It
      combines with a held report the way gemini's `turn_end` does, and the lines count as delivered, not as a hold.
  - `worker_prompt` adds `QUESTION_LINE`.
  - `build_codex_cmd` passes the hook command for working runs, and none for the read-only write-up.
  - `stop` takes the live runs' trees, calls `stop_runs`, then `cleanup_rules` on each of those trees.
  - `main` passes `say=True` and sends `say` to `worker_messages.say_cmd`.
- **codex_audit.py `codex_cmd`**: new argument `hook_cmd`. When it is set, add the `-c hooks.PostToolUse=...` form above
  (timeout 10 s) and `--dangerously-bypass-hook-trust`. All Codex flags stay in this one function.
- **twpaths.py**: `WORKER_DELIVERED = "TW_WORKER_DELIVERED"` joins `WORKER_FLAGS`. `.codex` joins `BOOKKEEPING`.
  - Codex already refuses Astra's own writes there.
  - But with the bypass flag, a `.codex/hooks.json` or config.toml in a tree would run, outside the sandbox, at Astra's
    next exec in that tree. Neon and Claude workers in the same tree could plant one. The entry closes that for them:
    gemini_agent.PROTECTED and Claude's deny list both read this list.
- **claude_agent.py `worker_deny_rules`**: deny `Edit(<p>/**)` and `Write(<p>/**)` for every PROTECTED entry. `_PROTECTED_DIRS` goes.
- **worker_clock.py**: new `warn_once(env)` holds the time-warning check now inline in ops/tree_guard.py `main` (:96-110).
  tree_guard and the hook both call it. Astra gets a warning for the first time: today nothing in a Codex run reads
  TW_WORKER_WARN_AT.
- **question.py**: the outside-a-run text becomes "only inside a Neon or Astra worker run". The docstring names both `say`s.
- **Docs**: docs/orchestrator/agents.md :70 (say works for Astra too), docs/code-map.md :534 (worker_messages.py), and notes/T-6230.md
  "How to run". At landing the orchestrator changes trainworld/CLAUDE.md :129 "a Neon worker asks its question" to "a
  Neon or Astra worker" (a bookkeeping file).

## Readers, from a search
- `MESSAGES` / `messages` / `unread`: gemini_agent.py:645, :660, :796, :825, :930, :1024, :1097, :1218, :1220; test_gemini_agent.py:66, :143, :147, :319, :335, :394, :775.
- `messages_delivered`: gemini_agent.py:660, :732-734, :799-800; test_gemini_agent.py:84-85, :99, :198, :442, :858, :879, :899, :922, :944 (these read delivered.json now).
- `pump_question` / `question_msg` / `_waiting_question`: gemini_agent.py:672-751, :921, :1099, :1221; test_gemini_agent.py:407-521.
- `say_cmd`: gemini_agent.py:1204, :1304; test_gemini_agent.py:312, :564. `INTERRUPTED` / `MESSAGE_PROMPT`: gemini_agent.py:836, :966; test_gemini_agent.py:875, :897, :920.
- question.py's text: question.py:47; test_gemini_agent.py:536.
- `WORKER_QUESTION` / `WORKER_FLAGS`: twpaths.py:33-34, :219; gemini_agent.py:509-511; question.py:45; test_builder.py:114; test_twpaths.py:123.
- `TW_WORKER_WARN_AT` / `TW_WORKER_WARNED`: ops/tree_guard.py:97-99 (the only reader); set by claude_agent.py:425-427 and codex_agent.py:314-316.
- `BOOKKEEPING`: codex_agent.py:156; gemini_agent.py:125 (PROTECTED, read by claude_agent.py:105). `_PROTECTED_DIRS`: claude_agent.py:67, :108.
- `codex_cmd`: codex_agent.py:148, :152; codex_audit.py:360. `set_aside` on resume: codex_agent.py:276; gemini_agent.py:875.
- Owners: worker_messages.py (delivery and questions), codex_audit.codex_cmd (Codex flags), twpaths (BOOKKEEPING and WORKER_FLAGS), worker_clock (the warning).

## Deletes
- gemini_agent.py: the moved block (:634-751, :794-809, :1204-1227 apart from the wrapper) and the question line in `PROMPT`.
- ops/tree_guard.py: the inline warning block (:96-110). claude_agent.py: `_PROTECTED_DIRS`.
- `state["messages_delivered"]` as a written field. The read fallback in `delivered()` goes once no run folder from before this landing can be resumed.
- notes/handoff.md "Only a person knows": the "Astra can't git add during a rebase" line (fixed by T-6584; this is the orchestrator's file).

## Other gaps between Astra and Neon/Claude workers
| Gap | Where | Landing |
|---|---|---|
| say and question | this plan | this one |
| No time warning: TW_WORKER_WARN_AT is set and nothing reads it | codex_agent.py:314; tree_guard is a Claude hook | this one (same hook) |
| `stop` before the first exec ends leaves no thread_id, so `resume` fails | codex_agent.py:335-338 | this one (the tick saves it) |
| `stop` leaves `<tree>/.codex/rules/astra.rules` behind | codex_agent.py:417 runs only in `finally` | this one |
| Other workers may plant `<tree>/.codex` hooks or config, which the bypass flag would run | twpaths.BOOKKEEPING | this one |
| git add in a rebase (.git/worktrees/<t>/index.lock) | agent-tree.mjs continue | done, T-6584 (3c0b3b026) |
| `%TEMP%` writes | the spike: writable | none |
| The report footer has no refused-call count, so permission holes go unseen (Neon's footer lists them) | codex_agent.py `_summary`; refusals are in codex.jsonl | own task, about 40 min |
| Neon's first runs were asked which permissions they lacked; Astra never is | gemini_agent.py:208, :1005 | own task, about 30 min, sharing QUESTION and the rounds file by kind |
| `claude_agent.py` workers have no say or question either | claude_agent.py | own task, about 30 min: worker_messages.hook as a Claude PostToolUse hook |
| Scratch scripts can't reach the hosted game (no network in the sandbox) | by design: `<tree>-probe.mjs` runs outside | none |
Everything else already matches: game hosting (`prepare_run`), agent_cargo.py and the checks (trusted entry points),
spinning alerts, report holds, the write-up at the time limit, reports and the inbox.

## What the player will see
Nothing. No game change, no player text, no changelog item.

## Not asked for
- Should the three follow-ups above (refused-call count, the first-runs permission question for Astra, say for Claude workers) be filed? I'd file all three.

## Edit time and derived state
- Edit time: not a game change. The hook is one Python start per Astra tool call (about 0.1 s) that reads two small files.
  The tick reads codex.jsonl only until the thread id is known.
- Derived state: nothing new. delivered.json is the one stored count, replacing a copy in state.json.

## Production files (for `--files`)
- trainworld/tools/worker_messages.py#* (new)
- trainworld/tools/gemini_agent.py#worker_env#list_runs#turn_end#say_cmd#PROMPT#run (and the moved block)
- trainworld/tools/codex_agent.py#run#worker_prompt#build_codex_cmd#stop#main
- trainworld/tools/codex_audit.py#codex_cmd
- trainworld/tools/question.py#main
- trainworld/tools/twpaths.py#WORKER_DELIVERED#WORKER_FLAGS#BOOKKEEPING
- trainworld/tools/worker_clock.py#warn_once
- trainworld/tools/ops/tree_guard.py#main
- trainworld/tools/claude_agent.py#worker_deny_rules#_PROTECTED_DIRS
- Tests: trainworld/tools/test_worker_messages.py#* (new), test_gemini_agent.py, test_codex_agent.py, test_codex_audit.py, test_twpaths.py
- Docs: trainworld/docs/orchestrator/agents.md, trainworld/docs/code-map.md, trainworld/notes/T-6230.md

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_gemini_agent.py trainworld/tools/test_worker_messages.py trainworld/tools/test_codex_agent.py trainworld/tools/test_codex_audit.py trainworld/tools/test_twpaths.py trainworld/tools/test_worker_allowlist.py`, then `node trainworld/checks/gates.mjs --change tooling`.
- Tests must show:
  - the hook prints additionalContext once per unread line, and nothing on a second call;
  - it prints nothing while a question waits, and once `pump_question` answers, it doesn't send that line again;
  - `delivered()` falls back to an old state's `messages_delivered`;
  - under the write guard, with the worker env, the hook process may write delivered.json and its .tmp (test_twpaths.py, beside :119-125);
  - a resumed Astra run sets aside an old question.json;
  - Codex `say_cmd` refuses a live run without `"hook"`;
  - `codex_cmd` with `hook_cmd` has the hook override and the bypass flag, and without it has neither;
  - `worker_deny_rules` denies `.codex/**`;
  - `warn_once` warns once, and only before the deadline (as test_worker_allowlist.py:529-547 covers through tree_guard).
- Fixtures: test_gemini_agent.py's run-dir setup (:60-100) and its question.py subprocess test (:500-521).
- Live check (orchestrator, before landing, about 5 min): from the tree, `codex_agent.py start t6586-live` with a brief
  that runs `git status` three times. Then `say t6586-live "the word is PLUM"`; the report must contain PLUM.
- t6551 and t6462 are not restarted. Their runners keep the code they loaded. On the new code, `list`, `stop` and `resume`
  read their state as before, and `say` answers that they get messages at their next resume.

## Estimate and builder
- Similar finished work: T-6014 (say and question for Neon, +225/-23, one landing), T-6231 (codex_agent, +701),
  T-6584 (Astra, 4 min).
- About +360/-240 lines, mostly moved: **60-80 min**. Builder: **Astra** (codex_agent.py), tooling.
- The builder can't run Codex from its sandbox, so the live check is the orchestrator's.

VERDICT: simplest
