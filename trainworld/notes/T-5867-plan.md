# T-5867 plan: a stopped Neon worker can be resumed

## Diagnosis
**Premise:** the runner keeps the conversation id only in memory and writes it to state.json at the very end, in `run()`'s `finally` (gemini_agent.py:673). `stop` kills the runner's whole process tree with `taskkill /F /T` (`stop_runs`, gemini_agent.py:817-818 → `end_tree`, :199). So that `finally` never runs, and `stop` writes back the state it read earlier, which has no id. `resume_run` then refuses with "it has no conversation" (:789).

What confirms it:
- The t5777 run `artifacts/trainworld/gemini/agents/t5777-20261208-014844`:
  - Its state.json is `"status": "stopped"` with no `conversation` key.
  - Its runner.txt ends at "agy started, pid 17232", with no "work done" line.
  - Its agy.log line 3, at 01:48:53, is `{"event":"init","conversation_id":"ca9d4098-…"`. So the id was known in the first second. The stop came at 02:18:16.
- agy did keep that conversation: `~/.gemini/antigravity-cli/conversations/ca9d4098-….db`, 5.1 MB. Only our record of its id is missing.
- All 8 stopped Gemini runs have no id in state.json: t5674, t5543, t5777, station-merge-align, ferries-on-tram, busfix, applyall, faremult. None was ever resumed.
- Claude picks its session id before it starts and saves it straight away (claude_agent.py:483-484). Six stopped Claude runs were resumed.
- Not the cause: the leftover presence locks in `~/.gemini/antigravity-cli/presence/`. Every conversation has one (1179 in all), including e2fe111b, which closed normally.
- A resumed agy session keeps its id. In t5777-20261208-021837, the init lines of agy-1.log, agy-2.log and agy.log all show e2fe111b.
- **Guess (not confirmed):** agy can continue a conversation that was killed partway through a tool call. t5777 died with step 153 (a run_command) still ACTIVE. No Gemini run has ever been resumed after a hard kill. Step 5 of the done command tests this.

## Simplest model and invariant
Store the id once, the moment agy prints it, in state.json. That is the run record `stop` and `resume` already read. No new file, no reading the log after a stop, no graceful-stop handshake.

**Invariant:** a Gemini worker whose agy has started has its conversation id in its state.json, however its runner ends.

## What the player will see
Nothing. This is tooling only, so no changelog item.

## Changes
- **agy_session.py `Session`:**
  - Add an optional `on_conversation` argument.
  - `turn()` calls it when the id first appears or changes: the init event at :271-272 and the result event at :281. About 5 lines.
- **gemini_agent.py `run()`:**
  - Pass `on_conversation` to the working Session (:589). The callback sets `state["conversation"]` and calls `save_json(state_path, state)`.
  - The write-up session (:623) continues the same id and needs no callback.
- **gemini_agent.py `run()` finally (:673):**
  - Drop `conversation=sess.conversation if sess else None`, since the state dict already holds the id.
  - This also closes a second way the id gets lost: a resume whose `prepare_run` fails (tree gone, brief unreadable) has `sess` = None, and today it writes None over the saved id.
- **Unchanged:** `stop_runs` and `resume_run`, which claude_agent.py shares. `stop` already writes back what it read, which will now hold the id, and `resume` already refuses a run without one.
- **No "still held" check for Gemini.** agy dies with its runner: the job object kills it when the runner closes (agy_session.py:175), and `taskkill /T` walks the tree.
- **Race left open on purpose:** a stop in the first ~2 s, after `stop` has read state.json but before the init event, still loses the id. At that point the worker has done nothing yet.
- **No new unit test.** The fault is in the wiring between `run()` and `Session`, and only a real run shows that.

## Every caller of what changes
- **`agy_session.Session`:**
  - gemini_agent.py:589 gets the callback.
  - gemini_agent.py:623 (the write-up) and gemini_audit.py:89 are unchanged; the argument is optional.
- **state.json `conversation`:**
  - gemini_agent.py:591 passes it to agy on a resume.
  - `resume_run` checks it at :789 (through key "conversation", :808).
  - `stop_runs` writes it back at :826.
- **Tests:**
  - test_claude_agent.py:241-257 (`test_gemini_resume_continues_the_conversation_in_the_same_run`) writes `"conversation": "conv-1"` and goes through `gemini_agent.resume`. :284 calls `continued`. Both paths are unchanged and should still pass.
  - test_build_live.py:87 and :99 call `stop_runs`, which doesn't change.
- **claude_agent.py** uses `stop_runs`, `resume_run` and `continued` with its own `session_id` field. It is not affected.
- **Unrelated:** next_gemini_orch.py:191 and test_orch_watchdog.py:140 read a different "conversation", the orchestrator's own.

## Who builds it: Neon, per her setting
A Gemini worker can build and check this under the agy rules. I worked this out from the regexes and did not run `worker_allowlist.py`; the orchestrator should confirm the two test commands below with it.
- **Writes:** its file tools may write anywhere in its tree except `PROTECTED`: the bookkeeping docs, .git and the shared links (gemini_agent.py:107, worker_allowlist.py:86). `trainworld/tools/*.py` is not in that list.
- **Checks it can run:**
  - `venv/Scripts/python.exe -m unittest trainworld/tools/test_claude_agent.py`
  - `venv/Scripts/python.exe -m unittest trainworld/board/test_build_live.py`
  - `node trainworld/checks/gates.mjs --change fix`
- **Why the tests are allowed:** `-m unittest` is allowed (worker_allowlist.py:60, 145). `agy_deny` (:235) refuses only a refused script's name right after a space or slash, and `test_claude_agent.py` is not one.
- **Both tests import gemini_agent, and through it agy_session,** so a syntax error in either file fails them. That replaces the `py_compile` step.
- **What it can't run:** anything that names gemini_agent.py after python, so neither `-m py_compile` nor `-m ruff check` on it.
  - `agy_deny` has no ruff exception. Claude's `_RUN_REFUSED` does (worker_allowlist.py:315).
  - It isn't needed: the landing's quick checks run ruff on every changed tools/ .py (agent-tree.mjs:634, `ruffOwn`).
- **Editing these files doesn't touch its own runner.** The runner loaded the main tree's gemini_agent.py and agy_session.py (`start` passes the main script's absolute path, gemini_agent.py:758). The worker edits its tree's copies.
- **The real stop-then-resume belongs to the orchestrator** whatever the worker kind: gemini_agent.py is in `REFUSED_SCRIPTS` (worker_allowlist.py:70-71).
- **To file, not fixed here:** `agy_deny` and Claude's `_RUN_REFUSED` are two copies of the refused-script rule that disagree on `-m ruff check` (worker_allowlist.py:235 vs :315).

## Done command
- **The worker's own checks:** the two unittest commands and gates.mjs above.
- **The orchestrator, at landing, about 10 min:**
1. Write a throwaway brief: "Read trainworld/tools/agy_session.py and note the class it defines and the value of SAFE. Then run `npm run check --prefix trainworld/app` and report both, ending with END OF REPORT."
2. Start it: `venv\Scripts\python.exe trainworld/tools/gemini_agent.py start t5867-probe --brief <file> --new-tree --timeout 15 --trial`
3. Within a minute, the run folder's state.json has `conversation`. This checks the invariant while the run is still going.
4. While the typecheck runs (agy.log shows `npm run check` ACTIVE), run `gemini_agent.py stop t5867-probe`. state.json should then say stopped and still hold the id.
5. Run `gemini_agent.py resume t5867-probe --note "You were stopped on purpose. Don't rerun anything; report the class name and SAFE value you read before the stop."`
   - Pass: no "can't resume"; the new agy.log init line shows the same id; the report names `Session` with no new view_file of agy_session.py in steps.txt.
   - This also settles the guess about resuming a conversation killed partway through a tool call.
6. Remove the probe tree with agent-tree.mjs.
- **If step 5 fails** because agy can't continue a killed conversation, the next fix is a graceful stop: `stop` asks the runner to end its turn, and the runner closes agy's stdin with the 20 s grace that the timeout write-up already uses (agy_session.py:298-316). That would be filed as its own task, not added here.

## Production files (overlap check)
trainworld/tools/agy_session.py, trainworld/tools/gemini_agent.py

## Size
One Neon worker, about 25 minutes (two files, about 10 lines, two test runs and gates), plus about 10 minutes of the orchestrator's time for the probe. I didn't run `agent_tokens.py stats`; the orchestrator should confirm the estimate with it.

Note: in the first round, besides Read, Grep and Glob, I ran two read-only PowerShell commands (Get-Content and Get-ChildItem) to look at the agy log and the lock folder. Nothing was changed.

Plan: PASS
VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: none in the code (readers above, test_claude_agent.py added); the worker's checks are the two unittest files plus gates.mjs, with no py_compile, since a worker may not name gemini_agent.py; ruff on both files runs at landing; one guess left, that agy can continue a conversation killed partway through a tool call, which step 5 of the orchestrator's done command settles
