# T-8087 plan: the brief stops sending builders to the compile check before a test

**Present state.** `agent_cargo.py` is already right: since cc7916a05 (T-7804) only `test --full` runs `compile_check` first, a filtered
run goes straight to its build (`_execute`, the `cmd == "test" and full` line). The checks T-7775 saw just before a test (T-7883, T-7751)
were started by the builders themselves. Their brief still describes the old tool: `brief.py` `TEST_LINE` says test "checks what it builds
first", and says to run `check` before reporting without saying it isn't needed before a test.

**Rule:** while working, a builder runs `test` alone; `check` runs once, after the last edit, because the report is held until it passes.

1. `tools/brief.py` `TEST_LINE`, first two sentences:
   - old: "For sim/, run python trainworld/tools/agent_cargo.py test while you work (it checks what it builds first). Run agent_cargo.py
     check once before reporting a sim/ change (the report is held until it passes)."
   - new: "For sim/, run python trainworld/tools/agent_cargo.py test while you work, with no agent_cargo.py check before it: the test
     build finds the same errors. Run check once, after your last edit, before reporting a sim/ change (the report is held until it passes)."
2. `tools/brief.py`, the "Code written first" line: "once one filtered test of your own case passes and agent_cargo.py check is clean" ->
   "once one filtered test of your own case passes, and then agent_cargo.py check is clean".
3. The comment above `TEST_LINE` ("a check compiles in seconds where a test build takes minutes") goes: on a busy evening it is 4 to 6 minutes.

**Left out on purpose:** a refusal in `agent_cargo.py check` when no test ran yet. It would be a new gate, and it would stop the one check
that is wanted (a change with no test of its own). A stamp that lets `check` skip the suite a test just built would be a second record to keep right.

**Deletes:** the stale half sentence and the comment. **Player text, changelog:** none.

**Checks:** `venv/Scripts/python.exe trainworld/tools/test_brief.py` (no test names this text today). No Rust build, no game run.
**Stop if** another file turns out to hold its own copy of the sentence: change it there too and name it.

It doesn't touch `agent_cargo.py`, so it needn't wait for 57882e823.

## Production files

- `trainworld/tools/brief.py#TEST_LINE#build`
