# T-6649 plan: diagnosis runs may print and rerun the failing tests

Written 12-15 against master a94a60e42 by p6643 (Opus planner), from her 12-15 call in docs/orchestrator.md "Diagnosis
before rerun". Nothing here was run.

## Simplest model and invariant
- **Invariant: a diagnosis run's report is taken only when the tree's source files are exactly as they were when the run
  started (notes may differ).**
- **Store once:** the start state is recorded once, at the run's start, as the `run_history.tree_snapshot(tree)` every runner
  already takes (`{path: sha256}` of the tree's uncommitted source files; `is_source` already leaves notes, artifacts and the
  bookkeeping docs out, run_history.py:47-50, :69-98). Today it lives only in a local variable (`before`, gemini_agent.py:718,
  claude_agent.py:437, codex_agent.py:311) and builders have none. It moves into the run's state.json as
  `state["diagnosis"] = {"builder": <model>, "start": <snapshot>}`, written by `prepare_run`, the one start step every runner
  and `builder.py new` share. The hold compares with `run_history.changed_since(tree, start)`; nothing is derived or repaired.
- **The mode is one key in the run's state.** The hold (`report_held`), the worker's environment (`worker_env` sets
  `TW_WORKER_DIAGNOSIS`) and agent_cargo's test gate all read it from there, so no second flag has to stay in step.
- **The 3-run cap is a count of this run's own diagnosis lines in agent_cargo's runs log** (run_history-style: the run's
  `TW_WORKER_RUN`), the same log `rerun_gate` and `pump_spinning` read. Those lines are tagged `diagnosis` and `streaks` skips
  them, so a diagnosis never trips the builder's spinning message or rerun limit.
- **The model rule has one owner**, `worker_models.checker(builder_model)`: Opus for a Gemini build, Neon for anything else.
  It can never return Astra. `prepare_run` refuses a diagnosis whose model isn't `checker(<the tree's build model>)`.
- Nothing simpler works: the hold needs the start state stored somewhere a later process (the builder hook runs once per
  call) can read, and state.json is the run's only record. A runner restoring the files itself would need their content stored
  too and goes past her call (a hold); see "Not asked for".

## What changes for the orchestrator and workers
- **Orchestrator:** after a failed run, a diagnosis is a worker run on the failed tree:
  - `tasks.py launch <name> --task T-x --tree <tree> --review` (read-only kind: no plan, retry or overlap gate, never counted;
    `cmd_launch` tasks.py:714-747), then
  - Neon: `gemini_agent.py start <name> --brief <file> --task T-x --tree <tree> --model neon --diagnosis`, or
  - Opus: `builder.py new <name> --brief <file> --task T-x --tree <tree> --model opus --diagnosis` and the Agent call it prints.
  - The wrong model is refused at start with the right one named. A report that came through after two holds starts
    "Report held 2 times" (gemini_agent.held_stop_report) and lists the files that still differ: read them before any rerun.
- **Diagnosis workers:** their brief ends with a fixed rules paragraph (below). They may edit the tree, run
  `agent_cargo.py test <failing test name>` at most 3 times in all, and must put every code file back before reporting.
- **Build workers:** nothing changes.

## Changes
- **tools/worker_models.py:** new `checker(builder_model)`: `MODELS["claude"]["opus"]` when `worker_model(builder_model)`
  starts with `gemini`, else `MODELS["gemini"]["neon"]`.
- **tools/twpaths.py:** `WORKER_DIAGNOSIS = "TW_WORKER_DIAGNOSIS"`, beside `WORKER_QUESTION` (not a flag file, so not in
  `WORKER_FLAGS`).
- **tools/gemini_agent.py**
  - `parse_agent_cli`: `--diagnosis` (store_true) on `start`/`run`, so all three runners take it; codex is always refused by
    the model rule.
  - `prepare_run`: when `getattr(a, "diagnosis", False)` and the state has no `diagnosis` yet (a resume keeps it through
    `continued`): find the tree's build model, the newest run on `a.tree` in `run_history.runner_runs(main, ALL_RUN_DIRS)`
    without a `diagnosis` key (by `latest_start`); refuse (RuntimeError, as `tree_unready` does) when there is none, or when
    `worker_model(a.model) != checker(it)`, naming the right model; take `tree_snapshot(tree)`, refuse when it is None (git
    can't say); store `state["diagnosis"]` and save. Append `DIAGNOSIS_RULES` to the brief it returns and copies.
  - `DIAGNOSIS_RULES` (agent text, not player text): you are diagnosing a failed run in its builder's tree; find the cause and
    prove it, fix nothing; you may add temporary prints and run `agent_cargo.py test <name of a failing test>` at most 3 times
    in all (a test name is required); before you report, take out every change you made so each code file is exactly as you
    found it (notes don't count), or the report is held; the report is the diagnosis, 10-30 lines: the premise the failed run
    assumed, the observation that tests it (quote the print output), what the next run changes.
  - `report_held(tree, say, state=None)`: when `state` has `diagnosis`, return the hold from `changed_since(tree, start)`
    instead of the sim/ check gate (a diagnosis lands no code): None when `[]`; else "a diagnosis leaves the tree's code as it
    found it, and these files differ from the start: <list>; take your changes out of them and report again"; when the
    comparison is None, a hold saying git could not compare. Otherwise unchanged.
  - `turn_end`: passes `state` to `report_held`.
  - `worker_env(..., diagnosis=False)`: sets `TW_WORKER_DIAGNOSIS=1` when true, else pops it. The run's call passes
    `diagnosis="diagnosis" in state`.
  - Docstring: one line for `--diagnosis`.
- **tools/builder.py**
  - `main`'s `new` parser: `--diagnosis`; `new` passes it in `prep`.
  - `judge`: `report_held(tree, ..., state)`.
  - `launch`: `worker_env(..., diagnosis="diagnosis" in state)`.
  - Docstring line 21-22: a diagnosis's handback is held until the tree is as it started.
- **tools/claude_agent.py** (the Opus fallback runner): its `report_held` call (:487) passes `state`; its `worker_env` call
  (:452) passes `diagnosis`. **tools/codex_agent.py:** no change (Astra is refused at start).
- **tools/agent_cargo.py**
  - `DIAGNOSIS_RUNS = 3`, beside `RERUN_SOFT`.
  - New `diagnosis_refusal(key, full, entries)`: None outside diagnosis mode (`TW_WORKER_DIAGNOSIS` unset); refusal text when
    the run is `--full`, or `key` is `(full)` or `(changed)` ("a diagnosis reruns only the failing tests it names:
    agent_cargo.py test <test name>"), or when this run (`TW_WORKER_RUN`) already has `DIAGNOSIS_RUNS` lines tagged
    `diagnosis` and not refused ("a diagnosis has 3 test runs: report what they showed").
  - `main`'s `test` branch: in diagnosis mode, call it before `rerun_gate` (refusal: log it as refused, print, exit 3, as the
    rerun gate does) and skip `note_refusal` (the "Before rerun" note is the builder's, not the diagnosis's).
  - `log_run`: tags the line `"diagnosis": true` in diagnosis mode.
  - `streaks`: skips lines tagged `diagnosis` (so `rerun_gate` and `pump_spinning` never count them).
  - Docstring: one line for diagnosis mode.
- **docs/orchestrator.md** "Diagnosis before rerun": one sentence with the two commands above.

## Readers, from a search
- **`report_held`:** builder.py:444 (judge), claude_agent.py:487, codex_agent.py:399, gemini_agent.py:639 (turn_end). Tests
  mock it: test_builder.py:238-249, :462; test_gemini_agent.py:78-194; test_claude_agent.py:158 (calls it with two arguments:
  the default keeps it working), :317, :422; test_codex_agent.py:247, :292, :360. Owner: gemini_agent.
- **`prepare_run`:** builder.py:542, claude_agent.py:436, codex_agent.py:310, gemini_agent.py:717; test_gemini_agent.py:287
  calls it with a Namespace that has no `diagnosis` (hence `getattr`). Owner: gemini_agent.
- **`worker_env`:** builder.py:225, claude_agent.py:452, codex_agent.py:322, gemini_agent.py:727.
- **`tree_snapshot` / `changed_since`:** run_history.py:69, :93; claude_agent.py:437, :545; codex_agent.py:311, :446-447;
  gemini_agent.py:718, :845; tests test_run_history.py:202-211. Unchanged; the new reader is `report_held`.
- **`streaks`:** agent_cargo.py:1056 (`rerun_gate`), gemini_agent.py:603 (`pump_spinning`); tests test_worker_allowlist.py:657-666.
- **`note_refusal`:** agent_cargo.py:1522, :1584; tests test_worker_allowlist.py:831-848.
- **`log_run` / `read_runs`:** agent_cargo.py:1515, :1577; gemini_agent.py:602; test_worker_allowlist.py:642-687.
- **The model rule, an existing copy:** close_check.py:135-137 `reviewers_for` and docs/orchestrator.md line 40 state the same
  Neon/Opus split for reviews. Not folded here (the close check puts Neon first unless there was a Code-written review);
  named for the code health review.
- **Runner records by tree:** run_history.py:137-151 `runner_runs`, `ALL_RUN_DIRS`; state.json `model` is a full id for
  gemini and codex, a short name for builders, hence `worker_model` on both sides.

## Deletes
- None in code. The local `before` snapshots stay: they feed `state["changed"]` for the retry count, a different reader.

## Worker permission change, and its review
- Until now a diagnosis was a read-only helper. It becomes a worker with a worker's edit and test rights in another agent's
  uncommitted tree. No allowlist line changes: edits in the tree and `agent_cargo.py test` are already a worker's.
- **Review before landing (docs/orchestrator/agents.md "Worker permissions"):** Neon, `venv\Scripts\python.exe
  trainworld/tools/gemini_audit.py --brief <the rule below> --out trainworld/notes/T-6649-perm-check.md`. The rule to judge:
  what it allows (any edit in the failed tree; 3 filtered test runs); what it could write or delete (the builder's
  uncommitted code there); what protects it (git checkout, restore, stash, reset and clean stay denied to workers,
  worker_allowlist.py:84-89; the start snapshot holds the report; the cap and the test-name rule in agent_cargo); what it
  doesn't (an edit that overwrites builder code is caught by the hold, not undone; a worker that unsets
  `TW_WORKER_DIAGNOSIS` escapes the cap, as unsetting `TW_WORKER_RUN` escapes the rerun limit today).

## What the player will see
Nothing. This is orchestrator tooling.

## Not asked for
- Idea: the runner could put the files back itself at the report (store their content at the start, restore and then take
  the report), so a diagnosis can never leave the builder's code changed. Her call was a hold; want the restore instead?
- Idea: refuse a test name that isn't among the failing tests the tree's last build run recorded (tw-test-record.jsonl has
  the list). Left out: a short name like `track` matches almost everything, so it wouldn't really narrow the run.

## Edit time and derived state
- Edit time: not game code; no effect.
- Derived state: none new. The start snapshot is stored once and only compared.

## Production files (for --files)
- trainworld/tools/gemini_agent.py
- trainworld/tools/builder.py
- trainworld/tools/claude_agent.py
- trainworld/tools/agent_cargo.py
- trainworld/tools/worker_models.py
- trainworld/tools/twpaths.py
- trainworld/tools/test_gemini_agent.py
- trainworld/tools/test_worker_allowlist.py
- trainworld/docs/orchestrator.md

(.py files are plain paths: overlap.mjs reads `#fn` only on .rs/.ts/.tsx/.mjs/.js. Functions: gemini_agent.py
`parse_agent_cli`, `prepare_run`, `report_held`, `turn_end`, `worker_env`, the run's `worker_env` call, new `DIAGNOSIS_RULES`;
builder.py `new`, `judge`, `launch`, `main`; claude_agent.py its run's `report_held` and `worker_env` calls; agent_cargo.py
`main`, `log_run`, `streaks`, new `diagnosis_refusal`; worker_models.py new `checker`; twpaths.py new `WORKER_DIAGNOSIS`.)

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_gemini_agent.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_builder.py trainworld/tools/test_claude_agent.py trainworld/tools/test_codex_agent.py trainworld/tools/test_run_history.py trainworld/tools/test_agent_cargo.py`
- `node trainworld/checks/gates.mjs --change tooling`
- New tests, what each must show (fixtures: the rerun class in test_worker_allowlist.py:631-680 for agent_cargo; the
  `prepare_run` setup at test_gemini_agent.py:279-290 and a git tree as in test_run_history.py:202-211 for the rest):
  - agent_cargo, with `TW_WORKER_DIAGNOSIS` set: `test` with no name and `test --full` are refused (exit 3) before any core
    claim; three named runs go, the fourth is refused; a failed run is not followed by the "Before rerun" refusal; the
    diagnosis lines leave `streaks` for the run empty.
  - `prepare_run --diagnosis` on a tree whose newest run is a Neon build: Neon is refused naming Opus; Opus is taken and
    `state["diagnosis"]["start"]` holds the snapshot. An Astra model is refused for an Opus build.
  - `report_held` with a diagnosis state: a changed source file holds and names the file; a changed `notes/T-1.md` alone
    doesn't; putting the file back byte for byte releases it; without a diagnosis key it still asks agent_cargo `checked`.
- All allowed for an Astra worker (`python -m unittest`, gates.mjs).

## Estimate and builder
- About 120 lines plus three tests across five tool files. Similar: Astra tooling runs on the checks line took 8-15 min each
  (agent-tokens.jsonl: T-6262 7.6 min, T-6470 12.1 min); this one touches more files and the runners' tests are slow to
  set up. **About 45-60 minutes, Astra.** The Neon permission review runs before landing, about 10 minutes.

VERDICT: simplest

**Settled 12-15 (orchestrator 11):** the runner holds the report and never puts files back itself (a restore in another agent's uncommitted tree is the risk this task guards against).
