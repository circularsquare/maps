VERDICT: simplest
Start snapshot stored once in `state["diagnosis"]` via `prepare_run`, compared by `run_history.changed_since` in `report_held`, 3-run cap counted in `agent_cargo`'s existing runs log, one model-rule owner in `worker_models.checker`. No extra files, no repair step, no second flag to keep in sync.

2. edit time ok
Tooling only (`trainworld/tools/` and `docs/orchestrator.md`); touches no game or sim code.

3. derived state: none
`state["diagnosis"]["start"]` is written once at run start and only compared; `agent-cargo-runs.jsonl` already logs test runs and just tags `"diagnosis": true`.

4. visible: as asked
No player-visible changes; orchestrator and worker tooling only.

4b. limits: ok
No fixed speed/memory stop rule; no penalty, rule, or test limit removed (`streaks` skipping `"diagnosis"` lines keeps the builder's `RERUN_SOFT`/`RERUN_HARD` limits intact, and `DIAGNOSIS_RUNS = 3` enforces Anita's 12-15 cap).

5. gaps:
- **`run_args` drops `--diagnosis`:** [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L936-L950) builds the detached `run` command for `start()` in `gemini_agent.py`, `claude_agent.py`, and `codex_agent.py`, and the plan omits it. Without forwarding `--diagnosis` in `run_args`, `gemini_agent.py start ... --diagnosis` and `claude_agent.py start ... --diagnosis` silently run as normal build workers.
- **`prepare_run` matches its own `state.json`:** [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L704), [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L420), and [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L290) all write `state.json` (with `tree: a.tree`, `started: now()`, and no `"diagnosis"` key yet) *before* calling `prepare_run`. Scanning `run_history.runner_runs(main, ALL_RUN_DIRS)` for the newest non-diagnosis run on `a.tree` will pick the current run itself and always refuse it. Exclude `run_dir` from the scan, and run the diagnosis check *before* `tasks.py start` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L424-L427)) so a refused start doesn't touch `TASKS.md`/board.
- **Breaking test mock in `test_gemini_agent.py`:** `fake_held(_tree, _say)` at [test_gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L105) takes 2 positional args; changing `turn_end` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L639)) to pass `state` to `report_held(tree, say, state)` will fail `test_at_report_with_held_and_message_carries_both_in_one_turn` with `TypeError`. Update `fake_held` to accept `_state=None`.
- **`agent_cargo.py` diagnosis placement and `tw-test-record.jsonl`:**
  - Call `diagnosis_refusal` *before* `if full:` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1505-L1512)), otherwise `--full` on an already-tested `sim/` exits 0 instead of 3 and `(changed)` prints a misleading message before refusing.
  - Skip `append_record(record, rec)` and the post-run `note_refusal` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1578-L1586)) in diagnosis mode too—not only the pre-run `note_refusal` (`:1522`)—or diagnosis runs print "Before rerun" prompts and pollute the tree's shared `tw-test-record.jsonl` (unscoped by `TW_WORKER_RUN`) for the next builder.
- **Minor `builder.py` mismatches:** [builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py#L581) catches `(OSError, Refused)`, not `RuntimeError`, so a refused diagnosis in `prepare_run` prints a traceback after `run.mkdir` (`:536`); and after 2 holds, [builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py#L450-L452) allows `SubagentHandback` without prefixing `"Report held 2 times"` (only `gemini_agent.py` and `claude_agent.py` use `held_stop_report`).
- **Readers & done command:** Plan's readers table omits test callers of `worker_env` (`test_cores.py:225-229`, `test_gemini_agent.py:553-555`, `test_inbox.py:240`, `test_worker_allowlist.py:211,232`, `test_builder.py:96`) and `log_run` (`test_builder.py:370`, `test_gemini_agent.py:609`), all unaffected by default kwargs. Done command (`unittest` + `gates.mjs --change tooling`) and cited fixtures are valid and allowed for Astra.

6. Goals:
T-6649 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1054).
goals: none further away

**Permission change judgment:**
- **What it allows:** Upgrades a diagnosis from a read-only helper to a full worker (`gemini_agent.py` / `builder.py` / `claude_agent.py`) in another agent's uncommitted worktree, with no change to `worker_allowlist.py`—so it may edit/write/delete any non-bookkeeping file in that worktree, run up to 3 named `agent_cargo.py test <name>` calls, and run any other standard worker command (`agent_cargo.py check`/`wasm`, `npm run test:ts`, guarded Python/Node scripts in scratch/tree).
- **What it could write or delete:** The failed builder's **uncommitted source changes** in that worktree (plus `notes/`, scratch, and `GIT_DIR_FILES` such as `tw-test-record.jsonl` unless skipped above). Because workers never commit and `git checkout`/`restore`/`stash`/`reset`/`clean` stay denied ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L84-L89)), an accidental overwrite or deletion of builder-edited code cannot be undone by git; `report_held` only *detects* the mismatch via the start sha256 snapshot and holds the report (up to `MAX_HOLDS = 2`; skipped on timeout/wrap-up). Unsetting `TW_WORKER_DIAGNOSIS` in a bash command also bypasses the 3-run cap (same trust model as `TW_WORKER_RUN`, guarding against accidents rather than malice, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L8)). Acceptable under Anita's 12-15 call once the gaps above are fixed.

CHECK: PASS WITH FIXES
