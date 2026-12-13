# T-6272 plan: Astra workers run the Korea load test (and their own browser probe) themselves

Written 12-13 against master 11098d8e5 by an Opus planner. Builds on notes/T-6242-plan.md and T-6242-spike.md, whose
settled points stand: an execpolicy `allow` match runs outside the sandbox under the venv write guard; a bare `--`
stops every allow match (spike, "Found on the way"); the sandbox gets folders, never the maps root.

## What actually failed (from the run logs, artifacts/trainworld/codex/agents/*/codex*.jsonl)
| Run | Command as Astra typed it | Why it ran sandboxed |
|---|---|---|
| t6270, t6276, t6210 | `agent_cargo.py test --save <korea> t6179_day324_loads_in_time -- --ignored --nocapture` | bare `--` |
| t6252 | `$env:T6179_SECS="1800"` then the same line | a two-statement script, and `--` |
| t6330 | `cores.py claim 1 t6330sai` alone | name is not its tree (t6330): the rule is right to refuse; the message misleads |
| t6367 | `node trainworld/checks/t6367-probe.mjs` | a check the worker wrote: no allow rule names it (Neon's has `t[0-9]*.mjs`) |
t6276's `_seed/readers` refusal is the same `--` case: its tree had no target yet, so `seed_target` ran before the claim.
The plain form already works: t6242s ran `agent_cargo.py check`, `test exact_rows` and `wasm` alone, outside, and in the
same run `test t620 -- --ignored --nocapture` was refused (t6242s report.md). `parse_test_opts` already takes
`--ignored` and `--nocapture` without a `--` (they are `_HARNESS_FLAGS`).

## Simplest model and invariant
- **Invariant: every step that touches the cores ledger (agent_cargo, cores.py, a browser check) has a spelling an
  Astra worker can type as one command that matches an allow rule, and any other spelling fails at once, before a
  build, with that spelling in the message.** Then those steps run outside the sandbox exactly as a Neon or Claude
  worker's do: their Python under the venv write guard, whose list (twpaths.writable) already holds the ledger, the
  seed's lock and readers and the git-dir test files. That is how claude_agent.py workers get the access today: no OS
  sandbox, the guard alone.
- **Paths made writable for the sandbox: none.** Why the grants asked for don't work or aren't narrow:
  - `cores.json.lock` and `cores.json` as file keys: on Windows, making a new file (the lock, made and deleted on every
    call; `cores.json.tmp` before the replace) and renaming over `cores.json` need create and delete rights on the
    folder that holds them, the maps root. A file-level ACE can't give that. Codex may also create a missing write key
    as a folder (the spike saw stub folders); a folder named `cores.json.lock` would stop every session's ledger.
  - the maps root folder: every project, `.git`, serve.py and the tools become writable from the sandbox.
  - `_seed/readers`: only agent_cargo writes it, and agent_cargo run sandboxed would also need the tree's git-dir
    files (config.worktree sits beside them), cargo's package-cache lock in ~/.cargo, and the ledger. Granting
    readers alone fixes nothing; agent_cargo belongs outside.
- **Fallback if the reviewer wants sandboxed ledger writes anyway** (not planned): move cores.json, cores-waiting.json
  and the lock into a folder of their own (`<maps>/.cores/`) behind twpaths.ledgers() and grant that folder. Writable
  then: that folder only; could write or delete the claims, so every session's cap accounting, no code. Costs: a move of
  a ledger every maps project shares; trees' older cores.py copies keep writing the old file until rebased (two ledgers,
  cap unenforced across them); cores.mjs#ledgerPath is a second copy of the path; Chrome inside the sandbox is unseen.
- **The one new permission (needs the Neon or Opus review, docs/orchestrator.md "Worker permissions"):** an allow rule
  `node trainworld/checks/<tree>-probe.mjs [args]` for an Astra worker on `<tree>`. It runs a file the worker wrote,
  outside the sandbox, as Anita, in unguarded node: it could write or delete anything she can. That is the same class
  as today's rules: every `node trainworld/checks/<x>.mjs` rule runs a file inside the worker's tree, which it can edit
  (checks/ is not read-only), and Neon already runs `t[0-9]*.mjs` outside. One fixed name per tree, never a wildcard.

## Changes
- **agent_cargo.py#parse_test_opts**: `--secs N` (a whole number of seconds, at least 1) sets `T6179_SECS` in
  test_env, as `--save` sets `T6179_SAVE`, so no `$env:` line is needed. Error text lists it.
- **agent_cargo.py#main**: when `twpaths.SANDBOXED_RUN` is set, take and drop `cores.Locked` once right after
  `worker_main_refusal` and before `seed_target` and the compile. Outside the sandbox that is a lock round trip of a few
  ms; inside, Locked's fast exit fires in about a second instead of after a 3-5 min compile. **Module docstring**: the
  `test` usage line shows `--ignored|--nocapture|--secs N` without `--` and says a bare `--` runs sandboxed for Astra.
- **cores.py#Locked**: the sandbox message adds the two forms seen failing: "claim and release under your tree's name
  (<basename of TW_WORKER_TREE>); agent_cargo.py test takes --ignored, --nocapture, --save and --secs with no --".
  One message, one owner; agent_cargo prints nothing of its own.
- **worker_allowlist.py#probe_check** (new, one line): the path `trainworld/checks/<tree>-probe.mjs`.
  **#codex_rules**: one allow rule per slash form for `["node", probe_check(tree)]` when a tree is given.
  **#prompt_lines**: the agent_cargo line gains "test <name> [--ignored] [--nocapture] [--save <path>] [--secs N],
  never a bare --" (Neon and Claude read it too; the form is right for them as well).
- **codex_agent.py#PROMPT**: one line: a browser check of your own goes in `{probe}` (runs outside the sandbox, so it
  can claim cores and start Chrome against the hosted game); screenshots to the scratch folder; delete it before the
  report unless the brief keeps it. **#worker_prompt** fills `{probe}` from probe_check(tree_name).
- **sim/src/track/wasm/load_timing_tests.rs** doc comment of `t6179_day324_loads_in_time`: the how-to-run line
  becomes `agent_cargo.py test t6179_day324_loads_in_time --ignored --nocapture --secs 600` (plans copy it from here).

## Readers (from a search)
| Thing | Readers | Owner |
|---|---|---|
| parse_test_opts | agent_cargo.py:1460 main; agent_cargo.py:912 parse_test_args; test_agent_cargo.py:49-75, :140-142 | agent_cargo.parse_test_opts |
| T6179_SECS | load_timing_tests.rs:65 (reads), :59 (doc) | the test; set by `--secs` |
| T6179_SAVE | load_timing_tests.rs:64; mend_tests.rs:10, :591, :643; scan_tests.rs:28 | unchanged (`--save`) |
| Locked sandbox message | cores.py:234-237; test_cores.py:284-292, :310 | cores.Locked |
| SANDBOXED_RUN | twpaths.py:32; codex_agent.py:314; cores.py:234; test_codex_agent.py:237; test_cores.py:284, :310 | twpaths (unchanged) |
| codex_rules | codex_agent.py:124 write_rules (start and resume), :233 dry run; test_codex_agent.py:96 | worker_allowlist.codex_rules |
| prompt_lines | codex_agent.py:85; gemini_agent.py:881; test_worker_allowlist.py:578 | worker_allowlist.prompt_lines |
| probe name (new) | codex_rules, codex_agent.worker_prompt; already allowed for Neon (worker_allowlist.py:347 `t[0-9]...mjs`) and Claude (_node_refusal: a relative path) | worker_allowlist.probe_check |
| ledger paths | twpaths.py:146 ledgers; cores.py:65, :70; win_pin.py:73, :79; checks/cores.mjs:27-28 | unchanged |

## Deletes
- The `-- --nocapture|--exact|...` form in agent_cargo.py's usage line and the `-- --ignored --nocapture` how-to in
  load_timing_tests.rs. No code goes.

## What the player will see
Nothing. Orchestrator tooling: Astra workers run the real-save load tests and their own browser probes, so the
orchestrator stops running them by hand on the tree.

## Edit time
Not touched: no game code. One extra lock round trip per agent_cargo call in a Codex run only.

## Derived state
None. The rules file is rendered fresh at every start and resume, so the probe rule needs no file on disk yet.

## Production files (--files)
trainworld/tools/agent_cargo.py#parse_test_opts#main, cores.py#Locked,
trainworld/tools/worker_allowlist.py#probe_check#codex_rules#prompt_lines, trainworld/tools/codex_agent.py#PROMPT#worker_prompt,
trainworld/sim/src/track/wasm/load_timing_tests.rs#t6179_day324_loads_in_time (doc comment only),
trainworld/tools/test_agent_cargo.py#*, trainworld/tools/test_cores.py#*, trainworld/tools/test_codex_agent.py#*,
trainworld/tools/test_worker_allowlist.py#*

## Done command and tests
- Tests (fixtures only, no Codex; copy the shapes of test_agent_cargo.py's parse cases, test_cores.py's sandbox case at
  :284 and test_codex_agent.py's rules case at :96):
  - `--secs 1800` gives test_env `T6179_SECS="1800"`; `--secs`, `--secs 0` and `--secs x` raise; the Korea form
    `t6179_day324_loads_in_time --save <scratch path> --ignored --nocapture --secs 900` parses to that name plus both
    flags in harness and both env entries.
  - main under SANDBOXED_RUN with Locked exiting: exits before seed_target and compile_check are called (both mocked).
  - Locked's sandbox message names the tree's name from TW_WORKER_TREE and the no-`--` test flags.
  - codex_rules("t6231") holds an allow rule for `node trainworld/checks/t6231-probe.mjs` (both slash forms) and no
    rule that is `["node"]` alone or names any other worker file; codex_rules(None) holds none; worker_prompt names the
    probe path. verdict() for that command with --tree t6231 stays allowed for Gemini and Claude (unchanged).
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_agent_cargo.py trainworld/tools/test_cores.py
  trainworld/tools/test_codex_agent.py trainworld/tools/test_worker_allowlist.py`, then
  `node trainworld/checks/gates.mjs --change tooling`. The doc-comment edit makes `agent_cargo.py test` pick the
  load_timing_tests module; run it once (its tests are ignored ones, so it builds and runs nothing heavy).
- Landing check (the orchestrator's, after the review): one Astra probe, `codex_agent.py run t6272p --brief <probe>
  --new-tree --game nyc --timeout 60`, each step alone: (1) the Goal,
  `agent_cargo.py test t6179_day324_loads_in_time --save artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save --ignored --nocapture --secs 3600`
  by its full path, must load and print its seconds; (2) `agent_cargo.py test t620 -- --ignored` must stop within
  seconds, before any compile, with the message; (3) a probe at `trainworld/checks/t6272p-probe.mjs` that claims through
  corePlan, opens the hosted game and saves one shot to scratch. Done when (1) and (3) ran outside (their claims show
  in `cores.py list` while running) and (2) failed fast.

## Estimate
- Comparables (agent-tokens.jsonl): Astra tooling T-6292 17.8 min, T-6277 2.0 min; T-6242's build of the same runner
  code was one Neon run; this is about 60 lines over 5 files plus tests.
- Build 25-35 min (Astra). Rule review 10 min (Neon or Opus). Landing probe 40-60 min, nearly all the Korea load.
  **About 80-100 min, one landing.** Builder: Astra.

VERDICT: simplest. No writable path is added: the failures were spellings that dropped into the sandbox, so the fix
is a spelling that stays outside (`--secs`, no `--`), a message that names it before the build, and one fixed-name
probe rule at Neon's level. The ledger-folder move is the only narrow grant, and it costs more than it buys.
