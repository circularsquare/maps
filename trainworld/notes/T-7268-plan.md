# T-7268 plan: standing checks run on master every night, and a failure files a task

**Call made mid-build, 12-20 19:05 (orchestrator, answering t7268's question 1):** The plan's one live --only comparison is authorized: one short check, run once through standing.mjs and once directly, on your own Vite (port 5268), never 8800. Node fixtures for the rest. Dropping the obsolete settings key on the next locked recurring write is fine. Question: "The brief says no game runs but the approved plan names one live --only comparison with direct runs. Should I omit the live comparison and verify scratch state with Node-only fixtures (my pick to respect the budget), or is the live comparison authorized? notes/recurring.json is absent in this tree so I plan to drop the obsolete settings key on the next locked recurring write."

**Call made mid-build, 12-20 19:12 (orchestrator, to t7268):** Skip the live comparison: the sandbox can't run it, and the first nightly pass on master measures the real thing. Run the source gates (gates.mjs --change tooling) and your unit tests, then report Fate: done if they pass.

Written 12-20 against master cbfa6204b. Read-only planning: nothing here was run. Paths are under `trainworld/`.
One landing, Astra (tooling on the checks line). Differs from her words in two small ways, both to keep the board
readable: the first pass files one roll-up task, not one per broken check, and a check that fails once but passes on a
rerun is recorded as flaky and files nothing.

## Simplest model and invariant
- **Invariant:** every standing check has a result on a master commit from the last day, stored once, in
  `artifacts/trainworld/standing/state.json`; and each check whose latest result there is a confirmed failure has exactly
  one open task, keyed `standing:<file>` in `notes/recurring.json`.
- **No new gate.** Nothing runs at landing, in a brief, or in a diagnosis (her 12-20 on T-7270). The cost is machine
  time at night, never agent time, until something breaks.
- **What already runs does the scheduling and the filing:**
  - The board watch (`board/watch.py tick`, every minute from serve.py) gets one hourly look, like `park`. It asks
    `checks/standing.mjs due`, which starts a hidden pass the way `load-invariants.mjs due` does.
  - `tools/recurring.py` already knows "file a task for a key unless its last task is still open" (`due`, `next_id`,
    `tasks.cmd_add` under the lock). It gets a `file` command that the pass calls, so that logic stays in one place.
  - Each check's Chrome already claims its own cores through `cores.mjs` (cores.py), and exits 2 (`MACHINE_EXIT`) when
    the ledger gives none.
- **Why nothing simpler works:**
  - A recurring.py job that files "run the standing checks" as a task costs an agent run each time. That is the load she
    asked to avoid.
  - Only the checks that broke T-6513's runs (rarely run ones: t1007-panic had 1 run in a month) need watching. Nothing
    tells which those are in advance, so the pass runs them all. It skips the whole pass when app/, sim/ and checks/
    are unchanged since the last one.
- **Track rules:** none touched. 0 rows added, 0 removed. **Goals:** none made less true (no player-facing change).

## How long, how often
- **Set:** INDEX kind `check` (146 files) plus the `*.test.mjs` unit tests, `smoke.mjs`, `held-saves.mjs` and
  `settings-matrix.mjs`: about 165. About 20 will be skipped, with a reason (they need a shonei-server, a pack id or her
  Downloads). `load-invariants.mjs` and `walk.mjs` keep their own after-build runs.
- **Full pass:** about 7 hours of one-lane time. That is about 110 browser checks at about 3 minutes, plus the long ones:
  t1205 20, t2088 15-25, t2232 13, t1826, t4153, t5419 and held-saves about 10 each. The Node-only ones take about
  20 minutes together. Header figures only; the first pass measures it.
- **Two lanes**, each check claiming its usual 3 cores: **about 3.5 hours wall, on 6 of the 14 cores.** That is about
  20 core-hours a night, roughly 6% of the machine's day at cap 14.
- **When:** at the first hourly look after 01:00 local, at most once in 24 hours. It is skipped if app/, sim/ and
  checks/ are unchanged since the last pass's commit, or while `shared_lock.app_busy` (a landing or a WASM rebuild).
- **Yields:** a lane starts its next check only while `cores.py list` shows at least 6 free (its own 3, plus 3 left for
  an agent's check). Otherwise it waits and looks again.
- Each pass writes every check's seconds, and the next pass starts the longest first.

## The pass (`checks/standing.mjs`)
- **`due`:** starts `run --record` hidden (shared `startHidden`, below) when no pass's pid is alive, the last pass began
  24 hours ago or more, and the watched folders changed since its commit. Prints one line either way.
- **`plan`:** prints each check with how it will be called, or why it is skipped. It runs nothing, and the builder uses
  it to check the inference.
- **`run [--only a,b] [--state DIR] [--no-file] [--record]`:**
  1. Starts one Vite on the main tree with `startVite` (lib.mjs), as smoke.mjs does. It records HEAD, and the
     uncommitted app/src, sim/src and checks/ files from `git status`.
  2. **Canary: smoke.mjs first.** If smoke fails, the pass stops and files one task for smoke. Every other failure
     would share its cause.
  3. **How each check is called** is read from the check's own source, which is the one copy of it:
     - `process.argv[2]` with a localhost default: the Vite URL;
     - `Number(process.argv[2] ?? <port>)`, or a port spliced into localhost: the Vite port;
     - `process.env.BASE`: `BASE` set to the URL;
     - `startVite` or `launchGames` of its own: no argument;
     - no localhost and no `launchChrome`: run bare (Node-only);
     - `.py` checks: the venv's python, bare;
     - anything else: skipped, "can't tell how to run it".
     A small `EXCEPTIONS` map overrides the inference. It holds the skip reasons and any check the inference gets
     wrong, which is knowledge the source doesn't hold.
  4. **Exit codes:** 0 pass. 2 "could not run": retried at the end, never filed. 3 "not due": settings-matrix's own
     24-hour guard, which stays the one copy of its cadence. Anything else, or no end within 45 minutes, is a failure.
     45 minutes is about twice the longest stated check.
  5. **Confirm:** each failure is rerun once, alone, at the end of the pass. A second failure is confirmed. A pass on
     the rerun is recorded as flaky and files nothing.
  6. **Filing:**
     - The first pass with no earlier state files one roll-up: `recurring.py file --key standing:first-pass`, with
       the list in `artifacts/trainworld/standing/first-pass.md`. Goal: each one passes on master or is deleted if
       nothing needs it (checks_index.py already prints the ones nothing names).
     - After that, each confirmed failure calls `recurring.py file --key standing:<file>`. The context gives the
       commit it failed on, the last commit it passed on, the log tail (3 lines) and the log path. The goal: passes
       on master again, or deleted. A key whose task is still open files nothing.
     - One `[standing, automatic]` inbox line per pass that filed anything (inbox.py send, as load-invariants does).
  7. Writes state.json and appends runs.jsonl after each check, so a killed pass keeps what it found. At the end it runs
     `tools/checks_index.py` so INDEX shows the results.

## Places that change
- **checks/standing.mjs** (new): `due`, `plan`, `run`, `invocation`, `confirm`, `fileFailures`, `EXCEPTIONS`. Progress lines
  through `lib/progress.mjs` `runChild`.
- **checks/lib/hidden.mjs** (new): `startHidden(cmdFile)`, the start_hidden.ps1 spawn that `load-invariants.mjs`
  `due` and `walk.mjs` `due` each copy today. Both now call it; standing is the third caller.
- **tools/recurring.py:**
  - New `file_one(r, key, line, title, context, goal, priority)`: the body of `run`'s filing branch. `run` calls it.
  - New `file` command in `main` (prints `filed T-n` or `open T-n`).
  - `JOBS` loses `settings-matrix`, which the pass now runs; its key leaves notes/recurring.json.
- **board/watch.py:** `STANDING_EVERY = 3600` and `standing_check()`: skip while `shared_lock.app_busy`, else
  `node checks/standing.mjs due` (timeout 120, no window). It joins the `park`/`prune` loop in `tick`. It sends no
  message, because the pass does that.
- **tools/checks_index.py:**
  - Its hand `BROKEN` dict goes.
  - A `master` column comes from state.json: ok and its date; FAIL with its task id from recurring.json; flaky; or
    the skip reason.
  - New `--json` prints kind and smoke per file without the transcript scan, for `standing.mjs` to read. Kinds stay
    owned by `kind_of`.
- **docs/orchestrator/player-reports.md** "Daily and recurring checks": settings matrix out of the recurring list; one
  line for the nightly pass (where its state and logs are, `standing.mjs due` and `plan`).
- **docs/code-map.md** "checks/: standing checks": one line for standing.mjs and lib/hidden.mjs.

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `recurring.run` | tools/ops/orch_watchdog.py:456; tools/test_recurring.py:41 | recurring.py |
| `recurring.JOBS` settings-matrix | recurring.py:41-44; test_recurring.py:50, :54, :64, :66; TASKS.md:1101 (T-6387, open) | recurring.py |
| `watch.tick` looks | serve.py:842 (runs tick); board/test_watch.py:250 (patches park_check, prune_check), :372 | watch.py |
| `checks_index.BROKEN` | checks_index.py:7, :20, :109, :117 | state.json (new) |
| start_hidden spawn | checks/load-invariants.mjs:72-73; checks/walk.mjs:61-62 | lib/hidden.mjs (new) |
| settings-matrix cadence | settings-matrix.mjs:10-11, :43-47; recurring.py:41-44; docs/orchestrator/player-reports.md:30; .agents/hooks/orchestrator_agy.py:72-73 (allowlist, unchanged) | settings-matrix.mjs |
| `app_busy` | pipeline/shared_lock.py:322; tools/ops/orch_watchdog.py:347 | shared_lock.py |
| `MACHINE_EXIT` | checks/cores.mjs:37, :146 | cores.mjs |

## Deletes
- `recurring.py` JOBS entry `settings-matrix`, its test assertions (test_recurring.py:64, :66), and its key in
  notes/recurring.json. Open task **T-6387** (weekly settings check) closes at this landing as done by T-7268.
- `checks_index.py` `BROKEN` dict, and its docstring sentence "edit it when one is fixed or newly found". The pass's
  state is the one record of a broken check.
- The two copies of the start_hidden.ps1 spawn in load-invariants.mjs and walk.mjs, replaced by `startHidden`.
- Nothing kept beside them: no hand list of broken checks, no weekly settings job.

## What the player will see
Nothing. The orchestrator sees a task on the board the morning after a standing check breaks on master, and agents see
"FAIL T-####" beside it in checks/INDEX.md. No player text and no changelog item.

## Not asked for
- Fold the orchestrator's "smoke after each batch lands" into this pass, and stop running it by hand? It would then be
  nightly, not per batch.
- Fold load-invariants and walk into the pass, as checks with an "on 8800's build" form? It would mean one runner, but
  they would run nightly, not after each build.
- Once the first pass's roll-up is fixed, delete every check the pass skips as "can't tell how to run it" and nothing
  names?

## Edit time and derived state
- **Edit time:** no game code; nothing per edit or preview.
- **Derived state:** INDEX.md's `master` column is derived from state.json and recurring.json each time
  checks_index.py runs, and the pass runs it at the end. Nothing else is kept in sync.

## Production files
- `checks/standing.mjs#*` (new)
- `checks/standing.test.mjs#*` (new)
- `checks/lib/hidden.mjs#*` (new)
- `checks/load-invariants.mjs#due`
- `checks/walk.mjs#due`
- `tools/recurring.py#JOBS#run#file_one#main`
- `tools/test_recurring.py#test_files_once_with_next_unused_ids#test_file_one_files_once_while_open`
- `board/watch.py#STANDING_EVERY#standing_check#tick`
- `board/test_watch.py#ClashAndTickTest.setUp#test_standing_look_skips_while_app_busy`
- `tools/checks_index.py#*` (a top-level script: the BROKEN dict, the rows loop, `--json`)
- `docs/orchestrator/player-reports.md`
- `docs/code-map.md`

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_recurring.py trainworld/board/test_watch.py`
  - `file_one` files a task for a new key. A second call while that task is open files nothing and prints it. Once
    it is closed, the key files again.
  - JOBS has no settings-matrix.
  - The standing look runs hourly, never while `app_busy`, and is patched out of the tick tests.
- `node --test trainworld/checks/standing.test.mjs`
  - Inference on real files: t1811-track-tool.mjs gets the URL, t1053-load-check.mjs the port, t1007-panic.mjs
    `BASE`, smoke.mjs nothing (its own Vite), t5453-standin.mjs bare.
  - Exit codes map to pass, could not run, not due and failure.
  - A failure that passes on its rerun files nothing. A pass with no earlier state files only the roll-up key.
  - Filing is faked: no tasks.py in the test.
- `node trainworld/checks/standing.mjs plan`. Read the list, and spot-check about 10 skipped or bare entries against
  their headers. Wrong ones go in `EXCEPTIONS`.
- `node trainworld/checks/standing.mjs run --only t1007-panic.mjs,t5453-standin.mjs --state <scratch> --no-file` in the
  tree: one browser check, one Node check, about 3 minutes. Then `venv/Scripts/python.exe trainworld/tools/checks_index.py`
  shows both in the master column.
  - **Stop rule:** each result in state.json equals the exit code of running that check directly in the same tree. If
    they differ, stop and report.
- `node trainworld/checks/gates.mjs --change tooling`. Budget: tooling, one game run, no benchmarks.
- Fixtures: the checks themselves; test_recurring.py's temp-root setup (`run_on`) for `file_one`.

## Estimate and builder
- Similar Astra tooling landings: T-7085 (+168 -69, 20.2 min), T-7081 (+223 -89, 9.5 min), T-7083 (+115 -37,
  7.2 min); T-4426 made settings-matrix in 8.7 min (Sonnet) (agent-tokens.jsonl, landings.jsonl).
- This plan is about +450 -40 with its tests, plus a 3-minute live run: **45-60 min, Astra** (codex_agent.py).
- The first real pass (about 3.5 hours, at night) is not part of the landing. Its roll-up task is the follow-up.

VERDICT: simplest
