# T-6776 plan: a hosted test game gets the same cores as any check

**Call made mid-build, 12-17 00:16 (orchestrator, answering t6776's question 1):** Proceed. Match the other checks' rule, not a stricter one: a lease takes fewer than asked down to TW_CORES_MIN (default 2), and a grant below that minimum is released and waited on again. So reject short grants only when they are under the minimum. Yes, add the count to the still-loading line. Question: "T-6776 draft differs from code. play.mjs still loading prints phase and log only, so I would explicitly add the count there. cores.py clamps even a full claim to the ledger, pool or outer cap, and lease accepts any positive grant. Should I keep lease unchanged for normal contention as drafted, or reject and release short grants too? I recommend rejecting short grants to uphold the invariant. The runner does force 1 as the plan says, explaining the task context discrepancy. OK to proceed?"

**Call made mid-build, 12-17 00:16 (orchestrator, answering t6776's question 2):** Go back to the plan as drafted: a hosted game waits for its full count (3) each time, and I withdraw my earlier minimum-of-2 answer. A process that pins before it claims needs a fixed count, and the plan's version is the simplest that keeps it. No first-take-then-fixed, no re-pinning. Keep the still-loading line's count. Question: "A lazy lease pins Node before taking a grant, then Chrome and demandWorkers stay fixed across idle drops. To honor your minimum of 2 without exceeding a smaller grant, I recommend first take with --min 2 before pinning, then pin to actual grant and require that same grant on later takes for stable worker count. Alternative always pin to 2 wastes the third core, or repin Node, Chrome watcher and live page on every take (large change). Should I implement first take then fixed, including MCP which shares lazy corePlan, or return to full 3 each time as drafted?"

**Call made mid-build, 12-17 00:17 (orchestrator, answering t6776's question 3):** Keep lease untouched. A cap below 3 doesn't happen here (the cap is 14 and only changes on Anita's word), so no code for it and no doc line. Finish and report. Question: "Full count every time confirmed. One remaining edge: cores.py silently reduces even a full claim when the total cap itself is below 3 (different from ordinary contention). Keep lease untouched as drafted and document this limitation, or release and retry below-count grants until TW_CORES_TIMEOUT? I recommend release and retry only in this exceptional case for the full-count guarantee."

Written 12-17 against master 644f58aa3, read from the code; nothing was run. Builder: Astra. One landing.

## What actually happened (the task's Context has the cause wrong)
- The worker runner asks for one core by name. `gemini_agent.open_game` starts every hosted game with
  `play.mjs start <game> --port P --cores 1 ...`. `codex_agent.py` and `claude_agent.py` reach it through
  `gemini_agent.prepare_run`, so Astra, Neon and Claude workers all get it.
- `play.mjs start` turns `--cores 1` into `TW_CORES_WANT=1` for the game process. `corePlan({ lazy: true })` reads it once:
  n = 1, so it pins Node and later Chrome to one core and gives the page `?demandWorkers=1`. The lease asks the ledger for
  exactly 1 core, with no `--min`, each time the game works.
- So the ledger never limited these games. The ledger row `check-play-<pid>` was 1 core because 1 is all the game asked
  for. A free ledger later can't help, because n is fixed when the process starts. "Takes whatever is free at start and
  never grows" is not what the code does. It takes what it was told, which was 1.
- `--cores 1` dates from T-5048 (notes/T-5048.md). The game used to hold its claim for the whole run, so 1 was a cheap
  default. Since T-5048 the game only holds its cores while it works, so the reason for 1 is gone. On 1 core the North
  America save's main thread, its one solving worker, the aux workers and the GPU process all share a core. That explains
  the 165 s toolbar read and the skewed timings.
- Same cause in T-6766 (notes/T-6766.md: "The NYC host remained on one core despite --cores 6"). That plan's `--cores 6`
  could not reach the runner's game either.

## Simplest model and invariant
- **Invariant: a hosted game's core count comes only from checks/cores.mjs, the same `TW_CORES_WANT` (default 3) that every
  check reads. The game waits until that many are free and never runs on fewer.**
- The fix is a deletion: the runner stops passing `--cores`. play.mjs already waits for its full count before Chrome
  launches (phase `waiting-core`) and before each command. It never starts below its count, which is the wait-for-the-minimum
  behaviour the brief asks for. For a pinned-before-claimed process, the minimum is the whole count:
  - A lazy plan pins Chrome and sets the page's worker count before it claims.
  - So a grant below the pin would run Chrome over the ledger.
  - Re-pinning to a smaller grant would leave the game silently below what a timing run assumes, which is the fault here.
- Why nothing simpler works: nothing simpler exists. Making the lazy lease take fewer (a `--min`, or growing later) would add
  re-pinning and a page whose worker count no longer matches its cores. That is more code and brings back the silent shortfall.
- Small fold under "one copy per rule": corePlan reads `TW_CORES_WANT` in two places (the lazy branch clamps it, the eager
  branch doesn't). Read want once, clamped to 1..cores. min is `TW_CORES_MIN` (default 2, at most want) for an eager claim,
  and want for a lazy one. Behaviour is unchanged for every caller.
- Track rules: none touched. 0 rows added, 0 removed.

## Changes
- **trainworld/tools/gemini_agent.py**
  - `open_game`: drop `"--cores", "1"` from the `play.mjs start` call.
  - Module docstring: in the two places that say the game claims 1 core / `--cores 1`, say it claims the checks' count
    (checks/cores.mjs) only while it works.
- **trainworld/checks/cores.mjs**
  - `corePlan`: one read of want and min as above. `lease(name, n)` is unchanged.
  - Header: one line saying a lazy plan's minimum is its whole count, because it pins before it claims.
- **trainworld/checks/play.mjs**
  - `serve`: write `cores: plan?.n` in the first state save, so `play.mjs status` and `start`'s "still loading" line show
    the count while the game is `waiting-core`. Today they show `null cores`.
  - `serve`: two timeout messages name the count and where the queue is:
    - the command handler's lease wait (today "a free core from the ledger"): "N free cores from the ledger (cores.py list
      shows the queue)";
    - the load wait (today "the game to load"): it adds "waiting for N cores" when the phase is still `waiting-core` at
      the moment it times out.
  - Header line 2: "claiming its core" becomes "claiming its cores".
- **trainworld/tools/test_gemini_agent.py** `HostedGameTests.test_start_keeps_ready_and_slow_games_only_on_success`: one
  added assert that the `play.mjs start` arguments carry no `--cores`. It guards this exact special case.
  Nothing else needs a test. The cores.mjs fold changes no behaviour, and T-5048's lease script already covered the lease.

## Readers, from a search
- **`play.mjs start --cores` / `TW_CORES_WANT` for the hosted game.** Owner after the change: checks/cores.mjs `corePlan`.
  - gemini_agent.py:360 `open_game` (the one hard-coded `--cores 1`; deleted)
  - gemini_agent.py:470 `prepare_run` calls `open_game`
  - codex_agent.py:309 and claude_agent.py:436 call `prepare_run`
  - builder.py:542 calls `prepare_run` without `--game`
  - play.mjs:184 `start` (`--cores` sets `TW_CORES_WANT`; kept for hand starts on your own Vite)
- **`corePlan`** (behaviour unchanged): lib.mjs:95 `launchChrome`, held-saves.mjs:196, edit_bench.mjs:1154, play.mjs:275,
  mcp/session.mjs:201 (lazy, like play.mjs).
- **The state file's `cores`:** play.mjs:197 (`start`'s ready line), play.mjs:216 (`status`). gemini_agent reads only the
  first line of `start`'s output (gemini_agent.py:362), which is unchanged in form.
- **Docs that name the runner's count:** gemini_agent.py:31-32 and :47 (module docstring), play.mjs:2. No doc in docs/
  mentions it (grep "hosted game", "--game", "test game": no hits).

## Deletes
- `"--cores", "1"` in `gemini_agent.open_game`, and "claims 1 core" / "--cores 1" in its docstring.
- corePlan's second read of `TW_CORES_WANT` (the lazy branch's own clamp).

## What the player will see
Nothing. This is worker tooling. No player text and no changelog item.

## Not asked for (for the orchestrator, not Anita; none of it is in the build)
- Should a hosted game run on 4 cores (3 solving workers, perf_bench's 12-04 setup) instead of the checks' 3? I'd keep 3:
  a worker's timing compares master and its change in the same game, so the count only has to be steady and more than 1.
  The formal timing is perf_bench under bench_hold. Changing it later means changing the one default in cores.mjs or
  giving play.mjs its own default.
- Planner brief / docs/orchestrator.md: a plan for a runner-hosted game should not name `play.mjs start --cores N`, since
  the worker can't restart the game. T-6766, T-6767 and T-6773's plans did. One line in the planner brief would stop that.
- Idea: GAME_TEXT could tell the worker to run `play.mjs status` first, to read the game's core count.

## Edit time and derived state
- Not game code. No scans, caches or per-edit work.
- Derived state: none. The count is read once per game process from the environment. The state file's `cores` is written
  once from the plan and never changes.

## Production files (for --files)
- trainworld/tools/gemini_agent.py#open_game#module docstring
- trainworld/checks/cores.mjs#corePlan#header comment
- trainworld/checks/play.mjs#serve#header comment
- trainworld/tools/test_gemini_agent.py#HostedGameTests

## Done command and checks (never stop or start a game, Vite or cores claim of anyone else's)
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_gemini_agent.py trainworld/tools/test_codex_agent.py trainworld/tools/test_claude_agent.py`
- `node --check trainworld/checks/cores.mjs` and `node --check trainworld/checks/play.mjs`
- `node trainworld/checks/gates.mjs --change tooling`
- Optional, only if the budget allows one game (Tooling row: none required): on the worker's own Vite,
  `play.mjs start nyc --port <own>` with no `--cores`. `play.mjs status` should read 3 cores, and
  `python cores.py list` should show `check-play-<pid>` with 3 while it loads. Then `play.mjs stop --port <own>`.
- Fixture: the existing mocked `sh` in `HostedGameTests`. No scene needed.

## Estimate
- Similar finished work: T-5048 changed the same three files (cores.mjs, play.mjs, gemini_agent.py) in 13.9 min (Sonnet,
  notes/agent-tokens.jsonl). Neon tooling runs of about +80 lines took 4-7 min (T-6083, T-6087, notes/T-6092-plan.md).
- This one is about +15/-12 over 4 files: **10-15 min of Astra**, or about 20 with one fix round. One landing, no split.
- When it lands, rewrite T-6776's Context to give the real cause (the runner's `--cores 1`), or close it with that outcome.

VERDICT: simplest
edit time: not game code
derived state: none
visible: nothing
