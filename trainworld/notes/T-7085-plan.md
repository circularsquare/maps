# T-7085 plan: landings take minutes, not half an hour

Written 12-18 against master 9943e350e by planner p7085. Read-only: timings come from the finish logs in
artifacts/trainworld (574 logs since 12-12), the close-check files of 12-18, and held-saves/reference.json.

Orchestrator's calls 12-18, folded in: (1) the landing check stays blocking (8 named saves before the commit, all 40
at release prep, the `--pin`/`--stopped`/`--rail-loss` flow kept); (2) the close check runs in the background from
finish's start and is waited on before landing.lock; (3) the light agent WASM builds skip wasm-opt (in this build);
(4) the full Rust suite stays at landing; "only changed modules" is written below as an optional stage 2 for Anita,
not in this build.

## Where a landing's time goes today

T-6488 (a change to world/load.rs, so it ran the held saves), one step after another, nothing side by side:
- Close check: 0.7 min (Opus, 42 s). It runs first and alone; nothing else starts until it answers.
- Compile check and full Rust tests: 5.7 min.
- Rebuilding the tree's WASM so the held saves can load: 6.3 min (track module 4.3, demand module 1.8, corridor file 0.2).
- 40 held saves: 10.4 min. 38 of them were done after 4 min; one player's Korea save then ran alone for over 6 more
  minutes (8 min on its own), and game-day-324 took 7.6. Four old-format saves (Korea, game-day-324, World Sandbox,
  Polska) are 93% of the run's load time (1160 of 1251 s).
- Taking landing.lock, rebasing, the checks again (all cached), commit: about 0.6 min.
- Total about 24.5 min.

Across 12-12 to 12-18: landings with no sim/ change took a median 1.0 min plus the close check; sim/ landings without
held saves 13.4 min (full Rust tests a median 8.3 min, then the main tree's WASM rebuild after the commit); the 37 with
held saves 22.9 min. Close checks on 12-18: median 45 s, 24 to 160 s (40 checks).

Her questions, answered plainly:
- **Held saves never run for cosmetic changes.** They run only when a sim/ change touches how saves load (the save
  folders, world/load.rs, mend.rs, or a line naming one of about 30 load functions). UI, text and CSS landings run the
  typecheck (about 4 s) and the close check, nothing else.
- **The model review that blocks is the close check.** The "Code written" review happens during the build, not in
  finish. The close check does block: its "not done" or "further away" answer refuses the landing (her 12-16 and 12-17
  rules on goals), so it has to finish before the commit. It does not have to finish before the tests start.
- **What blocks, in order:** close check, Rust tests, tree WASM build, held saves. The last three are cargo or WASM
  work; the close check is a model call that waits on nothing.

## Simplest model and invariant

- **Invariant: before landing.lock, a landing has passed the close check, the Rust tests on what lands, and a fixed
  set of 8 held saves; before a publish, all 40 held saves pass on the release commit.** The close check starts when
  finish starts and runs beside everything else. Agents' WASM is built without wasm-opt; what ships is built with it.
- **What protects players stays:** a save that stops loading is still caught before a publish (all 40 at release
  prep), and at landing the 8 cover every save level band the loader branches on, including the old track model.
- **Nothing simpler keeps the landing check blocking.** The tree WASM build cannot run beside the Rust tests: both
  build in the tree's one cargo folder and cargo makes the second wait ("Blocking waiting for file lock on build
  directory", 12 times in older finish logs). A second build folder per tree costs about a GB and a cold cache, so the
  build is made shorter instead (wasm-opt, below). Running the 8 saves after the commit would be simpler still; the
  orchestrator kept the blocking check.

## The landing set (8 saves, about 27 s of loading, under 1 min with 3 workers)

One per save level band (the level thresholds in sim/src/track/save.rs: 41, 47, 63, 73, 80, 81, 87, 93), the fastest
with real lines. No held save sits in 73-79 or above 93.
- game-day-212 (level 41, old track model TWT6, 44 lines, 10 s): same kind as the four slow ones, at an eighth the time.
- new-york-day-1 (44: after the 0.4 balloons rule at 41, before old node stations at 47).
- helsinki-day-5 (48: before old turnbacks at 63).
- helsinki-day-77 (70: before ends and old cycles at 73).
- new-york-boblovespi-day-489 (80: the loops level; a player's 89-line New York, 7.5 s).
- helsinki-day-99 (82: after ones at 81, before push-free at 87).
- shanghai-metro-reality-dalex-day-8 (90: a player's 83-line Shanghai, before the legacy level 93).
- helsinki-day-121 (93: the newest held level, 58 lines).

## Changes

- **checks/held-saves.mjs**
  - `LANDING` (new, exported): the 8 file names above, one comment line on why (one per level band).
  - `parseHeldArgs`: a `--landing` boolean; refused with `pin`.
  - `main`: with `--landing`, `names` is `LANDING` (an unknown name throws, as today).
  - `verdict`: a fifth argument, the set (`all` or `landing`); the landing set's file name ends `-landing`, so a
    landing verdict is never read as a full one.
  - `preparePins`: takes the set and builds the same verdict name.
- **checks/agent-tree.mjs**
  - `heldSaves`: runs held-saves.mjs `--landing` and passes `landing` to `preparePins`.
  - `previewHeldSaves`: "would run the held-saves check on its 8 landing saves: <reason>".
  - `startCloseChecks` (new, from `parseFinish` after the not-done guard): per `--task`, starts close_check.py in the
    background with `--result <file>` (stdout and stderr to a log beside it), then waits until that file says
    `asking`, so the patch and brief are written before finish touches the tree (WIP commit, rebase).
  - `joinCloseChecks` (new, at the end of `prepare` in `finishRound`, dry runs too): waits for each result; `code 1`,
    or a process gone with no result, fails that tree with today's refusal text. Sets `closeCheck[t]` and the
    `--goal-ok` line in the message as `parseFinish` does now. All prepares run before the first landing
    (`runLandingRound`), so a refusal still lands nothing; it can leave the tree rebased and its changelog parked,
    which the next finish handles as today.
  - `parseFinish`: the `spawnSync` of close_check.py goes; it calls `startCloseChecks`. Every tree of a round now
    asks at once instead of in turn.
- **tools/close_check.py `main`:** `--result <file>`: writes `{"state": "asking"}` once `write_brief` returns, then
  `{"code": n, "message": "..."}` at the end, each through a temp file and `os.replace`. Without it, unchanged.
- **app/package.json `wasm:agent:track`, `wasm:agent:demand`:** wasm-pack gains `--no-opt`. These are the light agent
  builds only: a tree's `agent_cargo.py wasm` (workers' game runs, and a landing's tree build for held saves or the
  app/ typecheck) and the main tree's rebuild after each sim/ landing (`agent-tree.mjs rebuildWasm`). In T-6488's log
  wasm-opt was most of the 2.3 min after cargo for track and about 1 min for demand. **The shipped and 8800 builds keep
  wasm-opt:** `wasm`, `wasm:track`, `wasm:demand` (profile `wasm`) and tools/snap_wasm.py's own TRACK and DEMAND
  commands (used by snap8800, deploy and perf_bench) are not touched.
- **Docs:** landing.md (the held-saves bullet: the 8 landing saves before the lock, all 40 at release prep; the close
  check bullet: it starts with finish and is answered before the lock); publish.md "Release prep" and the publish
  skill (.claude/skills/publish/SKILL.md, a new step before the smoke: `node trainworld/checks/held-saves.mjs` from the
  maps root on master's main-tree WASM, `agent-tree.mjs wasm` first if a rebuild is owed, about 10 min, started early
  in the background; a failure gets a fix task or a `held-saves.mjs pin --wasm trainworld/app/src/wasm/track --lines
  or --stopped or --rail-loss --why`, and the publish waits for it); trainworld/CLAUDE.md "Old saves test only
  conversion" (the landing runs the 8, release prep all 40); agent-tree.mjs header comment (held saves line).

## Readers, from a search (owner in brackets)

- `verdict` [held-saves.mjs]: held-saves.mjs:285 (def), :371 (preparePins), :438 (main); held-saves.test.mjs:9, :85,
  :98, :108.
- `preparePins` [held-saves.mjs]: agent-tree.mjs:687 (heldSaves); held-saves.test.mjs:89, :100, :110, :111.
- `parseHeldArgs` [held-saves.mjs]: held-saves.mjs:412; held-saves.test.mjs:9, :31.
- held-saves.mjs command line: agent-tree.mjs:688; docs/orchestrator/landing.md:54-67; trainworld/CLAUDE.md:212.
- `heldSaves` / `previewHeldSaves` [agent-tree.mjs]: :679, :989 (testBeforeLock), :1092 (landTree); :674, :1640, :1858.
- close check in finish [agent-tree.mjs]: `closeCheckArgs` :1514, used at :1590; `closeCheck[t]` :1509 (doneArgs),
  :1592-1594, :1773 (failure to-do lines).
- close_check.py command line [close_check.py]: agent-tree.mjs:1590; board/build.py:334-358 (`_review_items` finds
  live close_check.py processes by command line; `--result` changes nothing there); T-7083's planned runner call
  (passes no `--result`); test_close_check.py:76-77 (calls `check`, not `main`).
- `wasm:agent*` scripts [app/package.json]: agent_cargo.py:1248-1255 (`wasm_script`), :1666-1670; agent-tree.mjs:1289
  (`rebuildWasm`); tools/snap_wasm.py:5 (docstring naming the light build). Names unchanged, so no reader changes.

## Deletes

- The `spawnSync` close check loop body in `agent-tree.mjs` `parseFinish`, replaced by `startCloseChecks`.
- Nothing else goes: the `--pin`, `--stopped` and `--rail-loss` flow stays, now over the 8 saves.

## What the player will see

Nothing: this changes how landings are checked. No player text, no changelog item. **Not asked for:** none.

**Goals and track rules:** no goal gets less true; "a line's drawn path has no gaps at joins, on any save" is checked
on all 40 before each publish, as today. No track rule rows added or removed.

**Edit time:** not the game's. **Derived state:** verdict files gain a `-landing` twin (a cache keyed by build,
reference and check, as now); one result file per close check, written once
(`artifacts/trainworld/gemini/close-<tree>-<id>-result.json`).

## Tests (what each must show)

- held-saves.test.mjs: `parseHeldArgs(['--landing'])` sets it and `pin --landing` throws; the landing and full
  verdict names differ for the same build; `preparePins` with `landing` accepts a `-landing` memo and refuses a full
  one. That every `LANDING` name is in the real reference.json is shown by the done run, not a unit test.
- test_close_check.py: `main` with `--result` and a fake reviewer writes `asking` before the reviewer is called and
  then the code and message it printed; a refusal writes code 1.

## Done command

- `node --test trainworld/checks/held-saves.test.mjs`
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_close_check.py`
- `node trainworld/checks/held-saves.mjs --landing` on the main tree: 8 saves, 0 failures, under 1 min.
- `node trainworld/checks/agent-tree.mjs finish <a sim tree touching the load path> "..." --task T-x --outcome "..."
  --dry-run`: prints the close check's answer after the quick checks and the 8-save preview line.
- `node trainworld/checks/gates.mjs --change tooling`. Budget row: none of the game rows. Fixtures: the temp roots in
  held-saves.test.mjs (`preparePins` test) and the fake reviewers in test_close_check.py (`answering`).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm --all` in the builder's tree: no "Optimizing wasm
  binaries" line, the build minutes and both sim_bg.wasm sizes in the report (master's figure: T-6488's 4.3 and 1.8 min);
  then one `play.mjs` game load on that build (the App logic row: one game run).
- Stop rule: the first real load-path landing after this lands shows the close check line before the Rust tests
  end, and its held-saves step under 1 min, against T-6488's 0.7 and 10.4 min in the same log format.

## Production files

- trainworld/checks/held-saves.mjs#LANDING#parseHeldArgs#main#verdict#preparePins
- trainworld/checks/agent-tree.mjs#heldSaves#previewHeldSaves#startCloseChecks#joinCloseChecks#parseFinish#finishRound
- trainworld/tools/close_check.py#main
- trainworld/app/package.json (the two `wasm:agent:*` scripts)
- Tests: trainworld/checks/held-saves.test.mjs, trainworld/tools/test_close_check.py
- Docs: trainworld/docs/orchestrator/landing.md, trainworld/docs/orchestrator/publish.md, trainworld/CLAUDE.md,
  .claude/skills/publish/SKILL.md (outside trainworld/: the orchestrator's own edit at landing)

## What it saves, estimate, builder

Expected minutes per landing kind after this build (finish start to commit; today's median in brackets):
- **No sim/ change** (UI, text, CSS, tools, docs): about 2 (2). Nothing to cut: typecheck 4 s plus the close check.
- **sim/, not the load path:** about 7-9 (8-9). The close check's 0.7 min is hidden behind the full Rust tests (median
  8.3, T-6488's 5.7). The main tree's WASM rebuild after the commit drops from about 5 min to 2-3 without wasm-opt, so
  the whole finish goes from 13.4 to about 10-11.
- **sim/, load path:** about 10-13 (22.9; T-6488 24.5). Rust tests 5.7-8.3, tree WASM about 3 (was 4.9-6.3), 8 saves
  under 1, lock and commit 0.6. T-6488's shape comes out at about 10 (60% off, 14.5 of 24.5 min).
- The 10-minute goal holds for load-path landings at T-6488's test time, not at the median; the 5-minute goal for sim/
  landings needs stage 2 below.

About 125 lines added, 15 removed. Similar tooling: T-6707 (close_check, +41/-28, 36 min), T-6643 (+89/-5, 50 min).
**45-60 minutes of one agent, Astra** (the recent close_check and finish work was Astra's).

## Stage 2, optional, for Anita to switch on (not in this build)

Ask Anita: keep the full Rust suite at every sim/ landing (her 12-08 rule for changes that move routes or capacity),
or let the landing run less when the worker's full run already passed?
- **(a) Only the changed modules' tests:** when the worker's full suite passed on its own sim/ (agent_cargo's
  tw-sim-tested stamp for that hash) and master's sim/ changes since the merge base touch none of the tree's files,
  the landing runs `agent_cargo.py test` without `--full` (the tests of the modules the tree changed) on the rebased
  tree. Saves only about 1-2 min: the test build still compiles the whole sim crate (about 3.5 of T-6488's 5.7 min).
- **(b) Compile check only** under the same condition: about 0.8 min instead of 5.7-8.3, so a sim/ landing commits in
  about 2-3 min and a load-path one in about 5-6. This is the one that reaches 5 minutes. The risk both share: two
  trees whose tests pass apart and fail together reach master, caught by the next full run (the next landing that
  does run it, or release prep).
- Either is one switch in `agent-tree.mjs` `rustStep` plus a check of the stamp and of master's files since the merge
  base; its own task, about 30 min.

## Further ideas (not in this build)

- Running the 8 saves after the commit instead of before is simpler (no tree WASM build before the lock, no pin flow in
  finish); the orchestrator kept the blocking check (12-18).
- Odd number: the Korea and game-day-324 saves take about 8 min each to convert on load. DECISIONS 12-14 accepted
  slower old saves for World Sandbox; a player loading one of these waits far longer.

VERDICT: simplest for a landing check that still blocks (running the 8 saves after the commit would be simpler; not
taken).
