# T-7085 plan: landings take minutes, not half an hour

**Call made mid-build, 12-18 23:54 (orchestrator, to t7085):** Landing refused by the close check (artifacts/trainworld/review/close-check-T-7085-2026-12-18.md): the plan's verification runs were not done. Run them now as the plan says: the 8-save and 40-save held-saves checks back to back on the same WASM with scratch copies of the held folder (--root), the --no-opt agent WASM build beside master's build in the same run, and one play.mjs load check on the --no-opt build; report the minutes of each beside master's. If a command is refused, say which and why you need it, and stop; don't work around it. No code changes unless a run shows a fault; a failing test or a changed expected result goes back to me first.

Written 12-18 against master 9943e350e by planner p7085. Read-only: timings come from the finish logs in
artifacts/trainworld (574 logs since 12-12), the close-check files of 12-18, and held-saves/reference.json.

Orchestrator's calls 12-18, folded in: (1) the landing check stays blocking (8 named saves before the commit, all 40
at release prep, the `--pin`/`--stopped`/`--rail-loss` flow kept); (2) the close check runs in the background from
finish's start and is waited on before landing.lock; (3) the light agent WASM builds skip wasm-opt (in this build);
(4) Anita 23:45: "yes, lets do 8 chosen saves" and "i think running only the related parts tests is probably fine
and will save time overall": the landing runs only the changed modules' tests when the worker's own full suite passed
and master's sim/ changes since don't touch the tree's files; the full suite runs at release prep and whenever files
overlap. (5) Her close-check question: finish reuses the worker's draft verdict (T-7083's report gate) when the tree
is unchanged since; it asks again only if the tree changed after the report. **This plan lands after T-7083**, which
is in its tree (t7083) and edits close_check.py `check` too. Neon's plan check (notes/T-7085-check.md), every point checked against the code and taken: a stop
rule against master's figure in the same run; `check` gets the hook, since `write_brief` runs inside it; no hang on
answers that come before any brief, and old result files deleted first; close checks start in `finishRound` after
its validation, not in `parseFinish`; the dry run waits before printing the message; the new set arguments default
to `all`.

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

- **Invariant: before landing.lock, a landing has passed a close check of its tree as it is, the Rust tests of what
  it could break, and a fixed set of 8 held saves; before a publish, the full Rust suite and all 40 held saves pass
  on the release commit.** "What it could break": the tree's changed modules when its worker's full suite passed and
  master's sim/ changes since touch none of its files; else everything. A close check of the same tree state is
  asked once: the worker's draft verdict stands while the tree is unchanged. The close check starts when finish
  starts and runs beside everything else. Agents' WASM is built without wasm-opt; what ships is built with it.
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
  - `verdict`: a fifth argument, the set, default `all` (so today's callers and tests keep working); `landing`
    makes the file name end `-landing`, so a landing verdict is never read as a full one.
  - `preparePins`: a sixth argument, the set, default `all`; builds the same verdict name.
- **checks/agent-tree.mjs**
  - `heldSaves`: runs held-saves.mjs `--landing` and passes `landing` to `preparePins`.
  - `previewHeldSaves`: "would run the held-saves check on its 8 landing saves: <reason>".
  - `startCloseChecks` (new, called in `finishRound` right after its per-tree validation loop: duplicate names, tree
    folder, `cwdInside`, `inProgress`, pins without sim/; so a usage or validation exit, in `parseFinish` or there,
    leaves no close check running): per `--task` of every tree, deletes any old result file, starts close_check.py
    in the background with `--result <file>` (stdout and stderr to a log beside it), then waits until the file has
    `state: asking` or a `code`, or the process has exited. Then the patch and brief are written before finish
    touches the tree (WIP commit, rebase), and `--no-close-check`, a bad `--goal-ok` or a PlanError (which answer
    before any brief) cannot hang it.
  - `joinCloseChecks` (new, in `prepare`): on the real path after `testBeforeLock`; on the dry path before the
    `land ...` line that prints `s.message`, so a `--goal-ok` line shows there. Waits for each result; `code 1`, or a
    process gone with no result, fails that tree with today's refusal text. Sets `closeCheck[t]` and the `--goal-ok`
    line in the message as `parseFinish` does now. All prepares run before the first landing (`runLandingRound`), so a
    refusal still lands nothing; it can leave the tree rebased and its changelog parked, which the next finish handles
    as today.
  - `parseFinish`: the `spawnSync` of close_check.py goes (the not-done guard, `tasks.py done --dry-run`, stays).
    Every tree of a round now asks at once instead of in turn.
  - `rustStep(root, scope)`: `--full --force` as now, or `--force` alone (agent_cargo's changed-modules run,
    `test_plan`/`changed_test_filters`, which already falls back to the full suite when a change reaches every test).
  - `rustScope` (new, in `testBeforeLock` after `stageLanding`, before `rebaseOnto`): `changed` when `agent_cargo.py
    tested` passes on the tree as it is (the worker's full suite passed on this exact sim/), and no file under
    trainworld/sim/ that the tree changes was changed on master between the tree's merge base and the landing base;
    sim/Cargo.toml, Cargo.lock and build.rs on master count as touching every file. Else `full`. Stored on the spec
    with that merge base; the log line says which and why.
  - `quickChecks` and `landTree`: take the scope. Under the lock, a sim/ unchanged since the pre-lock pass skips the
    Rust step (the changed-modules run writes no stamp, so it would run again); a moved master works the scope out
    again from the stored merge base.
- **tools/agent_cargo.py:** `tested` (new command beside `checked`): exit 0 when the tw-sim-tested stamp holds
  `sim_tree()` now, else 1. `--tree` as for the others.
- **tools/close_check.py:**
  - `write_brief` is called inside `check`, so `check` gains an `on_asking` callback, called once `write_brief`
    returns; `main` gains `--result <file>`, passes a callback that writes `{"state": "asking"}`, and writes
    `{"code": n, "message": "..."}` for every return of `check` (the skip, goal-ok, reuse and PlanError ones too), each
    through a temp file and `os.replace`. Without `--result`, unchanged.
  - `tree_state(tree)` (new): the git tree hash of trainworld/ as it is now (temporary index: `read-tree HEAD`,
    `add -A` with `PATCH_SPEC`, `write-tree`, as agent_cargo's `sim_tree` does for sim/). Untracked files count;
    game json does not.
  - `check`, draft path (T-7083's `--draft`): on a "done" answer, also writes
    `artifacts/trainworld/gemini/close-<tree>-<id>-draft.json` with the tree state and the message.
  - `check`, landing path: without `--rest` and `--goal-ok` (the draft check refuses both, so its verdict can't cover
    them), when that file exists and its state equals `tree_state(tree)` now, returns 0 with its message plus "(on
    the worker's report; tree unchanged)", asking no one. Any change to the tree since (code, notes, a rebase) asks
    again as today.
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
  or --stopped or --rail-loss --why`, and the publish waits for it). The same step runs the full Rust suite on master
  (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, about 8 min, beside the held saves); a
  failure is a fix task and the publish waits. trainworld/CLAUDE.md "Old saves test only conversion" (the landing
  runs the 8, release prep all 40) and the budget table's sim row (the landing runs the changed modules' tests after a
  worker's full pass, the full suite when files overlap; release prep runs it all); agent-tree.mjs header comment
  (held saves and Rust test lines); landing.md "The close check" (a worker's draft verdict stands while the tree is
  unchanged).

## Readers, from a search (owner in brackets)

Searched on master 71e2ec2d1. T-7081 (planned, not on master yet) changes agent-tree.mjs `endLanding` and
snap_wasm.py `main`; this plan touches neither, and a light build with `--no-opt` still writes no `full.json`, so
T-7081's light/full test is unchanged. The line numbers below shift once it lands; the function names hold.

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
- `check` / `write_brief` [close_check.py]: `write_brief` at close_check.py:271 inside `check`; `check` from `main`
  :312 and test_close_check.py:77. The early returns before the brief: :247-250 (goal-ok, skip), :272-273 (PlanError).
- `rustStep` [agent-tree.mjs]: :673 (def), :700 (`quickChecks`), :987 (`testBeforeLock`). `testBeforeLock`: :978,
  :1663 (finish), :1878 (the `land` command: no spec, so always `full`, as today).
- tw-sim-tested stamp [agent_cargo.py]: `TESTED` :95, `stamp_matches` :553, written after a passing full run
  :1659-1661, read to skip a repeat :1571; `checked` :567 and its command :1525 (the pattern `tested` copies);
  `test_plan` :952-962 (`changed_test_filters` :857, None means the full suite).
- The draft verdict [close_check.py, in tree t7083 until T-7083 lands]: close_check.py:249-312 (`check` with
  `draft`), gemini_agent.py:637-667 (`draft_hold`, which writes only its marker lines today, so the tree state has to
  be written by `check`, the one owner of verdicts).
- `finishRound` stages [agent-tree.mjs]: the validation loop :1607-1617; dry `prepare` prints `s.message` at :1658 and
  returns at :1660; the real path's `testBeforeLock` at :1663; `finishRound(parts.map(parseFinish))` at :1907.
- `wasm:agent*` scripts [app/package.json]: agent_cargo.py:1248-1255 (`wasm_script`), :1666-1670; agent-tree.mjs:1289
  (`rebuildWasm`); tools/snap_wasm.py:5 (docstring naming the light build). Names unchanged, so no reader changes.

## Deletes

- The `spawnSync` close check loop body in `agent-tree.mjs` `parseFinish`, replaced by `startCloseChecks`.
- The fixed `--full` in `rustStep`, replaced by the scope.
- Nothing else goes: the `--pin`, `--stopped` and `--rail-loss` flow stays, now over the 8 saves.

## What the player will see

Nothing: this changes how landings are checked. No player text, no changelog item. **Not asked for:** none.

**Goals and track rules:** no goal gets less true; "a line's drawn path has no gaps at joins, on any save" is checked
on all 40 before each publish, as today. No track rule rows added or removed.

**Edit time:** not the game's. **Derived state:** verdict files gain a `-landing` twin (a cache keyed by build,
reference and check, as now); one result file per close check, written once
(`artifacts/trainworld/gemini/close-<tree>-<id>-result.json`); one draft record per done draft verdict
(`close-<tree>-<id>-draft.json`), which is never refreshed: it is compared with the tree's state, and a different
state means ask again. The Rust scope is worked out at each landing, not stored.

## Tests (what each must show)

- held-saves.test.mjs: `parseHeldArgs(['--landing'])` sets it and `pin --landing` throws; the landing and full
  verdict names differ for the same build; `preparePins` with `landing` accepts a `-landing` memo and refuses a full
  one. That every `LANDING` name is in the real reference.json is shown by the done run, not a unit test.
- test_close_check.py: `main` with `--result` and a fake reviewer writes `asking` before the reviewer is called and
  then the code and message it printed; a refusal writes code 1; `--skip` and an unanswered `--goal-ok` write their
  code with no `asking` first. A done draft writes the draft record; the landing check then answers from it with no
  reviewer called while the tree is unchanged, and calls the reviewer after one file in the tree is edited, after an
  untracked file is added, and when `--rest` is given.
- test_agent_cargo.py: `tested` exits 0 when the stamp holds the current sim/ hash and 1 after a sim/ edit (copy the
  `.sim-tree` stamp test's temp tree).
- agent-tree's scope has no unit test (finish isn't unit-tested); the dry runs below show it.

## Done command

- `node --test trainworld/checks/held-saves.test.mjs`
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_close_check.py`
- On the main tree's WASM, in one run: `node trainworld/checks/held-saves.mjs --landing --root <scratch copy of the
  held folder>` then the same without `--landing` (master's 40), so neither reads a cached verdict. Both times and
  both failure lists in the report; the 8-save run is shorter and every failure it shows is in the 40-save list.
- `node trainworld/checks/agent-tree.mjs finish <a sim tree touching the load path> "..." --task T-x --outcome "..."
  --dry-run`: prints the close check's answer and the `--goal-ok` line before the `land` line, and the 8-save
  preview line. The same with `--no-close-check "test"` returns at once (no wait on an `asking` that never comes).
- Rust scope, in the builder's tree with a small sim/ change, against master's full run in the same run: after
  `agent_cargo.py test --full` passes, the finish dry run says "changed modules"; after one more sim/ edit, or with
  master changing one of the tree's sim/ files, it says "full suite" and why. The real landing's changed-modules run
  takes less time than the full run its worker just did, both in the report.
- `node trainworld/checks/gates.mjs --change tooling`. Budget row: none of the game rows. Fixtures: the temp roots in
  held-saves.test.mjs (`preparePins` test) and the fake reviewers in test_close_check.py (`answering`).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm --all` in the builder's tree twice, back to back:
  first with master's package.json scripts, then with `--no-opt`. Both builds' minutes and sim_bg.wasm sizes in the
  report; the second has no "Optimizing wasm binaries" line. Then one `play.mjs` game load on the second build (the
  App logic row: one game run).
- Stop rule, each against master's figure in the same run: the 8-save run takes less time than the 40-save run and
  shows no failure the 40 don't; the `--no-opt` build takes less time than master's. In the first real load-path
  landing's log, the close check's answer is in before its Rust tests end.

## Production files

- trainworld/checks/held-saves.mjs#LANDING#parseHeldArgs#main#verdict#preparePins
- trainworld/checks/agent-tree.mjs#heldSaves#previewHeldSaves#startCloseChecks#joinCloseChecks#parseFinish#finishRound#rustStep#rustScope#testBeforeLock#quickChecks#landTree
- trainworld/tools/close_check.py#main#check#tree_state
- trainworld/tools/agent_cargo.py#tested#main
- trainworld/app/package.json (the two `wasm:agent:*` scripts)
- Tests: trainworld/checks/held-saves.test.mjs, trainworld/tools/test_close_check.py, trainworld/tools/test_agent_cargo.py
- Docs: trainworld/docs/orchestrator/landing.md, trainworld/docs/orchestrator/publish.md, trainworld/CLAUDE.md,
  .claude/skills/publish/SKILL.md (outside trainworld/: the orchestrator's own edit at landing)

## What it saves, estimate, builder

Expected minutes per landing kind after this build (finish start to commit; today's median in brackets). "Changed
modules" means the worker's full suite passed and master's sim/ since touches none of the tree's files; "full"
otherwise.
- **No sim/ change** (UI, text, CSS, tools, docs): about 1 when the worker's draft verdict stands, about 2 when the
  tree changed after the report and the reviewer is asked again (2).
- **sim/, not the load path:** changed modules about 5-7, full about 7-9 (8-9). The changed-modules run still builds
  the whole crate's test binary (about 3.5 of T-6488's 5.7 min), so it saves the test run itself, about 1.5-2 min.
  The main tree's WASM rebuild after the commit drops from about 5 min to 2-3, so the whole finish goes from 13.4 to
  about 8-10.
- **sim/, load path:** changed modules about 9-11, full about 10-13 (22.9; T-6488 24.5). Tree WASM about 3 (was
  4.9-6.3), 8 saves under 1, lock and commit 0.6. T-6488's shape comes out at about 8.5 (65% off, 16 of 24.5 min).
- The 10-minute goal holds for load-path landings on the changed-modules path. The 5-minute goal for sim/ landings is
  still out of reach: the test binary's build alone is about 3.5 min.
- Today most sim/ workers run the changed-modules tests, not `--full` (the full suite is asked for only when a change
  moves routes or capacity), so many landings will still take the full path. See the first idea below.

About 200 lines added, 15 removed. Similar tooling: T-6707 (close_check, +41/-28, 36 min), T-6643 (+89/-5, 50 min).
**60-80 minutes of one agent, Astra** (the recent close_check and finish work was Astra's), inside one worker run.
It starts after T-7083 lands. If it runs long, the split by landing is: (1) held saves, wasm-opt, the background
close check and its reuse; (2) the Rust scope.

## Further ideas (not in this build)

- Sim/ briefs could ask the worker for one `agent_cargo.py test --full` as its last step before reporting. That is
  about 6-8 min of the worker's time (no one waits on it), and the landing then takes the changed-modules path.
- Compile check only (no tests) on the same condition as the changed-modules run would get sim/ landings to about 2-3
  min; she chose the changed modules' tests.

- Running the 8 saves after the commit instead of before is simpler (no tree WASM build before the lock, no pin flow in
  finish); the orchestrator kept the blocking check (12-18).
- Odd number: the Korea and game-day-324 saves take about 8 min each to convert on load. DECISIONS 12-14 accepted
  slower old saves for World Sandbox; a player loading one of these waits far longer.

VERDICT: simplest for a landing check that still blocks (running the 8 saves after the commit would be simpler; not
taken).
