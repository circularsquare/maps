# T-6806 plan: building a station is as quick as on live

**Call made mid-build, 12-17 09:34 (orchestrator, to t6806):** The core hold was busy for 30 min with b6807's browser timing runs (now finished and its tree removed); nothing in your step was wrong. Retry step 1's bench now, same command. If the hold wait times out again, stop and report the wrapper's last lines; don't retry another way. Then carry on with the plan as briefed.

Written 12-17 against master a81b4d295 and live 0.4.7.4 (tag bench/v0.4.7.4, 882d5358c). Read only: code, git and the
edit ledger. Nothing was built or run. Paths are under `trainworld/` unless they start with `app/` (= `trainworld/app/`).

## What the number is
- edit_bench.mjs:594 places a station with the station tool on blueprint track drawn on open ground, off the end of
  NYC's biggest line (`PLACES`, :312-332): no line runs on it. `station: built` (`editsOf`, :252-283) is pointerdown to
  the first frame drawn after the first `r.setNetwork` following the edit's `applied` word.
- That covers: the click (stationTool.ts `stationClick`), the worker's apply and word (clock.worker.ts `handleEdit`, a
  patched click, answered at the word), the follow-up (clockFollowUp.ts `later` -> `stepThenRun` -> `followSteps`),
  the state's rows and network built in pieces, the page's take and `setNetwork`, one frame.
- Ruled out by reading:
  - **Trips.** The station touches no line, so `trips` stays false on both builds and the page does not hold the
    state for trips (clockClient.ts:1086).
  - **The page's take, and the network build in general.** Edits that go through the same take and build are faster
    on master: Construct a line 191 vs 236 ms, delete a line 201 vs 298 ms (pass 2).
  - **The apply.** `commit_local` does the same work on both (history.rs:610 vs live world.rs:2061).
  - **The patch.** `mapPatch` adds `rail_polylines_of` for a few touched pieces (clockPatch.ts:86). That is a few ms.
  - **The hover check.** c66fd3675 holds it while the click is out, and `trial_light` is cheap.

## Cause (by reading; step 1 confirms it before anything is changed)
The station's **name** throws away the network the worker is building for that station, and master's build is long
enough that this happens nearly every time.
- The page posts the name after the next paint plus the lookup, 16-250 ms after the click (stationTool.ts `nameLater`,
  post at :288).
- In the worker, a `stationName` message "goes ahead" of a waiting follow-up (clockFollowUpOrder.ts `goesAheadRule`,
  stationName clause; clock.worker.ts:433). `standAside` (clockFollowUp.ts:206-212) drops `f.job`, so every piece
  already built is thrown away. The name's own `later` joins the carried follow-up, and its state starts again from
  the rows read.
- **Live** settled the owed services in one task, read the rows in one task, then built the network in 6 pieces:
  about 7 timer tasks, mostly done before a name came.
- **Master** spreads the same follow-up over about twice as many tasks:
  - T-4442's owed train work in up to 5 pieces (`followSteps` settle loop, `settle_owed_step`);
  - T-6717's rows pieces (clockMain.ts `buildStateSteps`: stamps, tables, marks, rest);
  - the same 6 network pieces.

  Each piece is a nested `setTimeout(0)`, which Chrome clamps to at least 4 ms once timers are nested 5 deep. So the
  build takes longer, the name lands inside it more often, and each restart costs a whole rows read and network build.
- This fits the samples. Master's are two clusters: 124-126 ms when the name came early, 264-543 ms when it came
  mid-build. Live's spread is narrower (53-141 ms).
- The restart was on live too. What master added is the longer, more cut-up build that makes it bite.

## Simplest model and invariant
- **Invariant: work begun on an edit's network is thrown away only for an edit that changes what the network draws.**
  - A name changes no drawn piece: nothing in the renderer's network has a name (T-3803's note, clock.worker.ts:793-794).
  - So a name never restarts a state that has begun. It goes ahead only of a follow-up that has not begun, which
    costs nothing, and is in that state as today.
  - Once the state has begun, the name runs what is left of the follow-up in one block (the `guardedFollowUp` path
    every other non-edit message takes, clock.worker.ts:435-436), then names the stations in a name state of its own
    (its `later({ name: true })`, unchanged).
- **Why nothing simpler works:**
  - Making `stationName` a "wait" message (kept until the state went) also never restarts. But during quick station
    clicks a name could wait up to HOLD_MS (5 s), because each new click stands the follow-up aside again.
  - Applying the name without its own `later` leaves the begun state's rows without the name, and nothing would send
    it after.
  - Un-nesting the timers (a MessageChannel per piece) trims the clamp but keeps the restart. Step 1 decides whether
    the clamp still matters after the fix; if so, that is a separate task.
- Track rules: none touched. Rows added 0, removed 0.

## Step 1: confirm before changing (builder, about 10 min)
- Run one dev build in the tree:
  `node trainworld/tools/edit_bench.mjs --save nyc --runs 3 --only station --steps`, through `bench_hold.ps1`. Dev, so
  the state's `timing` comes through (clockPost.ts:503).
- In each `station N` record, read `stateTiming.fromApply`: the time from the apply to the state that went begun.
  - Restart confirmed: `fromApply` is tens to hundreds of ms on the slow samples, about where the stationName `post`
    lands in that sample's events, and near 0 on the fast one.
  - If `fromApply` is small on the slow samples, stop: report `stateMs`, `netIn`, `takeMs`, `setNetMs` and `long` for
    each sample, and build nothing.

## Changes (step 2)
- **app/src/workers/clockFollowUpOrder.ts**
  - `GoesAheadEnv` gets `begun: boolean`, true when the follow-up's state has begun.
  - `goesAheadRule`'s stationName clause also needs `!env.begun`.
  - Edits are unchanged: they still go ahead of a begun state. That is what the pieces are for.
  - Its header comment says why a name never restarts a begun state.
- **app/src/workers/clockFollowUp.ts `goesAhead`:** passes `begun: !!f.job`.
- **checks/t5495-clock-msg-table.mjs**
  - `baseEnv` gets `begun: false`, so every existing assert keeps its expected result.
  - Two asserts are added: stationName with `begun: true` is false; an edit with `begun: true` is still true for a
    non-service op.
- **docs/architecture.md:276-278 (the station-sent-at-its-click paragraph):** "in the state its follow-up sends"
  becomes "in its follow-up's state if that has not begun, else in a name state right after it".

## Readers, from a search
- `goesAheadRule`: clockFollowUp.ts:195 (its one caller); checks/t5495-clock-msg-table.mjs:15, :29, :215-243.
- `goesAhead`: clock.worker.ts:433 (one caller).
- `f.job`, whose owner is clockFollowUp.ts: clockFollowUp.ts:68, :169, :174-181, :209, :279, :315; clock.worker.ts:474.
- The `stationName` message: page stationTool.ts:288 (post); worker clock.worker.ts:194 (`nameArrived`), :425
  (`nameOwed`), :977-985 (handler); clockFollowUpOrder.ts:62 (class "edit"), :119-121 (`holdCapped`), :148.
- One owner for "may this message restart a follow-up": `goesAheadRule`. Nothing else decides it.

## Deletes
- None. The stationName clause keeps its other conditions and gains one.

## What the player will see
Placing a station shows up faster on a big save, about as fast as on 0.4.7.4. When its name is looked up slowly, the
label can appear a few ms after the station is drawn, in the next state, instead of with it. No new text, control or
changelog-worthy change beyond speed. One changelog item if step 3 shows the gain: "Placing a station shows up faster."
(area: track).

## Not asked for
- None to build. An idea for her, not part of this: the station's name could be looked up during the hover (the hover
  already works one out, `hoverName`), so it is always in the click's own edit. That would also save the second, light
  state per station. Should I file it?

## Edit time and derived state
- **Edit time:** better. One begun state is no longer built twice. No new scan; `begun` is one field read.
  - The rest of a begun follow-up now runs in one block when a name comes. A click arriving in that window waits
    behind what is left of one state, where today it waited behind a whole second build.
- **Derived state:** none. `begun` is read from `f.job` at the moment of asking, never kept.

## Production files
- `app/src/workers/clockFollowUpOrder.ts#GoesAheadEnv#goesAheadRule`
- `app/src/workers/clockFollowUp.ts#goesAhead`
- `checks/t5495-clock-msg-table.mjs#*` (asserts only; no expected result changes)
- `docs/architecture.md`

## Done command and tests
- `node trainworld/checks/t5495-clock-msg-table.mjs`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- **Stop rule (step 3, the builder on the tree's `--dist` build):** one `edit_bench --save nyc --runs 3 --only station`
  through `bench_hold.ps1`, then the same command on live's dist `artifacts/trainworld/perfbench/dist/v0474-bench` with
  `--compare <the tree's run id>` in the same hold session (plan check 4b: no fixed ms from an earlier run).
  - Done when the tree's station built is within 20% of live 0.4.7.4's figure from that same session. Report master's
    figure from the same session beside both, so a busier machine shows as all moving.
  - Otherwise report the `--steps` split; the rest is a separate task (the nested-timer clamp, or something step 1 found).
- No new unit test: the t5495 asserts cover the rule.
- Fixture: none needed beyond the bench's NYC save. The station tool's real path (`act.placeStation`) is the reproduction.
- Budget row: "Edit speed" (typecheck, one game run, one edit_bench on NYC with the new build), plus step 1's dev run.

## Goals
No goal is made less true. No refusal, rollback or undo is added. This serves P2 (edit speed).

## Same cause as the siblings?
- **T-6804 (undo, +50%) and T-6807 (group panel drop end stop, 3.3x):** they send no name, so the restart is not theirs.
- They do share the longer, more cut-up follow-up (settle pieces, rows pieces, nested-timer clamp). If their planners
  find piece count or clamping in their splits, an un-nested piece scheduler in `schedulePiece` would serve all three.
  That would be one task; this plan doesn't take it.
- Bench-only note: on 127.0.0.1 master's page checks every state taken (`invariantsOn`, clockClient.ts:994,
  `stateViolations`), and live has no such check. That is a few ms per state in master's bench figures that players
  never pay.

## Estimate and builder
- Similar finished work: T-6783 (worker message plumbing, 64+/93-) took 21 min, launch to landing; T-6764 (station
  hover, 106+/42-) took 35 min.
- This one is about 20 lines plus asserts: **about 30 min of work, plus step 1 and step 3's bench runs (about 10 min
  each), so about 50 min.**
- Builder: Claude Sonnet. The brief settles every call and success is a number. This isn't track work, so it doesn't
  need Neon. Move to Opus if step 1 does not confirm the restart.

VERDICT: simplest (the fix). The cause is from reading and is confirmed by step 1 before anything changes; if it isn't, the plan stops at step 1's split.
