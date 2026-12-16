# T-4442 next stage: no later click waits behind the whole rows read or demand's snapshot

Plan for T-4442's next landing; filed under T-4442. Read-only planner p4442, 12-16, master 3ef403abd (T-6713 in,
dd055303c). Nothing built or run. Paths under `trainworld/app/src/workers/` unless they say otherwise. Figures: the
T-6713 pair (notes/T-6713.md, last section), Asia clickrun, tree then master, one run each, 4-core hold.

## What a later click waits behind now, from the code
Per later click (2-4), tree that landed: queued 235 / 3 / 74, behind `rows` 231, `settle` 3, `demand's snapshot` 71;
confirm 274 / 256 / 173. Master in the same session: `rows` 282 on click 2, `settle: timing` 190 on click 4.
- **`rows`** is one task: `clockMain.ts stateSteps` sets `cs.piece = "rows"` and runs `buildState()` whole, then
  `complexOfNodes` and the buildings' corners, before its first yield to the network pieces. `buildState` is the rows
  read (`stateRows.begin`: the model's touched records, changed lines with their stamps and the kept money compared
  whole, `take_changed_lines`; then edges, nodes, lines) and then a run of whole-save reads (profile meta and run
  tables, each period slot's markers, flat loads and full track, the guards, crossings, costs, phase tables, links,
  buildings, keeps). The clicks are 300 ms apart (edit_bench `fireClicks`); click 1's settle pieces end about when
  click 2 is pressed, so click 2 lands inside this block. T-6713 made a piece not *start* while an edit is queued
  (`clockFollowUp.ts schedulePiece`); one already running cannot be stopped (a worker's JS is not interruptible).
- **`demand's snapshot`** is a 500 ms timer (`clockDemand.ts scheduleSnapshot`) armed by a follow-up's end (`rest`)
  or its owed settle (`settleOwed`). It ignores edits since: in the T-6713 pair it was armed about 400 ms into the run
  and fired as click 4 came, in the middle of click 3's follow-up. A snapshot built mid-run is stale one click later.
- Unknown from here: how `rows`' 231 ms splits between the read and the whole-save reads. The last split on record
  (12-06, a walk read: `sEdges` 241, `sNodes` 180, the rest about 100) is not today's. This landing measures it.

## Simplest model and invariant
- **Invariant: work the worker does outside an edit's own apply either runs in pieces a queued edit can go between,
  or waits until the worker is quiet.** The rows join the first kind (as the network already is, T-3803): cut at
  seams after their read, never inside it. Demand's snapshot joins the second (as the crash copy and autosave already
  are, T-4457): it goes only once `quiet` holds for its own 0.5 s.
- Stored once: `clockPanic.ts quiet` stays the one owner of "no click is about to wait for whole-save work" and takes
  the stretch as an argument; `cs.editsQueued` joins it (an edit received but not begun is about to run, the test
  T-6713 put in `schedulePiece`). Nothing new is kept: no flag, no second list.
- **Why nothing simpler works:**
  - Holding a click's state until the clicks stop: every single station's line and panels would show that much later
    (0.3 s or more, the click gap). A trade for her; under "Not asked for".
  - Cutting inside the read: `begin` takes the model's change lists (touched records, changed lines, flags, tracks).
    A cut between the take and the rows needs those lists held across an edit, and four readers of "changed since the
    last take" (`keptLineRails`, `StatePhases.phases` and `tablesNow`, `clockPatchLines.movedPaths`) taught to see the
    held ones too: a second copy to keep in sync. Only if this landing's pair shows the read is the wait.
  - Stopping a running piece: only through a flag shared with the page (SharedArrayBuffer), which needs cross-origin
    isolation headers on the published site: a release change, and Rust loops would poll it.
  - A cheaper or longer-debounced snapshot: still a block wherever it falls in a run. Moving it off this worker: it
    reads the track model, which lives here.
- Track rules: none touched. 0 rows added, 0 removed.

## Changes
1. **clockMain.ts `buildState`**: becomes a generator `buildStateSteps(rowsOnly)` that yields at three seams, naming
   each part in `cs.piece` before it (`ROWS_PIECES`, beside `NET_PIECES`, i18n-ignore: diagnostics): "rows: read"
   (bind, `patchOutside`, `begin`, edges, nodes, lines and everything set from them, through `applyRunFactors`: the read
   and its side effects stay one task), "rows: tables" (`profile_meta`, `tablesForRuns`), "rows: marks and track"
   (markers, flat loads, guards, crossings, full track, costs), "rows: rest" (phase tables, the move plan, the state
   object's own reads). It yields only when told it may (`rowsCanGo()`, the network pieces' own test, read before the
   rows). `buildState(rowsOnly)` stays, running it whole (`sendRows`). New `cs.timing.sTake` from `StateRows.work`.
2. **clockMain.ts `stateSteps`**: `yield*` the rows pieces when `pieces`; `cs.piece = "rows"` goes; `complexOfNodes`
   and the buildings' corners stay in the last rows piece. A state dropped between pieces (an edit went ahead,
   `standAside`/`later`) is begun again after it, as for the network pieces. Safe: the read finished, the phase tables
   a read found changed wait in `StatePhases.pending`, and the drawn rails' read number moved with the read.
3. **stateRows.ts `begin`**: times `take_changed_lines` into `work.takeMs` (diagnostics; the read is unchanged).
4. **clockPanic.ts `quiet`**: `quiet(ms = QUIET_MS)`, plus `cs.editsQueued === 0`. Doc comment says both callers.
5. **clockDemand.ts `scheduleSnapshot`**: the timer's body sends only if `quiet(SNAPSHOT_DEBOUNCE_MS)`; otherwise it
   sets the timer again for `SNAPSHOT_DEBOUNCE_MS` (the reasons already asked are kept). No cap: the debounce could
   already be put off by any run of snapshot-asking edits; this adds edits that ask none and a waiting follow-up.
6. **tools/edit_bench.mjs** (click run, `--steps`): one more line per click run, each state that arrived during it with
   its timings `state`, `sTake`, `sEdges`, `sNodes`, `sLines`, `sSync`, `sSamples`, `sMarks`, `sFull`, `sCosts`,
   `sPhases`, `sBld`, `cxOf`, `bldLL` (the trips line beside it is the pattern). This picks the next landing.
7. **docs/architecture.md**: the "A full state is built a piece a task" sentence: the rows in four pieces after their
   read; the snapshot sentence: it goes once the worker is quiet (0.5 s with no edit, nothing waiting).

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `buildState`, `stateSteps` | clockMain.ts:618 (def), :848 (`sendRows`, whole), :874 (`sendState`, whole), :886-892; clockFollowUp.ts:97 (`followSteps`) | clockMain.ts |
| `cs.piece` (the lap's name) | clockMain.ts:890, :947; clockFollowUp.ts:109, :112, :115, :179 (`pump`'s lap) | clockFollowUp.ts `pump` |
| laps a click waited behind | clockState.ts:197-226 (`pushLap`, `lapped`, `waitedFor`); clock.worker.ts:679; tools/edit_bench.mjs:420, :449 | clockState.ts |
| an edit between pieces | clockFollowUp.ts:57-64 (`schedulePiece`), :173-190 (`pump`), :206-215 (`standAside`, `rowsOwed`); clock.worker.ts:428-437 | clockFollowUp.ts |
| the read's takes (kept in one piece) | stateRows.ts:325-335 (`begin`), :532 (`nodes`); peekers clockMain.ts:545, clockPatchLines.ts:27, :59, stateRowsPhases.ts:66, :90 | stateRows.ts `begin` |
| phase tables across a dropped state | stateRowsPhases.ts:47-50 (`noteLines`), :63-75 (`phases`), :89-97 (`tablesNow`) | StatePhases |
| set in the read piece | clockMain.ts:535 (`lineRailsRead`), :653, :661-678 (first stops, countries, `termEnds`, fare ref, day shift, holidays, run factors) | clockMain.ts |
| `scheduleSnapshot`, `snapTimer`, `takeSnapWhy` | clockDemand.ts:32, :972-983; clock.worker.ts:634, :812; clockFollowUp.ts:142; clockGround.ts:449; clockMain.ts:824-826 | clockDemand.ts |
| `quiet`, `QUIET_MS` | clockPanic.ts:90, :128-134; clock.worker.ts:515 (autosave); clockInvariants.ts:83 | clockPanic.ts |
| `saves.editAt` | slots.ts:153, :158, :164 (`markEdited`); clock.worker.ts:626, :762 | slots.ts |
| `cs.editsQueued`, `SNAPSHOT_DEBOUNCE_MS` | clock.worker.ts:206, :209; clockFollowUp.ts:61; clockState.ts:24; clockDemand.ts:26, :976 | clock.worker.ts `enqueue`; clockState.ts |
| a state's timings in the bench | tools/edit_bench.mjs:157, :295, :941 | edit_bench.mjs |
| docs | docs/architecture.md:138-140, :548-549 | architecture.md |

## Deletes
- `cs.piece = "rows"` in `stateSteps` (the one-block lap name).

## What the player will see
On a big save, placing stations quickly along running track: a later click no longer waits for the whole page update
of the click before it, only for the part being worked on when it came, and never for demand's update. Trips for a
quick run of clicks start calculating 0.5 s after the last click, not partway through and again after; a single
edit's trips start when they do now. Each state takes up to three more short hops (at most about 4 ms each), so a
line's update after a click can come that much later. No new text. Changelog: none new; c699 covers it, with a
`--note` naming this landing.

## Not asked for
- Idea: should a station click's lines and panels wait until you stop clicking (about 0.3 s), so a quick run of
  clicks never waits behind them? Each single station's line update would show about 0.3 s later. Not built.

## Edit time
No scan added and no cache skipped. The rows do the same work, in pieces. The snapshot is built no more often (once
after a run instead of once mid-run and again after). A state dropped between pieces is begun again after the edit,
which also happens today (a click that waited out the whole rows still dropped them, `later`).

## Derived state
None. `cs.timing.sTake` is diagnostics.

## Production files
- trainworld/app/src/workers/clockMain.ts#buildState#buildStateSteps#stateSteps#ROWS_PIECES
- trainworld/app/src/workers/stateRows.ts#begin#work
- trainworld/app/src/workers/clockPanic.ts#quiet
- trainworld/app/src/workers/clockDemand.ts#scheduleSnapshot
- trainworld/tools/edit_bench.mjs
- trainworld/docs/architecture.md

## Done command, tests, stop rule
- Worker: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`. No unit test: the
  order of tasks shows only in a page, and the read itself is unchanged. No Rust, no WASM build.
- One game run, `node trainworld/checks/play.mjs` on the tree's Vite, real NYC save, `twPatchChecks(true)` as T-6713
  did: four stations fired along running edge 130 with pointer moved and pressed together, 300 ms apart, then four
  60 ms apart: all placed and named; undo of the four back to the line as before; no "T-4291 check", "T-1540 check",
  "T-4299 check" or "T-4214 check" console error (the first two compare the rows read with a whole read) and no page
  error.
- Stop rule, bench builder (Sonnet, `bench_hold.ps1 -Cores 4`), tree then master (5195) back to back in one session:
  `edit_bench.mjs --save C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save
  --only clickrun --steps`. Met when (a) no tree later click lists `demand's snapshot` in `behind`; (b) the largest
  `rows: ...` lap behind any tree later click is smaller than the largest `rows` lap behind any master later click;
  (c) every click ok on both sides with the same tries, `noPatch` 0 on both. If master lists no snapshot or no rows
  behind a later click, that half was not reached: say so, no rerun. Report per click post, queued, behind (each
  piece), apply, patch, confirm, both sides, and the new state-timings line from both: it names landing 2.
- Budget: "App logic" row (typecheck, one game run), plus this Asia pair.

## Estimate and builder
- Similar: T-6713 (41/14 lines, TS): Astra worker 9.7 minutes plus a resume, bench pair 33 minutes; T-6675b (62/48):
  worker 3.5, bench pair 51; T-6701: worker 2.4, pair 39.
- This: about 70 lines of TS over four worker files, the bench line and two doc sentences, no WASM: **about 30
  minutes** for Astra or a Sonnet builder (a pattern to copy in `networkSteps`, files known, the check is the pair),
  game run included, plus the pair by a Sonnet builder, **about 40 minutes**. About 70 minutes in all.

## Landing 2, chosen by the pair's state-timings line (plan it then; each about 60-90 minutes)
- `rows: read` biggest and `sTake` most of it: the line stamps (sim wasm/touched.rs `line_stamp` builds every noted
  line's drawn rows, `line_polylines_of`, to hash them; wasm/snapshot.rs `take_changed_lines` also compares every
  line's kept money whole, `kept_with(true)`). Simplest guess: stamp what the drawn rows are made from, not the rows.
  Rust, a planner pass of its own.
- `rows: read` biggest, `sEdges`/`sNodes`/`sLines` most of it: the cut inside the read, priced above (four readers).
- `rows: marks and track` biggest: the per-slot whole-map reads (`markers_in`, `flat_loads_in`, `full_track_in`, the
  guards, crossings) read again only when the model says they moved.
- `settle: timing` (190 ms behind master's click 4 in the T-6713 pair): a native profile on the trunk, stage 4's way
  (notes/T-4442/clickprobe.rs).
- Clicks 0.5 s or more apart can still meet the snapshot itself (71-190 ms on Asia): outside the goal's run; it would
  need building in pieces.

VERDICT: simplest
