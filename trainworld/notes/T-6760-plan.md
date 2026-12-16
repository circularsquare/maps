# T-6760 plan: later clicks wait less behind reading rows (next landing of T-4442)

Read-only planner, 12-16, master 68063acf0 (T-6750 715204a89 in). Nothing built or run. Paths under `trainworld/`;
`sim/` means `sim/src/track/`. Figures: notes/b6750.md (Asia click run, master 9af68aa8, 2 runs, loaded machine: read
the shares, not the ms).

## What "rows: read" is, and where its time goes
- It is the first piece of an edit's state (app/src/workers/clockMain.ts `buildStateSteps`, :650 to the first seam
  at :714). T-6717 put that seam after `applyRunFactors`: the change lists `StateRows.begin` takes must reach the row
  log before an edit may come between, so everything before it is one task.
- In it, in order: `patchOutside`; `StateRows.begin` (stateRows.ts:328), whose take (:334-346, timed as `sTake`) is
  sim/wasm/snapshot.rs `take_changed_lines`: the kept money brought up (`kept_with(true)`), then a stamp of **every line
  the service noted** (touched.rs `stamped` -> `line_stamp`, :95-115: about 45 getters, the line's whole drawn rows
  `line_polylines_of`, a hash of every phase table, up to 276,000 floats on her Asia save), then the hand-over
  decoded; the edges (with `drawnLists`, `railLists`), nodes and lines read; `lineLists` (`sLineRails`: handed rows
  compared, rows built for lines in the log that were not handed, changed lines laid in local units); ends; sync.
- Measured, master after T-6750: the slow clicks waited 100, 217, 229 ms behind it (64-79% of the click). The full
  states: `sEdges` 140-161, of which `sTake` 129-146; `sLineRails` 43-55; the rest of the piece about 20-30. So **the
  take is about 60-65% of the piece, line rails about 20-25%**. T-6750 removed one of the two drawn-rows builds; the
  stamps of the noted lines are still all in this one task.
- A later click arrives about 300 ms after the one before (the bench fires them so). By then the worker has done the
  settle pieces and started the state; it lands in this piece and waits for all of it. Between pieces a queued edit
  goes first (clockFollowUp.ts `schedulePiece` :57-63; clock.worker.ts :431-433 `goesAhead` -> `standAside`).

## Simplest model and invariant
- **Invariant: rows: read stamps no line. Each noted line's stamp is worked out once per state, before the read, in
  slices a queued click can go between; the take uses them while nothing moved since (today's peek rule: the kept
  money's `gen` and the noted list unchanged), and stamps only what is left.**
- The stamps already have that rule: `peek_changed_lines` stores what it stamped (`stamps_peeked`) and the take reuses
  it when `kept.gen` and the noted list match (snapshot.rs:40-42). This landing lets that store be filled a line at a
  time and makes it the one store the peek, the slices and the take share. What a stamp covers, and what the take
  lists and hands over, do not change.
- An edit between slices moves `gen` and the noted list, so the store is dropped and the next state starts it again:
  the click waited one slice, and nothing stale can be taken.
- **Why nothing simpler works:**
  - Cutting the read itself (a seam inside `begin`): T-6717 could not; the taken change lists would be lost.
  - One peek in a piece of its own: the same 130-146 ms in one task.
  - Holding the state while clicks keep coming (rows once per batch): the worker can't know a click is coming without
    a wait it would have to guess, and every single click's map would wait for it.
  - A cheaper stamp (what the drawn rows are made from, not the rows; no phase hash): changes what "equal stamps, equal
    rows" proves for every reader (kept drawn rows, phase tables), and the listed lines' rows are built anyway.
  - A change counter per line in the sim: every writer of a line's row would bump it (service, net, timing); rejected
    for the same reason in notes/T-4442-plan-next.md.
- Track rules: none touched.

## Step 0 (bench builder on the worker's tree, before any edit; benchmarks are a builder's, CLAUDE.md)
`bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save --only clickrun --steps"`
on the tree's own Vite at master (state timings travel only in DEV builds). **Stop, no build, if** no later click has
`rows: read` as its largest `behind` lap, or the full states' `sTake` is less than the rest of the read's fields
together (`sEdges` minus `sTake`, `sNodes`, `sLines`, `sLineRails`, `sEnds`, `sSync`): then the take is not the wait,
and the plan goes to the line rails (below).

## Changes
1. **sim/wasm/touched.rs**: a small `Ahead` store beside the stamps: the kept `gen` and noted list it is for, how many
   of them are stamped, and what `stamped` returns today (the listed lines, the stamps for `keep_stamps`) plus the packed
   drawn rows of each listed live line. `stamped` becomes "stamp the next noted lines into an `Ahead`"; the every-line
   path (a load, a repricing) stays as it is and keeps no rows. `line_stamp` counts each stamp in tests
   (`crate::track::scans::count`).
2. **sim/wasm.rs `TrackApi`**: `stamps_peeked` is replaced by `ahead: Option<Ahead>`.
3. **sim/wasm/snapshot.rs**: new wasm `stamp_ahead() -> u8`: 0 when nothing is left (no noted line, every line noted,
   repriced, stamps off); else brings the kept money up (`kept_now`) and, if the store is not for the current `gen`
   and noted list, starts a new one and returns 1 (that call is the kept refresh alone); otherwise stamps one more noted
   line and returns 2. `peek_changed_lines` finishes the store and answers its list. `take_changed_lines` finishes the
   store (or starts one when it doesn't match), takes it, sets `stamped_rows` from it and keeps the stamps.
   `stamped_kept` loses its rows argument. A take after a peek now hands rows too.
4. **app/src/workers/clockMain.ts `buildStateSteps`**: when `pieces && !rowsOnly`, before `ROWS_PIECES[0]`: call
   `stamp_ahead` while it returns non-zero, yielding after each slice of `STEP_SLICE_MS` of work (piece name
   "rows: stamps", added to `ROWS_PIECES`). Timings: `sAhead` (all slices), `sKeptAhead` (the call that returned 1),
   `nAhead` (calls that returned 2). `rowsOnly` and the unpieced path (`buildState`, a forced follow-up's run) work
   as now: the take stamps what is left. `lineLists`: also `nHanded` (handed rows used) and `nBuilt` (`missing.length`).
5. **app/src/workers/clockDemand.ts**: export `STEP_SLICE_MS` (the 8 ms slice against the 4 ms timer clamp, T-3655),
   no second copy.
6. **tools/edit_bench.mjs** (click run `--steps` states line, :946): add `sAhead`, `sKeptAhead`, `nAhead`, `nHanded`,
   `nBuilt`.
7. **docs/architecture.md** (the T-4113/T-4299 sentence on the peek's stamps): the noted lines are stamped ahead of the
   read in slices; the take uses them while nothing moved.

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `stamps_peeked` (goes) | sim/wasm.rs:59-61, :394; sim/wasm/snapshot.rs:40-42, :67 | wasm.rs `TrackApi` |
| `stamped`, `stamped_kept` | touched.rs:158-184; snapshot.rs:42, :65, :71-76 (the only callers) | touched.rs |
| `keep_stamps`, `stamps`, `stamps_off` | touched.rs:174, :186-193, :239-244; wasm.rs:56, :58 | touched.rs |
| `stamped_rows`, `take_stamped_rows` | wasm.rs:57, :392; snapshot.rs:44, :49-51; stateRows.ts:336; changed_tests.rs:7-30; stop_pass_tests.rs:374-381 | snapshot.rs |
| `take_changed_lines` callers | stateRows.ts:335; checks/incremental-state-rows.mjs:305 (stub); kept_tests.rs:110; t4116_tests.rs:74, :79; t5466_tests.rs:33; tests/answer_tests.rs:319, :324; stop_pass_tests.rs:376; changed_tests.rs (30); sim/src/bin/edit_fuzz.rs:480, :609, :667 | snapshot.rs |
| `peek_changed_lines` callers | clockMain.ts:559 (`keptLineRails`); clockPatchLines.ts:59; stateRowsPhases.ts:66, :90; checks/incremental-state-rows.mjs:307; clockPatchLines.test.ts:88, :181, :338 (fakes) | snapshot.rs |
| kept limits a stamp reads | kept.rs:961-973 (`take_limits`/`put_limits`, per `gen`) | kept.rs |
| `ROWS_PIECES`, the rows pieces | clockMain.ts:650, :714, :721, :755, :916 | clockMain.ts |
| `buildStateSteps` | clockMain.ts:633 (`buildState`, unpieced), :640, :931 (`stateSteps`) | clockMain.ts |
| `lineLists` | clockMain.ts:521-555, :685 | clockMain.ts |
| `STEP_SLICE_MS` | clockDemand.ts:43, :71, :100 | clockDemand.ts |
| states line fields | tools/edit_bench.mjs:946 | edit_bench.mjs |

## Deletes
- `TrackApi::stamps_peeked` and its tuple (the store replaces it, same validity rule).
- `stamped`'s `packed` and `stamped_kept`'s `rows` arguments: the noted path always keeps the listed lines' rows.
- The rule "a take that reuses the peek's stamps hands no rows".

## What the player will see
On a big save, placing stations quickly one after another along running track: a later click waits less for the
work of the click before it, by the take's share of a 100-229 ms wait on her Asia save. A single click's map can come
a few ms later (a 4 ms timer wait per 8 ms slice of stamps). Maps, lines and figures are exactly as before. No new
text. Changelog: none new; the later-clicks item (c699) covers it, with `--note` naming this landing.

## Not asked for
- None.

## Edit time
Moves the noted lines' stamps out of the read; adds no stamp. Per slice call: `kept_now` (returns at once when nothing
is named), the noted list peeked and compared (edit-sized; never the every-line list, which is skipped), the track
limits reused per `gen` (no extra network pass). No scan inside a loop over stops, pairs or lines; no cache skipped;
no whole-save work per edit or preview. A state dropped by a click drops its slices, as today's read work after it.

## Derived state
None new. The ahead store replaces `stamps_peeked`: derived from the model, owned by `TrackApi` (touched.rs and
snapshot.rs), checked against `kept.gen` and the noted list before every use, as now.

## Production files
- trainworld/sim/src/track/wasm/touched.rs#line_stamp#stamped#Ahead
- trainworld/sim/src/track/wasm/snapshot.rs#take_changed_lines#peek_changed_lines#stamped_kept#stamp_ahead
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/app/src/workers/clockMain.ts#buildStateSteps#lineLists#ROWS_PIECES
- trainworld/app/src/workers/clockDemand.ts#STEP_SLICE_MS
- trainworld/tools/edit_bench.mjs
- trainworld/docs/architecture.md

Tests: trainworld/sim/src/track/wasm/changed_tests.rs

## Done command, tests, stop rule
- Rust (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`), new tests in changed_tests.rs on
  `double_line()` with a second line laid over West and East with `set_line_with_trains` (as drawn_tests' t5113 lays
  one), so a station on the shared piece notes two lines; twin worlds, one stamped ahead, one not:
  - stamped ahead to 0, the take lists the same lines and hands the same rows as the twin (each equal to
    `line_polylines_of`, `check_stamped_rows`' shape), and the stamp count shows the take stamped no line;
  - one line stamped ahead, then a second station: the take equals the twin's after both stations, and restamped every
    noted line (the store was dropped);
  - a peek after a partial store answers what the twin's peek answers, and the take after it hands rows.
  Every existing changed_tests.rs and stop_pass_tests.rs test passes unchanged.
- `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- Game run ("Edit speed" row): `node trainworld/checks/play.mjs` on the tree's Vite, real NYC save with `?patch=check`
  and `twPatchChecks(true)`: four stations 300 ms apart along running edge 130, then a stop removed and undone. All
  placed and named; no `T-4442 check`, `T-4291 check`, `T-1540 check` or `T-4214 check` error; no page error.
- **Stop rule, the edit_bench run on the new build**: Step 0's command, tree then master back to back in one builder
  session (the master side from a master tree, as T-6750's pair). Met when (a) the largest `rows: read` or
  `rows: stamps` lap behind any tree later click is smaller than the largest `rows: read` lap behind any master later
  click; (b) the tree's `sTake` on the click run's full states is below master's; (c) every click ok, same tries,
  `noPatch` 0 on both. If (b) holds and (a) not, report the slice laps and `sKeptAhead` and stop. Report later-click
  confirm median and p90 and both states lines.

## After this, by the new fields (each its own landing, filed from the report)
- `nBuilt` large: `lineLists` builds rows only for lines a take listed (a line whose stamp did not move has the same
  drawn rows), with handed rows kept until `lineLists` takes them.
- `sLineRails` large with `nBuilt` small: changed lines laid local a slice at a time after the seam (`lineRailsDrawn`
  is keyed by buffer, so a dropped state lays them next time).
- A `rows: stamps` slice large: one long line's stamp is the wait; the stamp's own cost (notes/T-6750-plan.md, the
  two-part stamp).

## Estimate and builder
- Similar: T-6750 (58/14 lines, same files, Astra, 26.7 worker minutes plus a resume, about 75 wall), T-6717 (62/18,
  13.3), T-6675b (62/48, 3.5); an Asia run about 5-6 minutes, a pair about 40 with the master tree.
- This: about 60 lines of Rust, 25 of TS, 60 of tests: **about 45 minutes** for the worker (WASM build and game run
  included), plus step 0 and the pair by a Sonnet bench builder, **about 50**. One landing.
- **Builder: Astra** (the sim/wasm interface and app/, as T-6750 in the same files).

The goal (well under 100 ms) likely also needs the line rails landing above; this one is the take's share.

VERDICT: simplest
