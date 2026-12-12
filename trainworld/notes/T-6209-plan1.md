# T-6209 plan: an old save's load derives the network once

Written against master d4a102976, read only; nothing here was run. Paths are under `trainworld/sim/src/track/`.
Background: notes/T-6179.md "Stage 2" (her Asahikawa day-324 save: 37 s of "network derived" right after
"mending old lines", against 19 s for the load's first derive).

## Simplest model and invariant
- **Invariant: a load derives the whole network once, at its start. Every later load step changes lines or track
  through calls that record what they touched, and the derive after it reads only that.**
- Today the mend breaks this twice:
  - `mend_old_cycles` (wasm/mend.rs) ends with `reload_as_saved`, a whole `TrackWorld::reload`: `touch_all` and a
    derive of every piece, node and line, though each mended line was already laid through `sketch`, which derives
    what it touched (world/history.rs `sketch` -> `apply_and_derive_trial`).
  - Inside `reload_with` (world/load.rs) the derive after the return fill and the one after `settle_lines` call
    `touch_all` again, because `migrate_runs` (save/migrate_runs.rs) and `keep_backs` (perdir.rs) write
    `line_runs`/`line_back` directly with no touch. So a fill that changes one line derives everything a second time.
- The fix stores the touch where the change is made, instead of re-deriving everything to repair what wasn't recorded:
  1. `migrate_runs` and `keep_backs` record the lines they change (`touch.lines`, `touch.backs`, `paths_changed`),
     as `set_line` does (net/edit.rs:399-401, :501-503).
  2. The two later derives in `reload_with` derive `take_touch()` without `touch_all`.
  3. `reload_with` splits in two: `derive_all` (`touch_all`, `derive`, `faces_onto_pieces`, `home_saved`,
     `find_bundles`, clearing `loaded_crossovers`) and `settle_all(merge, load)` (everything from `owed = None` and
     `svc.note_all` on: migrate, keep_backs, the return fill, merge, old loops and passing, `settle_lines`, spreads,
     ends, service, departures, `retime`). `reload_with` calls both; nothing else changes for its callers.
  4. `reload_as_saved` touches the lines the mend judged (`m`: their broken flags change with the closed lenient
     window, so they must be judged again) and calls `settle_all(false, false)` instead of `reload`.
  5. The same fault, same block: saves.rs `load`'s line repairs (`reroute_against_ways`, `stop_every_pass`,
     `write_cycle_runs`, `undo_worse`, all through `set_line`) call `self.w.reload()` up to three times; each becomes
     `settle_all(false, false)`.
- **Why nothing simpler:** limiting the reload to "the mended lines" (the task's guess) would skip the strict return fill
  and `settle_lines` for lines the mend could not mend, which today's whole reload gives them once the lenient window
  closes (`settle_lines` skips its off-path reroute while `cycle_lenient`, load.rs:296). `settle_all` keeps that work
  for every line; only the whole-network derive goes. Moving the mend inside the first `reload_with` would remove the
  second settle too, but the mend needs `TrackApi` (`lay_line`) and runs after `drop_cross_pairs`, which needs derived
  ports: a much bigger move.
- **Left alone (not the same fault):** saves.rs `load`'s `allocate_unallocated` reload (only with water) and the
  `drop_keeps_except` reload (bus stops); `reslot`, `flip_right_hand`, world_data.rs:295. They change bus stops,
  train counts or water, not through `set_line`; each keeps `reload`.

## Step 1, a probe first (removed before the report)
- Time the parts of the post-mend reload on day-324 with temporary `eprintln!` (no new `progress::step` names: those
  show on the loading card): the first `touch_all` derive, the return-fill loop, the fill derive, the settle derive.
- Write the new test (below) and run it on the tree before any change.
- **Stop rule:** if the test fails before the change (a whole `reload` after a finished load changes something), or the
  two whole derives are under half of the 37 s step, stop and report the split and the failing lines.

## Changes
- **world/load.rs:** `reload_with` becomes `derive_all` + `settle_all(merge, load)` (new fns, same order). The derives
  after the fill and after `settle_lines` read `take_touch()` only.
- **perdir.rs `keep_backs`:** each line whose `line_back` or run 1 it clears or fills pushes `touch.backs` (and
  `touch.lines` with `paths_changed` where run 1 changes).
- **save/migrate_runs.rs `migrate_runs`:** each line whose `line_runs` or `line_back` it writes pushes `touch.lines`, and
  sets `paths_changed`.
- **wasm/mend.rs:** `reload_as_saved` takes the lines `m`, touches them, sets the rate flags as now, and calls
  `settle_all(false, false)`. `mend_old_cycles` passes `m`.
- **wasm/saves.rs `load`:** the three line-repair `self.w.reload()` calls become `self.w.settle_all(false, false)`.

## Readers, from a search
- `reload_with`: world/load.rs:18 (`loaded`), :24 (`reload`); wasm/saves.rs:173 (old two-way pins). Owner: load.rs.
- `reload()`: wasm/mend.rs:93 (changes); wasm/saves.rs:208, :219, :222 (change); :242, :250 (stay); world/load.rs:425,
  :755, :769, :791; wasm/world_data.rs:295; tests (tests.rs:124, :973-1052; save/tests.rs:2181; timing/tests.rs:379).
- `reload_as_saved`: wasm/mend.rs:78 only.
- `touch_all`: world/load.rs:36 (stays), :83, :96 (go); bundle_ways.rs:146; save/decode.rs:1397; save/frame.rs:19;
  wasm/copy.rs:159 (all stay).
- `keep_backs`: world/load.rs:52; runs_tests.rs:492; oneleg_tests.rs:1021. `migrate_runs`: world/load.rs:50;
  runs_tests.rs:430, :454, :488; wasm/mend_tests.rs:475. The tests read their return values, unchanged.
- `Network::touch` is owned by net/derive.rs (`take_touch` :25, `touch_all` :35).

## Deletes
- `touch_all` at world/load.rs:83 and :96.
- The whole-network derive after the mend and after the load's line repairs.

## What the player will see
Opening a save from before full cycles (her Asahikawa day-324 save) waits less at the step after "mending old lines".
On T-6179's figures that step took 37 of the load's 159 s; the guess is that most of it goes, about 20% off that
load's wait. A save that needs no mend loads as before, a little faster where its return fill changed a line. Same
lines mended, stopped and running; no new player text.

## Edit time
No change to edits. The load loses whole-network work; nothing new runs per stop, pair or line.

## Derived state
None new. `Touch` was already the record of what a derive must read; `keep_backs` and `migrate_runs` now feed it too.

## Tests
- **New, wasm/mend_tests.rs `t6209_load_ends_fully_derived`** (`#[ignore]`, real saves): for NYC and Tallinn as
  `t5531_real_saves_hold_invariants` finds them (`save_net`, :395, :428-432), and day-324 when present (path as
  load_timing_tests.rs:48): load through `TrackApi::load`, record each line's `line_data`, `line_broken` and
  `line_run_rows`, call `w.reload()`, and assert every one is unchanged. This is the invariant: what the load left is
  what a whole derive gives.
- Existing: `t6179_day324_loads_in_time` (run only; t6252 holds load_timing_tests.rs): its broken lines, passing
  stations and I1/I2/I5 breaks equal master's, and its seconds drop. Master's figure: run the same test on master in the
  same session (the orchestrator, if Astra's sandbox refuses the long run, T-6272).
- `t5531_real_saves_hold_invariants`, `runs_tests` (migrate/keep_backs), `oneleg_tests` stay green.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the change can move routes if it is wrong)
- `T6179_SECS=900 venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6209_load_ends_fully_derived -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change refactor`
- Budget: "Loading, memory": the orchestrator runs one NYC figure diff (expect no change) and one `perf_bench` NYC.

## Production files
- trainworld/sim/src/track/world/load.rs#reload_with#derive_all#settle_all
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#reload_as_saved
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/perdir.rs#keep_backs
- trainworld/sim/src/track/save/migrate_runs.rs#migrate_runs
- trainworld/sim/src/track/wasm/mend_tests.rs#t6209_load_ends_fully_derived

`--files "trainworld/sim/src/track/world/load.rs#reload_with#derive_all#settle_all,trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#reload_as_saved,trainworld/sim/src/track/wasm/saves.rs#load,trainworld/sim/src/track/perdir.rs#keep_backs,trainworld/sim/src/track/save/migrate_runs.rs#migrate_runs,trainworld/sim/src/track/wasm/mend_tests.rs#t6209_load_ends_fully_derived,trainworld/notes/T-6209.md"`

Overlap: none with t6252 (net/cycle.rs, net/propose.rs, load_timing_tests.rs, which this only runs) or t6261
(app/src/map/corridors.ts). T-6210 (the first derive) edits the same `reload_with`: it waits for this landing.

## Estimate and builder
- Similar: T-6179 (same load path, Opus) 132 min for a bigger batch change; Astra sim fixes T-6145 15 min, T-6270 a
  few minutes of build plus long tests. About 25 lines of production change plus one test.
- **60-75 min**, most of it two day-324 loads (about 3-5 min each) and the full suite. **Builder: Astra** (track
  load code). The day-324 and real-save runs may need the orchestrator (T-6272).

VERDICT: simplest
edit time ok
derived state: none (Touch already owns what a derive reads)
visible: an old save that needs a mend loads faster at the step after "mending old lines"; nothing else
gaps: the 37 s split is from T-6179's run (12-11) before T-6252/T-6253; step 1's probe re-measures and stops if the whole derives aren't most of it
