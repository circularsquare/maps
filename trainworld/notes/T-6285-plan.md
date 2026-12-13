**Check findings taken (orchestrator 4, from notes/T-6285-check.md, Neon, PASS WITH FIXES):** (1) `runs_built` is false for an empty path, so an unrouted line never reads as built. (2) The update-retry test saves the mended network and reloads it with `set_load_older_update(true)` (as `older_placer_save()` does), asserts `load_retries() == [0]`, then calls `retry_legacy(0)`; as first written it was a no-op. (3) `one_way_old_rings` gets the same built-before guard, so old rings re-routed at load keep the invariant. No overlap by function with t6336b (it changes only `mend_old_cycles` and `mend_cycles`); both touch mend_tests.rs and D6's row.

# T-6285 plan: old saves' lines turn back at the last built track

Written 12-13 against master bed8cdad0, read only. Paths are under `trainworld/sim/src/track/` unless they start with
`app/`, `docs/` or `notes/`. Nothing here was run.

## What happens now
- A 0.4 save loads with `cycle_lenient` (saves.rs `load`), then `mend_old_cycles` gives each line that ran under the old
  rule a 0.5 cycle (mend.rs `mend_one`). It tries the legacy sets from `legacy_trials` in order: none, then the far end,
  the first end, both. The first set the line closes under and `keeps_mend` accepts wins.
- The cycle search (net/cycle.rs `search`) treats planned track as existing track. That is right for a planned line
  (R56 previews it) and for the player's own edits.
- Shape of the report: line A-B on built double track, B's platform at the built end, B-C planned. B is a turn end
  (T-3541, validate.rs `turn_end`), but double track has no same-track reversal there (compile.rs: turns at a bare end
  or station need a two-way track). So with no legacy set, the proposer lays its turnback beyond B on the planned piece
  (built like its host, so planned), or the train runs on to C's planned end. `keeps_mend` checks only that the line
  closes, so the first trial wins. The line's path now holds planned track. It stops running (`line_constructed`,
  R56) and shows turning at C.
- The same trial order runs again on each new update (`retry_legacy`, D6), and the load's repairs
  (`reroute_against_ways`, `stop_every_pass`, then `write_cycle_runs`) re-route lines through the same search. Their
  check (`undo_worse`) asks only "more broken, or pins moved". Both can move a running line onto planned track the same way.

## Simplest model and invariant
- **Invariant (I-built):** an automatic re-route at load or on the update retry never moves a line whose runs were all
  on built track onto planned track. This is the precedence rule ("existing rails/routes staying put" before "cheapest
  automatic choice") applied to the one place that judges automatic re-routes of old lines.
- **Model:** nothing new is stored. The fact is already stored: the saved path and return, and each piece's built
  flag. The three judges (`keeps_mend`, the loop branch of `mend_one`, `undo_worse`) compare "runs on built track"
  before and after, through one helper. With the first trial refused, the legacy trial at B wins (a v0.4 turn there
  costs nothing on top of the stand, so the search takes it over any run-on). That is D6 as written.
- **Why nothing simpler works:**
  - Barring planned track in the search breaks planned lines. A line over planned track between two stops must stay
    planned, not broken (R56, `a_partly_built_line_waits_for_construct_and_runs_once_whole`).
  - Carrying a "built only" flag into the search for mended lines needs a field on `CycleInput`/`LineData`. It must be
    threaded through `lay_line`, `existing_cycle`, `write_cycle_runs` and `on_track_with`, which each rebuild their
    input. That is a wider change for the same result.
  - Putting the legacy sets first would make every old line v0.4-turn, even where a crossover fits.
  - `turn_end` already says B is a turn end. The missing piece is the reversal move on double track, and adding one
    is v0.4 turning everywhere.
  - Using `line_constructed` as the "before" test misses old saves with no stored return (T-6332). Its
    `back_built` is false there, so those lines would skip the check.

## Changes (one landing)
- **net/paths.rs, new `Network::runs_built(path, back)`:** every entry of a path and of an optional return is
  `entry_built`. Doc line: "a line's runs are on built track only". `line_constructed` and `back_built` keep their own
  stricter test (stations, platforms, a stored return). That answers a different question: whether the line can carry trains.
- **wasm/mend.rs**
  - `keeps_mend` gains `was_built: bool` and also requires `!was_built || runs_built(now)`.
  - `mend_one` reads `was_built` once from the line as loaded, before any trial, and passes it to both
    `keeps_mend` calls. Its loop branch (`trials` None: `write_cycle_runs`, then `check_line`) adds the same condition.
  - `retry_legacy` reads `was_built` before its loop and passes it.
  - `undo_worse`: `worse` also holds when the saved data's runs were built (`d.path`, `d.back`) and the line's runs now
    are not.
- **wasm/mend_tests.rs**
  - Callers of `keeps_mend` pass the value read before the edit: `t6299_old_save_end_without_room_runs`, `rolled_back_save`.
  - New fixture `old_save_planned_beyond()`: copy `old_save()`'s steps (`double_at`, `old_line`, auto crossovers off
    while laying). The double ends at E's platform end. It is constructed, and then a double is drawn on from that end
    for about 2 km and left planned. The report's shape: A-B built, B-C planned.
  - New test `t6285_old_line_turns_back_at_its_last_built_end`. Load the fixture's bytes at `OLD_CYCLES` with
    the older update set (as `t6353_stopped_line_retried_once_per_update` does). It must show: line 0 is mended and not
    broken; `line_constructed(0)`; no entry of its path or return lies on the planned pieces; those pieces are still
    planned, with no crossover laid on them. Then `retry_legacy(0)` must leave the same: on built track, and nothing
    laid on the planned pieces.
- **docs/track-rules.md** D6 row: code column adds `wasm/mend.rs` `keeps_mend`, `undo_worse`, `net/paths.rs`
  `runs_built`. Test column adds the new test. The sentence is unchanged unless Anita OKs the wording below.
- **Changelog** (`tools/changelog.py add`, area track, `--fix`, `--note "fixes T-6285"`): "Old saves: a line whose track
  past its last station is only planned keeps running and turns back at that station".

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `keeps_mend` (signature changes) | wasm/mend.rs:158 | mend.rs:177 (`mend_one` accept), mend.rs:203 (`mend_one` rollback), mend.rs:279 (`retry_legacy`); mend_tests.rs:55, mend_tests.rs:108 |
| `mend_one` | wasm/mend.rs:170 | mend.rs:152 (`mend_cycles`) |
| `retry_legacy` | wasm/mend.rs:268 | app/src/workers/clockEdits.ts:471 (op from app/src/game/legacyRetry.ts:21); load_timing_tests.rs:50; mend_tests.rs:129, :158, :188 |
| `undo_worse` / `LineWas` | wasm/mend.rs:228 / :52 | saves.rs:234; `lines_before_repairs` mend.rs:221, called at saves.rs:216 |
| `try_turns` (unchanged; runs the acceptor) | wasm/turns.rs:475 | mend.rs:180, :203, :279; mend_tests.rs:108 |
| `entry_built` (read only) | compile.rs:289 | used by paths.rs:136, :209 today |
| `runs_built` (new) | net/paths.rs | the four places above only |

## Deletes
- None. Nothing is replaced. The checks gain one condition each.

## What the player will see
Opening a 0.4 save: a line whose track past its last station is only planned keeps running, turning back at that
station. Where a crossover fits on built track, the load lays it there as today. Where none fits, the train uses v0.4
turning at that station, and the alert that already lists such lines includes it. Before this fix the load moved the
turn onto the planned track, and the line stopped, showing as planned and turning at the far end. Once the player constructs the
planned track, the next game update's retry may lay a crossover there (D6, unchanged). No control, panel or new text.

## Edit time
None added to edits or previews. `runs_built` is one pass over a line's path and return. It runs once before and once
per trial for each mended line at load, once per legacy retry (once per update per line), and once per changed line in
the load's repairs. There is no whole-world scan, and no loop over stops, pairs or lines beyond the ones that already run.

## Derived state
None. Built flags and the saved runs are already stored; nothing new is kept in sync.

## Production files
- trainworld/sim/src/track/net/paths.rs#runs_built
- trainworld/sim/src/track/wasm/mend.rs#keeps_mend#mend_one#retry_legacy#undo_worse
- trainworld/sim/src/track/wasm/mend_tests.rs#t6299_old_save_end_without_room_runs#rolled_back_save#old_save_planned_beyond#t6285_old_line_turns_back_at_its_last_built_end
- trainworld/docs/track-rules.md (D6 row)

## Run order, done command, stop rules
1. **Red run, about 10 min, no production code.** Add the fixture and the test. Run
   `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6285_old_line_turns_back_at_its_last_built_end`.
   It must fail on master on the planned-track assertion. Print which: a crossover laid on the planned piece, or a
   run-on to the planned end.
   - **Stop rule:** if it passes on master, try one variant (E's platform ending exactly at the built end, if the
     first left room). If that passes too, stop and report: the shape needs the player's save
     (Discord 1581209920160661577; none is in `artifacts/trainworld/feedback/discord/bug-reports/`).
2. The fix. Done when all of these pass:
   - the new test;
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (all of `mend_tests`, including
     `t5414_old_save_mends_failing_only`, `t6299_mend_rollback_keeps_the_turnback`, `t6353_...`, `t6332_...`);
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6299_old_save_end_without_room_runs --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save --ignored --nocapture`
     (the shared fetched copy of the Korea save in docs/test-scenes.md "Her saves"; `--save` refuses Downloads). Its line 24 tph figures and its "two legacy ends"
     line are master's figures in that same test. A change there is reported, never re-pinned
     (her 12-10: stop at the first unexpected failure).
   - `node trainworld/checks/gates.mjs --change fix`.
- No app change, so no typecheck or WASM build. Budget row "Trip figures, sim", without `--full`. The orchestrator's
  NYC figure diff at landing shows whether the real save is touched.

## Bus report (Discord 1581071450419499009), read from notes and code only
Buses over an unbuilt busway bridge belong to the same family: a running line uses planned infrastructure. The code is
different:
- the app's bus router adds every busway, built or planned, to the road graph (app/src/map/buswayLines.ts `buswaysOf`,
  notes/T-3378.md stage 4);
- a bus line's run status is its own Construct flag (`line_constructed`, bus branch: `r.built`), which never looks at
  the busways its route crosses;
- `Pace` counts only constructed busways, so the bus crosses the planned bridge at road pace.

That is a separate task and landing. Which behaviour players get is Anita's call (below).

## Estimate and builder
- Similar: T-6332 (old line without a return mended: one acceptor change and a test, +50/-17) took 20 min of Astra
  inside about 90 min launch to landing. T-6353 (retry once per update, +70/-54) took about 40 min launch to landing.
- This plan: about 60 lines. **About 55 min**: 10 for the red run, 45 for the fix, tests and the Korea run.
- Builder: Astra (codex_agent.py).

VERDICT: simplest
