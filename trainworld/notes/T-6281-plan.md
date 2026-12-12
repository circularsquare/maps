# T-6281 plan: a load re-settles the weekends of count lines whose saved weekend rate runs more trains than they have

Written 12-12 against master 6b5affd51 (T-6088 plans 4 and 5 landed), read only; nothing was run. Sim paths are under
`trainworld/sim/src/track/`. Source: notes/T-6088-cousins.md, cousin D. The shared invariant of the four cousin
landings and their order are in notes/T-6278-plan.md.

## The fault, from the code
- A load keeps the save's weekend rates to the bit. `resettle` sets `weekend_as_saved` (world/load.rs:120), and
  `settle_weekend` then returns at once (settle.rs:743-745). The weekend service is worked out at the first edit
  that settles weekends.
- A save made before plan 4 (b3dbdd6e1) holds count lines' weekend rates sized on the weekend service's round trip,
  not the one their trains are drawn on.
  - Her Helsinki day-118 save: Line 61 (id 67) is saved at 9.844/h on weekends. One tram on its 789.63 s round trip
    runs 4.559/h (notes/T-6088.md "Day 118").
  - Since plan 5, `hand_over` caps the drawn trams at 1, so the map is right.
  - Running costs (`running_cost_with`, wasm/money.rs:358, rate times length) and the boarding account (`run_deps`, no
    hand-over) still count all 9.844 departures an hour: about 2.2x the weekend train-km, and riders boarding
    departures that don't run.
  - This stays until an edit re-settles that line's weekends (plan 5's "For the orchestrator").

## Simplest model and invariant
- **Invariant: after any load, a line set by train count has, at every slot, weekend rate x drawn round trip / 3600
  at most its weekend count + `SETTLED`.** That is T-6088 plan 4's invariant, made true for saved rates too.
- **Model: the saved weekend rates are kept only while they hold the invariant.**
  - One check, `TrackWorld::stale_weekend_lines() -> Vec<u32>` (settle.rs). It lists the settled count lines
    (`settled_line(l)` and `count_fleet(l, WEEKEND)` Some) where some worked slot has
    `line_tph_on(l, WEEKEND, lev) x drawn_trip(l)[lev] / 3600 > count_fleet(l, WEEKEND)[lev] + SETTLED`.
  - It runs only when `rest_solved`. Otherwise weekends run the weekday rates.
  - For a paired loop the product is the whole fleet, the same as its whole count (`LineSvc::fleet`, service.rs:461).
- On load, when the list is not empty, the weekends are settled as a weekends-only edit settles them (history.rs:1331-
  1338): `settle_scope` = `sharing_closure(stale)`, then `settle_weekend(false)`, then the scope cleared. Then
  `place_weekend(stale)` lays their weekend departures out again, as that edit's placing does (history.rs:1346-1351).
- Every other line keeps its saved weekend rate to the bit. A save with no stale line loads exactly as today.
- **Why nothing simpler works:**
  - Clamping the saved rate to count x 3600 / trip: a second sizing rule beside the settle's. It ignores the
    weekend track's fill and the lines sharing it.
  - Dropping `weekend_as_saved` for every save: every load with weekend settings would re-settle every line's
    weekends. That is slower, and the rates are no longer what the save holds where nothing was wrong.
  - Fixing money and boarding to count only drawn departures: that is cousin D's other half, which plan 5 accepted as
    a lie (at most one round trip per end per stretch change). It doesn't fix the stale rate, which also sets the
    weekend timetable the trams stand against.

## Changes
- **world/settle.rs:** new `stale_weekend_lines` beside `weekend_counts_in`. It reads `drawn_trip` (which is
  `svc.round_trip` at load), `net.count_fleet`, and `net.line_tph_on`.
- **world/load.rs `resettle`:**
  - After the settle branch (:122-131) and before `weekend_as_saved = false` (:132): take `stale`. If not empty,
    clear `weekend_as_saved` and run the scoped weekend settle above.
  - In "departures and timetables", where the whole-network `place_weekend` (:142-145) doesn't run, call
    `place_weekend(&stale)`.
- **docs/track-and-service.md** (the weekends section, the `LWE1` sentence): a load keeps the saved weekend rates,
  except where a count line's runs more trains than its weekend count over the round trip its trains are drawn on.
  Those weekends, and those of the lines sharing track with it, are settled again at load.

## Deletes
- None. `weekend_as_saved` keeps its meaning for every save without a stale line.

## Readers, from a search (owner in brackets)
- `weekend_as_saved` [load.rs:120, :132]: settle.rs:743 (`settle_weekend`'s early return); world.rs:393 (field).
- `settle_scope` [history.rs:1280, :1333; load.rs:401]: settle.rs:498 (`in_scope`). load.rs:401 shows the
  save-and-restore form to copy if `resettle` can be reached with a scope set.
- `line_tph_rest` / `line_tph_on(.., WEEKEND, ..)` [settle.rs:811, `settle_weekend`]:
  - service/lattice.rs:562, :608 (weekend patterns);
  - wasm/money.rs:358 (`running_cost_with` through `line_tph_on`);
  - wasm/schedule.rs:80-92 (panel);
  - net/service.rs:480 (`runs_own_weekend`);
  - settle.rs:630 (`weekend_limits`).
  - A re-settled rate reaches all of them as any weekend edit's does.
- `count_fleet` [net/service.rs:191]: service.rs:1047 (`fleet_caps`), and the new check.
- `place_weekend` [load.rs:526]: load.rs:144, history.rs:1351, and the new call.

## What the player will see
Opening an older save where a line set by train count had a weekend rate left over from before 12-12, that line's
weekend timetable now matches its trains as soon as the save loads. Her Helsinki Line 61 runs one tram every 13.2
minutes on weekends instead of a 6.1-minute timetable whose extra departures never ran. Its weekend running cost drops
to what the tram runs, about 2.2x less, and riders stop boarding departures that don't run. Lines sharing track with
it may move their weekend rates a little as their weekends settle again. Saves without such a line load exactly as
before. No new control or text, no rule change, no ack. Changelog `--area schedule --fix`: "Older saves no longer
charge lines set by train count for weekend trains they don't run." Note: fixes a released bug (old saves).

## Edit time
- None per edit. At load, one pass over the lines (a few multiplications each). Where a stale line exists, the load
  does the weekend settle that the first weekend edit after the load would have done, over the stale lines' sharing
  closure only.

## Derived state
- None new. The re-settled rates are stored in `line_tph_rest` and saved, as any weekend settle leaves them.

## Production files
- `trainworld/sim/src/track/world/settle.rs#stale_weekend_lines`
- `trainworld/sim/src/track/world/load.rs#resettle`
- `trainworld/sim/src/track/world_tests.rs#a_stale_saved_weekend_rate_is_settled_at_load`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6088_her_day118_one_tram_drawn`
- `trainworld/docs/track-and-service.md` (weekends: the `LWE1` sentence)

## Tests and done command
- **`a_stale_saved_weekend_rate_is_settled_at_load`** (world_tests.rs, in `circle_tests`, not ignored):
  - Fixture: copy `a_count_line_runs_its_trains_on_weekends` (world_tests.rs:77): local 10, express 12, the local's
    weekends at 50%.
  - (a) Save and load it unchanged (`TrackWorld::new(decode(encode(&w.net)))`, as world_tests.rs:126 does). Every
    line's `line_tph_rest` equals the saved one to the bit.
  - (b) Double the express's `line_tph_rest` in every slot (a pre-plan-4 save), then save and load. `stale` names
    the express, and `assert_weekend_fleet(express, ref_day_row, 12)` (world_tests.rs:4) holds after the load.
  - (b) must fail on master.
- **`t6088_her_day118_one_tram_drawn`** (mend_tests.rs:1396, ignored):
  - Before the 105/100% edits, as loaded, it calls `w.assert_weekend_fleet(67, 118, 1)` and prints the stale list.
  - It must fail on master (9.844/h), then pass.
  - Run with `-- --ignored --nocapture`; paste the output into notes/T-6088.md.
- **Any other test that fails:** stop at the first one and report it (expected, got, your read). Save-load tests
  (`a_saved_line_held_on_its_circle_loads_as_it_was`, save/tests.rs) must stay green: a save they make is never stale.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (budget row "Trip figures, sim": weekend
  rates move on stale saves).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6088_her_day118_one_tram_drawn -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- **Stop rule:** the orchestrator's NYC figure diff at landing compares with master in the same run. It is expected 0
  to the bit, because NYC has no `LWE1` block (plan 4). Any change there: stop and report.

## Estimate and builder
- Similar: T-6088 plan 4 (weekend settle, a her-save test), T-4728 28.5 min, T-6145 26.0 min.
- This: one check, one scoped call and one placing call at load, two tests, a doc sentence: **about 30 min**.
- **Builder: Claude Opus** (non-track sim code).

VERDICT: simplest
edit time ok (load only, and only for stale saves)
derived state: none
visible: old saves' count lines stop paying for and boarding weekend departures they don't run; her Line 61 weekends at one tram every 13.2 min on load
