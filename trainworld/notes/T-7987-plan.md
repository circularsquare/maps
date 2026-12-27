# T-7987 plan: a stop no train can reach answers at once

**From its check (12-27; wins over the text below).** 1. The second `cut_off_step`, for the whole station, is asked only under `if cut_off` in `plan_click` and passed as a bool to `everywhere`; the call after `stop_pick` returned a pick passes false. 2. `t7618_a_bound_drops_no_winner` never reaches `PathHint::NoRoute` today: extend one of its cut-off cases (no new test) with a `way_limited` stop in the middle of the line, so that `needs_split` is true and `NoRoute` with `Bound::Check` really runs, for a station and a platform click.


Written 12-27 from notes/T-7987.md by reading master (5b739c4fd); nothing was run. T-7973 part A and T-7970 landing 1 are on master.

**Rule:** once `Network::cut_off` has said that no train can reach a station, no route is searched to fill in the line's places with it.
Exception: a new stop that itself serves one direction. It is left out of the search, which may then find a route, so today's search stays.

## True today
- `stop_places.rs#StopPlaces::choose` stops at `cut_off`, and `platforms.rs#plan_click` does for a platform. Both then fill in every place
  (`all`, `everywhere`), so `nearest_runs` can name the nearest one for the refusal.
- Filling one in is `slot_cand` -> `runs.rs#autofill_in` with `PathHint::Search`, which looks for a round trip that `cut_off` has ruled out and
  then fills from the line's old runs. About 31 of 34 G for station 9506 on Boston's line 52 (T-7973's builder).

## The change (about 25 lines)
1. `runs.rs#PathHint`: `NoRoute`. In `autofill_in` it gives no path, as a search that fails does: the runs come from the old ones.
2. `stop_places.rs#StopPlaces`: remembers that its station is cut off (a `Cell`, set by `choose`). `line` then fills with `NoRoute`, unless the
   station is one the search leaves out (`way_limited`, or a leg of a pair: `passable` in `autofill_in`).
3. `platforms.rs#plan_click`: its `cut_off` is about one platform, and the places are filled for the station. A platform can be out of reach
   while the station isn't. So for `everywhere` ask `cut_off_step` once more with `RunStop::auto(station)`, and skip the search only if that
   says yes as well.
4. `FillAsk` (the key a paused hover takes its answer back by) holds whether the search was skipped.

## Traps
- `filled_in` has callers in order_table.rs and `plan_click` that do have a route: they keep the search and their signature.
- The note counts wasm/lines.rs among the files. Nothing there fills these places, so it stays out.
- `cut_off` runs over existing track and any crossover, the search over the line's view, planned track included. The check below tells
  if they ever disagree; if they do, stop and report the case.

## Proof
- In `StopPlaces::line`, in tests under `Bound::Check`: the runs filled without the search equal the searched ones, as `choose` already checks
  itself there. `stop_edit_tests.rs#t7618_a_bound_drops_no_winner` runs it over its cut-off cases; no new test.
- `agent_cargo.py test --full`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big`. Expected on 9506: station 31 to
  under 1 G, platform 34 to about 4, click 32-33 to about 2.
- Player text and changelog: none (same answers).

## Production files
- `trainworld/sim/src/track/runs.rs#PathHint#autofill_in`
- `trainworld/sim/src/track/wasm/stop_places.rs#StopPlaces#slot_cand#filled_in#FillAsk`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_bound_drops_no_winner`

**Size:** 25 lines, about 40 minutes. Opus: the runs must come out the same, and item 3 is easy to miss.
