# T-7869: Stations passed leaves out ones the way back serves

Written 2026-12-27 by a planning agent, from master's code; nothing was run and the player's save was not replayed. One landing, Neon (sim only), about 25 min. P3, after T-7977 lands (it is changing `lines.rs`).

## What happens

With stops being edited, the list offers "+ 1 station passed" for a station the line already stops at the other way. Reported from Boston, Coolidge Corner, whose two platforms are staggered (`notes/player-bugs-2026-12-24.md`); also seen on Line 12 in `notes/T-7863.md`.

## Cause, read in code

`sim/src/track/wasm/lines.rs` `passed_stations` walks the way out, then the way back for one-way stations. For each gap between two stops it leaves out only that gap's own two stops. It never asks whether the line stops at the station in another gap or the other way. With staggered platforms the way back can pass them in the other order than the list has them, so a stop lands in a gap that isn't next to it and is offered.

The map markers don't have the fault: `tiers_in` asks `tapped_stop` first.

## The rule

**A station that serves one way only is not offered as passed when the line already lists it as a stop, whichever way stops there.** A two-way station already a stop is still offered where the path passes it a second time (T-2920, and docs/ui-building.md "Stations passed").

## The change

1. In `passed_stations`, one closure used by both loops: leave out `n` when `net.way_limited(n)` and `tapped_stop(net, made(&d).into_iter().flatten(), n)` gives a stop that is in `d.stops`. `tapped_stop` also matches another platform node of the same station.
2. Keep the "in `d.stops`" part. The group diagram (`groupLayout.ts` `pathPlaces`, T-7135) finds a stop made only on the way back through this list when the line's own list lacks it, and would lose its mark there. That case is mostly exact lines, whose panel has no passed rows.
3. `docs/ui-building.md` "Stations passed": add the exception in a clause. Also the function's doc comment.

No change to `stopped_at` or `passed_gap`. The other readers of the list (the G key, the group views, `stopRowGuess.ts`, `touched.rs`) get the shorter list, which is what they should have. Waypoints have no passed list, so nothing to match there.

Small loss, accepted: a one-way station that one way of a line passes twice isn't offered a second time.

## Read again once T-7977 is in

`passed_stations`, `tapped_stop` and `made` as they are then, and the line count of `lines.rs` (limit 2,000; 1,988 in that tree today). Its diff today touches none of the three.

## Production files

- trainworld/sim/src/track/wasm/lines.rs#passed_stations

## Checks

- Extend `an_auto_stop_stands_at_the_complex_station_serving_its_way` (`sim/src/track/runs_tests.rs`), which already has one-way E and W on a double. On new lines with both as stops, listed [west, E, W, east] and [west, W, E, east], for both running sides, neither E nor W is in `passed_stations`. Run it before the fix: at least one order must fail.
- These must stay as they are: that test's own check that W is offered while it is not a stop, `passed_stations_and_stop_passed_allow_stopping_twice` (`stop_order_tests.rs`), and the ones in `exact_tests.rs` and `quad_edit_tests.rs`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No routes move, so not `--full`.
- Strings: none ("+ {stations} passed" is reused). Changelog: `changelog.py add "a one way station a line already stops at is no longer listed as passed" --area track --fix --task T-7869`.

## Stop

**Stop and report if** neither order offers E or W on master in 2 runs. Then the scene doesn't have the player's shape: say what it lacks (the Boston save would be needed), and don't try more shapes. Also stop if an existing test above changes its answer.
