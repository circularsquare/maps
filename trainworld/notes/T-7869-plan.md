# T-7869: a stop's other platform is not a station passed

**Agreed while building (orchestrator, 12-27).** From the review's FIX 1: the offered stations stand in the order they lie along the way out, inside a gap too, whichever way found them (an insert position while walking the way back). The test cases stand inside `an_auto_stop_stands_at_the_complex_station_serving_its_way`. On the saves 3,825 offers became 3,789, none added; 12 of the 45 suspects stay because the passing train could stop there; three one-way stops of Saint Petersburg's line 61 go too, covered by the rule.


Rewritten 2026-12-27 after `notes/T-7869-diagnosis.md`: the first version had the wrong cause and scene. One landing, Neon (sim only), about 25 min. P3. Needn't wait for T-7993 or T-8011.

## What happens

A stop can use two platforms, E on the way out and W on the way back. With stops being edited, the list offers W as "1 station passed" next to its own stop, and adding it makes two one-way stops. Reported from Boston, Coolidge Corner (`notes/player-bugs-2026-12-24.md`); shown in the game on a Boston save, line 141, Exchange Place.

## The rule

**A station the line already stops at is offered only where the train passing it could stop there.** A real second pass (T-2920; Line 12 in world sandbox day 73) is still offered. A station the line doesn't stop at is offered as today.

## The change

Written in tree t7869 (`fix.patch` in the scratch folder is an older version). In `passed_stations`:

1. One closure for both loops, in place of `net.is_station(n)`: `n` is a station, and either no stop in `made(&d)` has `node == n || serves == n` with its `serves` in `d.stops`, or `path_stands(net, &[e], n)`, `e` being the path entry arriving there (`sn.arr[k - 1]`, `bsn.arr[k - 1]`). Not `tapped_stop`: it doesn't find a linked station.
2. Keep "its `serves` in `d.stops`": the group diagram (`groupLayout.ts` `pathPlaces`, T-7135) finds an exact line's stop made only on the way back through this list.
3. Build the result from `by_gap` at the end, and walk the way back's gaps in reverse, each station it adds going after the last one both ways pass, so the list is in path order, inside a gap too. Today G drops stations found on the way back that come after a later gap (`addPassedStops`, `lineActions.ts`).
4. The doc comment, and a clause in `docs/ui-building.md` "Stations passed".

`stopped_at`, `pass_slots` and the app don't change. Waypoints have no passed list. `lines.rs` goes from 1,988 to 1,991 lines (limit 2,000).

## Production files

- trainworld/sim/src/track/wasm/lines.rs#passed_stations

## Checks

- Two cases in `an_auto_stop_stands_at_the_complex_station_serving_its_way` (`runs_tests.rs`): one stop of `double_line()` with linked one-way E and W, the other platform picked with `set_stop_pick`, offers neither; and on `kerbside_complex` the station only the way back passes stands between the two both ways pass.
- Unchanged: `passed_stations_and_stop_passed_allow_stopping_twice`, `exact_tests`, `quad_edit_tests`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No routes move, so not `--full`.
- After the tree's WASM is built, `node artifacts/trainworld/scratch/t7869/scan.mjs scan <save>` (it reads tree t7869): Boston day 1287 gives no "C stand-in" row (4 today), world sandbox day 73 still its two "A stop" rows.
- Strings: none ("+ {stations} passed" is reused). Changelog: `changelog.py add "the other platform of a stop is no longer listed as a station passed" --area track --fix --task T-7869`.

## Stop

Stop and report if an existing test changes its answer, or world sandbox day 73 loses its two rows.
