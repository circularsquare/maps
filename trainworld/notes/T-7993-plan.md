# T-7993: taking a stop off leaves every waypoint in its place

Track lead, 12-27, written new after Anita's no to the first version (waypoints past the new end coming off). Landing 1 of the design in `notes/T-8011.md`: read its "The model" first. Facts: `notes/T-7993-places-audit.md`, `notes/T-7993-diagnosis.md`. Read, nothing run. Start after T-7977 (on master). Opus, about 90 min. No new text, no rule row, no save change.

## 1. The rule

**Taking a stop off removes it from the line's circle. Everything left keeps its order, waypoints too.** Open exact lines do this already (`LineData::recut`). Normal lines cut two lists instead and find each waypoint's hop again (`drop_stops_where`, then `hop_vias`), which puts one past the new end *before* the new end.

Boston, line 94: 5069, waypoint out, 7651, 7650 ... 7650, 7651, waypoint back. Without 5069 the circle reads 7651, waypoint back, waypoint out, 7650 ... 7650. Trains stop at 7651, run on past both waypoints, turn, and come back: the old trip without the stop.

| Case | Waypoint |
|---|---|
| End stop off, by a click, the list, a group, a platform click, "End line here", or a deleted station | stays; it is now past the new end, first on the next way (hop 0 of the way back, or of the way out) |
| Middle stop off | stays between the stops on each side |
| Old end off, then a new end added past the waypoint | on the way to the new end again |
| Down to one stop | stored, unused, back with the second stop, as today |
| Loops | as today |

## 2. The code

1. `ring.rs`: `LineData::drop_stops` uses the circle for every open line, not only exact ones. `LineData::ring()` stays exact-only for its other readers (`put_in`, `stop_at_turns`, `cut_at_turns`), which are landing 2. `drop_stops_where` is left for loops.
2. `line_without_in` and `end_line_at` (`wasm/lines.rs`): `refill` gets the shortened line, not `d`, since it searches with the line's waypoints; so does `edited_stops_in` where taking an end off closes the list. `end_line_at` calls `drop_stops` in place of its own `drop_stops_where`. Read `routes_simply(&d)` before the line is changed.
3. `toggle_stops` ends in `commit_runs`, which takes the waypoints from the stored line. Commit the line (`commit_line`).
4. The three `if !drop_ring_stop { remove_at }` in `wasm/platforms.rs` become `drop_ring_stop` for every open line; `remove_at` is left for loops. On a normal line an end's stop is both its copies, as `end_twin` has it now.
5. `settle_edit` then runs `place_vias` as today. It finds each waypoint at the exact hop `recut` gave it, unless the fill or R77's reorder changed the two stops around it; those cases stay as they are until landing 2.

`wasm/lines.rs` and `wasm/platforms.rs` may not grow. T-7977 moved code out of both: read them again first.

**The runs of a normal line must not change by this.** `cut` settles pins and one-way marks for exact lines (`Pin::Any`, `one`). Step 1 of the work, before anything is deleted: over the held saves, for each open normal line and each of its stops, the runs after taking it off are the same as master's, waypoints left out of the comparison. A difference is a stop unless the new answer is the one R22 gives: report the line and both answers.

## 3. If the search is still slow

Count line 94 first, right after step 1 above. The new list has a route, so it should be found early. If either click costs more than twice what it costs with the waypoints taken off first, add this and count again:

**The trip trains already make is a candidate.** Where it still passes every place left in order (`serve_walk`, `check_run`), it is a true trip with a known price: the search starts with that price as its limit, and if it gives up at `CYCLE_SETTLE_MAX`, the line keeps that trip. Then taking a stop off a running line never stops it for want of a search. It doesn't hold where trains turned at the platform of the stop taken off and can't turn there without stopping: then as today, and the line may need a crossover, as after any stop.

If it is still over, stop and report where the work goes.

## 4. Tests

- `t6040_one_way_waypoint_moves_on_reverse_or_refuses`, the block "An open line that loses its first or last stop keeps the waypoints past it": the waypoints still stay; their hop changes from before the new end to after it. **Expected results change, approved:** first stop off, the waypoint that was on the way to the first stop opens the way out; last stop off, the one on the way to the last stop opens the way back. Write the values from the rule, not from the output, and list old and new.
- In the same block, no new `#[test]`: a waypoint each way on the last hop, last stop off: both kept, and the line runs where the track lets trains turn past the station; undo gives the line back; `end_line_at`; a group of two; the end's lit platform clicked; the same with Exact stops on gives the same places.
- `t7785_broken_line_waypoint_survives_stop_edit_and_save` and `waypoints_keep_their_order_without_a_stop` stay as they are. Any other changed result is a stop.

## 5. Done when

- Boston line 94, Auto-build off and on: 5069 off, then 7651 off. The line has a route after each, passing both waypoints, and each click costs at most twice the same click with the waypoints taken off first (144, 520 and 401 G today). Copy `artifacts/trainworld/scratch/t7951/slow.mjs` into your scratch (`worker_copy.py`). If the track past 7651 has no way to turn without stopping at 5069, say so with the piece: that is an answer, not a failure.
- `edit-work.mjs` typical, then big.
- One picture of line 94 after the first click, its trip past 7651 in view.
- `docs/track-and-service.md`, Waypoints: "Other stop edits keep each waypoint on its own occurrence ..." says the new rule for a stop taken off. Changelog: one raw item.

**Stops and waypoints:** this makes them the same for a removal. Adding, reordering and pointing follow in T-8011, T-7781 and T-7783.

## Production files

- `trainworld/sim/src/track/ring.rs#drop_stops#drop_ring_stop#ring#recut#cut`
- `trainworld/sim/src/track/runs.rs#remove_at#drop_stops_where#end_twin`
- `trainworld/sim/src/track/wasm/lines.rs#end_line_at#toggle_stops#line_without_in#refill#edited_stops_in`
- `trainworld/sim/src/track/wasm/platforms.rs#remove_exact_stop_in#plan_click`
- `trainworld/sim/src/track/net/cycle.rs#route_cycle_in`, only for section 3
- `trainworld/sim/src/track/wasm/vias_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json`
