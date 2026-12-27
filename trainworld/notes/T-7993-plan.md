# T-7993: taking a stop off leaves every waypoint in its place

**Agreed while building (orchestrator and track lead, 12-27).** The end passes to the farther of the two stops beside the one taken off, unless trains stop there both ways and only once at the one after. Where two visits become one, riders may get on if they could at either, off likewise (`only_after`). Taking the last stop off keeps the pick up and drop off settings by circle, so `(a,x1) 0, (x1,x2) 1` becomes `(a,x1) 0` out and `(x2,x1) 0` back. The three asserts of `withoutStop` for lines that aren't loops go with that branch. The other 47 differing removals were routed too: 96 of 101 end the same, 5 couldn't be compared. 2.1 G on Boston's line 94 is accepted.


Track lead, 12-27, written new after Anita's no to the first version (waypoints past the new end coming off). Landing 1 of the design in `notes/T-8011.md`: read its "The model" first. Facts: `notes/T-7993-places-audit.md`, `notes/T-7993-diagnosis.md`. Read, nothing run. Start after T-7977 (on master). Opus, about 90 min. No new text, no rule row, no save change.

## 1. The rule

**Taking a stop off removes it from the line's circle. Everything left keeps its order, waypoints too.** Open exact lines do this already (`LineData::recut`). Normal lines cut two lists instead and find each waypoint's hop again (`drop_stops_where`, then `hop_vias`), which puts one past the new end *before* the new end.

Boston, line 94: 5069, waypoint out, 7651, 7650 ... 7650, 7651, waypoint back. Without 5069 the circle reads 7651, waypoint back, waypoint out, 7650 ... 7650. Trains stop at 7651, run on past both waypoints, turn, and come back: the old trip without the stop.

| Case | Waypoint |
|---|---|
| End stop off, by a click, the x or the dot in the list, a group, a platform click, "End line here", or a deleted station | stays; it is now past the new end, first on the next way (hop 0 of the way back, or of the way out) |
| Middle stop off | stays between the stops on each side |
| Old end off, then a new end added past the waypoint | on the way to the new end again |
| Down to one stop | stored, unused, back with the second stop, as today |
| Loops | as today |

## 2. The code

1. `ring.rs`: `LineData::drop_stops` uses the circle for every open line, not only exact ones. `LineData::ring()` stays exact-only for its other readers (`put_in`, `stop_at_turns`, `cut_at_turns`, `drop_ring_stop`, `ended_at`), which are landing 2. `drop_stops_where` is left for loops.
   **`Ring::without` takes `exact`** and passes it to `conflicts_with`: on a normal line two stops at one station left next to each other are one stop, whatever their platforms, as `drop_stops_where` has it. Always "exact", as now, would leave both copies of the stop before the end on double track.
2. `line_without_in` and `end_line_at` (`wasm/lines.rs`): `refill` gets the shortened line, not `d`, since it searches with the line's waypoints; so does `edited_stops_in` where taking an end off closes the list. `end_line_at` calls `drop_stops` in place of its own `drop_stops_where`. Read `routes_simply(&d)` before the line is changed.
3. `toggle_stops` ends in `commit_runs`, which takes the waypoints from the stored line. Commit the line (`commit_line`).
4. **A platform's stops come off in one go.** New in `ring.rs`: `drop_visits(net, &[(run, index)])`, which takes the asked places, either copy of an end, off the circle of an open line, and off a loop with `remove_at`, last index first. It replaces the three `if !drop_ring_stop { remove_at }` in `wasm/platforms.rs`:
   - `remove_exact_stop_in`: the one stop asked for.
   - `plan_click`, `end.lit`: all of `end.visits()` at once. One at a time, the second index is out of date after the first.
   - `plan_click`, "1. Off": an exact line gives the one `lit` picks, the later of two; any other line gives every lit stop, collected before anything is taken off. `stood_for` is collected from the same list. The `while` loop goes. So a platform that serves both ways at a middle station still loses both, and nothing is left behind as a one-way stop. If taking one off can light another (balloons), say where; that is a stop.
   **`one_way_stop` in `wasm/lines.rs` stays as it is**, both its `drop_ring_stop` calls too: that method answers false for a normal line, so its fill runs as now.
5. `settle_edit` then runs `place_vias` as today. It finds each waypoint at the exact hop `recut` gave it, unless the fill or R77's reorder changed the two stops around it; those cases stay as they are until landing 2.

6. **The x on a stop's row does what its dot does** (`LineInspector.tsx`). `removeStop` on a line that isn't a loop sends `dropStop` with the stop's place in the list as it is when the edit's turn comes: the dot's own lines, shared, so one function sends it for both. Today the x sends the whole new list (`setStops`), which fills the line again and never meets the circle. `take_stop` never refuses, so the x keeps working where the dot has no click (a line of two stops, a stop trains turn at). Loops, turned lines (`takeOut`) and any line kind `drop_stop` refuses keep `setStops`. A station the open line stops at twice then goes with both, as from its dot and the map. `lineGuess` already draws `dropStop` at the click.
   `set_stops` stays for closing, opening and reordering, and is landing 2's.

**Where the lines come out:** `wasm/lines.rs` is at 1,988 of 2,000. `end_line_at` loses its own copy of the runs and its two branches (about 6 lines) and nothing is added there: it must end at or under 1,988. `drop_visits` is in `ring.rs`. `wasm/platforms.rs` comes out shorter.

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

- Boston line 94, Auto-build off and on: 5069 off, then 7651 off. The line has a route after each, passing both waypoints, and each click costs at most twice the same click with the waypoints taken off first (144, 520 and 401 G today). Copy `artifacts/trainworld/scratch/t7951/slow.mjs` into your scratch (`worker_copy.py`); its line 8 names an old folder, so point it at your own tree's WASM (`agent_cargo.py wasm`), and at master's for the comparison. If the track past 7651 has no way to turn without stopping at 5069, say so with the piece: that is an answer, not a failure.
- `edit-work.mjs` typical, then big. `agent_cargo.py test --full`, `checks/gates.mjs` and the typecheck pass.
- One picture of line 94 after the first click, its trip past 7651 in view.
- `docs/track-and-service.md`, Waypoints: "Other stop edits keep each waypoint on its own occurrence ..." says the new rule for a stop taken off. Changelog: one raw item.

**Stops and waypoints:** this makes them the same for a removal. Adding, reordering and pointing follow in T-8011, T-7781 and T-7783.

## Production files

- `trainworld/sim/src/track/ring.rs#drop_stops#drop_visits#without#recut#ring`
- `trainworld/sim/src/track/runs.rs#remove_at#drop_stops_where#end_twin`
- `trainworld/sim/src/track/wasm/lines.rs#end_line_at#toggle_stops#line_without_in#refill#edited_stops_in`
- `trainworld/sim/src/track/wasm/platforms.rs#remove_exact_stop_in#plan_click`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#RailLineInspector`
- `trainworld/sim/src/track/net/cycle.rs#route_cycle_in`, only for section 3
- `trainworld/sim/src/track/wasm/vias_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json`

## Settled after the check (`T-7993-check.md`, 12-27; its five fixes are in the text above)

**The row of a waypoint past the end, between this landing and T-7781: leave it.** A normal line's list is one list for both ways, so a waypoint just after the last stop shows between the last two, in the way back's order. It has been so since a waypoint could be put past the last stop (T-7447); this landing makes it more common and no less true. It can be taken off there, and its dot on the map is in the right place. The row past the last stop belongs with the list's other rows in T-7781. Nothing here waits for it, a release included.

**If trains can't turn past 7651 without stopping at 5069** the search may still run to its limit, and section 3's candidate doesn't hold either. Report it with the piece and the count, and land the rest: the waypoint is in the right place then, and the slow "no route" answer is a task of its own.
