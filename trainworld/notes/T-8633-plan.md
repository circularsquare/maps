# T-8633: a waypoint's dot and click use the track as shown while a move waits

Planned January 1 from the code, on top of T-8366 as it stands in `.tw-trees/t8366` (read only, uncommitted). Nothing was run.
**Worth building, after 0.6.** Small to medium. No player has reported it, and nothing is stored wrong for long, so it is not urgent.

**What a player sees.** They edit a line that waits for Construct, on track with a move waiting. The line and its stops are drawn where Construct will put them
(T-8183). Its waypoints are not:
- *Built track that moves:* the dot stays on the old track, off its own line by the whole move. A click on the line where it is drawn misses, because
  waypoints look for track where it is laid today. **The task's Context leaves this out, and it is the easier one to notice.**
- *Planned track joined to it:* the dot is on the right track but slid along it. With one end moved sideways it is off by about f · L · sin²θ
  (f its share, L the length, θ the turn): about 43 m for 1 km, 300 m sideways, halfway. A corner drag that lengthens the piece can slide it much further.
  A waypoint clicked there lands that far from the click at Construct, and can come out on the other side of a station beside it.

**Cause** [read]. `line_vias` (`wasm/vias.rs:155`) gives the share of the laid piece. `placeVias` (`stopMarkers.ts:1094`) puts that share on `renderer.net`'s points:
today's for built track, the planned ones for planned track. Stops have a rule for this (`placeOf`, `stopMarkers.ts:782`); `notes/T-8183.md` left the dots to T-8366,
whose plan left them to this task.

**The rule, the one stops have.** For a line that waits for Construct, a waypoint is shown where Construct puts it, and a click on the track as shown
puts it there. A running line's waypoints stay on today's track. No row in `track-rules.md` covers it and none is needed: nothing about the track or the route changes.

## Change
1. **The dot.** `in_move_layout` already builds the network as Construct leaves it, and with T-8366 its waypoints are in their places there. So `move_plan_rows`
   (`wasm/move_plan.rs:648`) adds one part: for each waiting line with a waypoint on a piece the plan changes, its `line_vias` read on that network. Move the body of
   `line_vias` to a function of `Network` so both use one copy. The part needs its own length, before the boxes, which run to the end of the rows.
2. **The page.** `parseMovePlan` (`movePlan.ts:18`) reads it into `MovePlanView.vias`. In `stopMarkers.ts` the line's vias come from there when it has them, else from its
   row (lines 438 and 1216), and `placeVias` takes the points from `plannedMap` (`clickMap.ts:107`) for a waiting line.
   Not through the line's own row: a second drag changes the plan without changing the line, and the row would stay old.
3. **The click.** `trackPoint` for a waypoint (`lineTool.ts:156`) picks on `plannedMap` when the line waits. In `put_via_in` (`wasm/vias.rs:33`) `at` is then a share of the
   planned shape: turn it into the laid distance that Construct carries to that point, by halving over the laid length with T-8366's own nearest-point step.
   **Trap:** the nearest laid point to the click is not that distance. It misses by about the same sin²θ as today's share, so it would fix nothing.

The sim and the page must agree on which shape `at` is measured along: planned when the piece is in the plan and the line waits or the piece isn't built, else laid.
One function in `net/move_plan.rs` says so, and the hover (`click_path.rs`) goes through the same `put_via_in`.

**Cases:** a move switched off (drawn like the others: follow `move_plan_rows`); blueprints hidden; a piece moved whole (on built track the share is right and the place isn't);
a second drag before Construct; the dot dragged along; a waypoint on track outside the move (unchanged); Construct, then undo; a line with no route.

**What else could move:** only these dots and where a new waypoint is stored on track in a move. No route, figure or drawing of a line. `move_plan_rows` is read once per edit
while a move waits; the added part is a few numbers.
**Old saves:** nothing stored changes. Waypoints already stored by share stay where they are. **Stops** already do this.

## Check
- One test in `wasm/vias_tests.rs`: built track with planned track joined to it, a waiting line over both with a waypoint on each, the joint moved 300 m. The places in
  `move_plan_rows` equal `line_vias` after Construct. Then a waypoint put at a share of the shown piece is at that point (1 m) after Construct.
- The parse reads the new part, and the boxes after it still. Typecheck, module tests, WASM, gates, one game look: the same scene, a screenshot with the dots on the drawn line. No edit speed run unless more than the rows changed.
- Strings: none. Changelog: one line, or folded into T-8366's if both are in one update. No changed expected results are approved.

**Order and release:** after T-8366 lands (same functions). Wait for after 0.6: it touches click picking and the plan's rows, for something nobody has met. Sonnet can build
steps 1 and 2; step 3 needs care, so Opus if one agent does all. If it runs late, steps 1 and 2 are right alone.

## Production files
- trainworld/sim/src/track/net/move_plan.rs: small
- trainworld/sim/src/track/vias.rs: small
- trainworld/sim/src/track/wasm/vias.rs: small
- trainworld/sim/src/track/wasm/move_plan.rs: small
- trainworld/sim/src/track/wasm/vias_tests.rs: one test
- trainworld/app/src/game/types.ts: one field
- trainworld/app/src/map/movePlan.ts: small
- trainworld/app/src/map/stopMarkers.ts: small
- trainworld/app/src/map/lineTool.ts: small
