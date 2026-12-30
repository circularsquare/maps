# T-8366: a waypoint stays put when its track is reshaped

**Track lead's call, 2026-12-29:** yes, the order along the track stays, over the exact nearest point. Two limits:
- The neighbours a waypoint is held between are its own line's waypoints, stations and branch ends. Another line's waypoint doesn't count: the order between two lines means nothing, and would only push this one off its nearest point.
- Step 5: R25's wording in `track-rules.md` stays as it is (Anita approves rule texts, and planned stations have no row for this either). Only its code and test columns get the new names. The rule itself goes in `track-and-service.md`, beside planned stations.

Sim, about 60 lines. Opus, about 50 minutes. After T-8362 (it holds edits.rs and wasm/move_plan.rs). From reading master 12-29.

## Now
`TrackSpot.s` is metres along the piece from its end a. No reshape changes it, so a longer or shorter way round slides the waypoint along: at once on planned track, at Construct on built track. At a cut or join it is already carried right (`TrackRemap::via`).

## One rule for all of them
**What stands on a reshaped piece goes to the point of the new track nearest where it stood; on a piece that moves whole it rides along.** Planned stations have it (`stations_stay`, T-8251), ramps (`heights::keep_on_ground`, R114) and the ends of branches (`joints_follow`). Waypoints are the ones left out. A station adds one thing of its own, room for its platform.

## Change
1. `Network::waypoints_stay(shapes, rigid) -> Vec<Op>` in net/move_plan.rs. `shapes`: each reshaped piece with its new fit. For every rail line with a waypoint on one of them, one `Op::CarryLine` with the new `s`: `geom::project` with `frame::near_x`, clamped to 0..len. Within 1 mm the old `s` stays, bit for bit. It never reads the stop list and adds no search over all pieces: lines are found in one pass over the lines' waypoints.
2. **Planned track:** `stations_stay` calls it before both of its successful returns, with its own `rigid`. Pieces with a waypoint must survive its early `retain`, or they have no fit. With neither station nor waypoint nothing more is fitted than today.
3. **Built track:** `move_plan_ops` calls it for `plan.edges` with `planned_fit`. Every Construct and planned view goes through it. It has no `rigid`: a piece whose ends and corners all moved by the same step rides whole. The waypoint goes from the laid shape to the final one once, however many drags came between, and until Construct it stays on the laid track.
4. Undo needs nothing: the op's inverse holds the old lines. `CarryLine`, not `Line`, so a line that can't run afterwards is left broken as today, and the drag isn't refused.
5. Docs: the sentence at track-and-service.md:122 names waypoints too; R25 in track-rules.md gets the rule and its test.

## What could go wrong
- **Order on the piece.** Round a sharp corner the nearest point can jump past a second waypoint, a station or a branch's end, and the line would then have to turn back. So the new `s` is held between the new places of its neighbours on that piece, in the order they had. **For the track lead:** is staying in order right, over the exact nearest point? I'd say yes: order is what the player set, the metres follow.
- **Two waypoints of one line or of two lines** at one spot stay together (same input, same answer).
- **Station and waypoint in one drag:** place the stations first; the waypoints read those places.
- **Other edits that change a piece's length a little** (radius, target speed, level) make their own `Op::Edge`. Not in this task: a shift of metres. Name them in the report if one moves a waypoint more than 5 m.

## Tests (built networks, no save)
In `wasm/vias_tests.rs`: a corner dragged on planned track, waypoint within 0.5 m of its nearest point, undone to the bit; the same on built track, unmoved until Construct; a whole piece dragged, `s` unchanged; two waypoints and a station round a sharp corner keep their order and the line runs; a piece with no waypoint gives the same ops as before. `agent_cargo.py test --full`, then `edit-work.mjs <tree> --saves typical`, then `--saves big` (the orchestrator's, if a cloud builder has no saves).

## After the check (this wins over the steps)
From `T-8366-check.md` (pass with fixes); the track lead has answered the order question at the top.
- R25 holds five tests already: the new cases extend `vias_tests.rs` tests R25 names, or go under R52.
- `agent_cargo.py wasm` comes before `edit-work.mjs`.
- `waypoints_stay` is needed only at `stations_stay`'s last return, and takes the new places of stations and joints too (`extra`, and `plan.anchors` in `move_plan_ops`) to keep the order.

## Production files
- `trainworld/sim/src/track/net/move_plan.rs`, `trainworld/sim/src/track/wasm/edits.rs` (T-8362 has edits.rs)
- `trainworld/sim/src/track/wasm/vias_tests.rs`, `trainworld/docs/track-and-service.md`, `trainworld/docs/track-rules.md`
- None of world.rs, history.rs, reroute.rs, save.rs, remap.rs, vias.rs, service.rs, ring.rs, turns.rs, platforms.rs, stubturn.rs.
