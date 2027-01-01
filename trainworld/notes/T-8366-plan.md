# T-8366: a waypoint stays put when its track is reshaped

Medium. Safe for 0.6 if it is built overnight and reviewed by noon on January 1. Most of it is built and reviewed: `origin/claude/t-8366` (9969995b6), review
`T-8366-review.md` (FIX 3). Rewritten 12-31 from master c44739298; this replaces the older plan and its waiting-move model (`git show c21b2e6d5`).

**What a player sees.** Drag a corner so the track gets 600 m longer and every waypoint after it slides up to 600 m along: at once on planned track, at Construct on
built track. Since T-8251 the planned stations on that track stay where they are, so a waypoint can also end up on the other side of a station. Trains then run past
the stop to reach it, or the line stops running.

**Cause.** `TrackSpot.s` (`vias.rs:21`) is metres along the piece from end a. Only cuts and joins carry it (`world/remap.rs:401`, T-8591). A reshape doesn't:
`stations_stay` (`wasm/edits.rs:770-884`) writes stations only, and `move_plan_ops` (`net/move_plan.rs:831-913`) nodes, pieces and stations. [read, not run]

**The rule, the same as a planned station's (T-8251).** A waypoint on reshaped track goes to the point of the new track nearest where it stood. On a piece that moves
whole it rides along. It stays on its side of the stations and branch ends on its own track, and of its own line's other waypoints there. Another line's don't count.
An exact stop needs nothing: it is stored by its station. The waypoint a click past an exact stop adds is a waypoint like any other.

## Change
1. Take `waypoint_pieces` and `waypoints_stay` from the branch into `net/move_plan.rs` (one import conflicts). Leave out `rides_whole`. Each shape passed in is
   (piece, new fit, step): the step is added to the waypoint's old place before it looks for the nearest point.
2. One helper, nearest point of a fit to (x, y), with `near_x` inside. `waypoints_stay` and the three copies of it in `stations_stay` use it.
3. **Planned track:** the branch's two hunks in `stations_stay`, unchanged (they still apply). Pieces in `rigid` are skipped, the step is zero.
4. **Built track: only where Construct builds**, not in `move_plan_ops`. Two callers build: `move_plan_construct_ops` (`wasm/move_plan.rs:453`) and
   `construct_ops_with_moves` (`wasm/links.rs:435`). Give them one function in `net/move_plan.rs`: `move_plan_ops`, then `waypoints_stay` for `plan.edges`. (Not by
   `include_faces`: planned views pass false too.) The step is how far the plan moves the piece's two ends, if both move alike (within 5 cm, `SAME_M`), else zero.
5. `CarryLine`, as on the branch: an edit isn't refused for a line that can't run afterwards. Undo puts the old line back.

**How this answers the review's three faults.**
- *Moved whole, then a corner dragged, before Construct:* the ends still show the step. No new field, so nothing changes in the save. Left: a piece moved whole
  along itself whose end is then dragged too. The waypoint goes to the point nearest where it is laid. Rare, and no player has met it.
- *Planned places leaking into today's lines:* the view that planned edits are made in (`try_with_planned_view`) no longer moves waypoints, so nothing leaks.
- *The dot while a move waits:* not in this task, see Left.

## Cases
Radius only on built track (the ends don't move: nearest point). Cut or joined while the move waits (`carry_moves` cuts the planned line, `TrackRemap` the waypoint,
step 4 reads the result). One move group constructed, another waiting (`subset`). Construct of a line alone. Discard (nothing was stored). Two waypoints whose nearest
points swap (both at the first one's place, the line runs). A waypoint past a Terminal stays past it, 5.1 m clear (`CUT_ROOM`), or as near as it was.

## Tests
The branch's `a_waypoint_stays_put_when_its_track_is_reshaped`, under R52 (R25 has its five). Add to it: built track moved 300 m along itself and then a corner
20 m, compared with a station beside the waypoint; a radius alone; reshape, then rail to tram on planned track beside it, then discard, `s` the same to the bit; cut
while waiting, then Construct. No changed expected results are approved.

**Checks:** module tests, `check`, gates, `agent_cargo.py wasm`, then `edit-work.mjs <tree> --saves typical` once and `--saves big` once. One game look: a planned line with a
station and a waypoint, a corner dragged, screenshot. Full Rust and held saves are the landing's. Opus builds, about 50 minutes; Opus reviews the difference from
the branch.

**Docs:** the branch's sentence in `track-and-service.md` ("Constructed track is reshaped the same way"). In `track-rules.md` only code and test columns: no rule is added
or reworded. Changelog, the branch's: "a waypoint now stays where it is when you move its track, instead of sliding along".

**Old saves:** loading moves nothing. A move already waiting in a save puts its waypoints at the nearest point at Construct.

**If it runs late:** land steps 1 to 3 (planned track) and leave step 4 for after 0.6. Either part is right alone.

## Left, for a task of its own after 0.6 (small to medium)
While a move waits, the map puts a waypoint's dot at its share of the piece's length (`wasm/vias.rs:155`, `stopMarkers.ts:1094`). Planned track joined to moved track is drawn
where it will be, so there the dot slides during the drag and goes to its right place at Construct. A waypoint clicked there is also stored by share, so Construct can
put it some way from the click. Both need the same answer in `line_vias` and `put_via_in`: the place on the piece as shown.

## Production files
- `trainworld/sim/src/track/net/move_plan.rs`
- `trainworld/sim/src/track/wasm/move_plan.rs`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/sim/src/track/wasm/vias_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`

## After the plan check (Neon, January 1; notes/T-8366-check.md)

- `waypoints_stay` clamps with `.min(hi).max(lo)`: where two planned joints stand closer than twice `CUT_ROOM`, lo is over hi and the waypoint lands past the upper branch. Take the middle there.
- Ends are read through `planned_at` and `wrap_dx`, so a piece ending at a blueprint joint works too.
- Accepted and written down in the notes: one end dragged along the track and then the other by the same amount before Construct looks like a whole move, so the waypoint moves with it. It stays between its stations.
- A move already waiting in an old save places its waypoints by the new rule at Construct. Opening a save changes nothing.
