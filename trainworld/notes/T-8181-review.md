# T-8181 and T-8232-d: Opus's and Neon's reviews (12-29)

## What to do (orchestrator)

**T-8181**, on claude/t-8181:
- Opus 1: whichever corner of a tower's turn is grabbed, the tower moves; where none can move (a station's end), the rest of that end's corners go. Rows for the last corner at 90 and 150 degrees.
- Opus 2: corners grouped by the turn they belong to; an old wide curve still gets one tower (a row).
- Opus 3: yes, please, if it is as simple as it reads: a cable tower's heading is always midway between its two wires, on every edit, with no old heading kept. It replaces the special cases instead of adding one, and Anita asked for "perfectly straight". Say what it does to a tower at a station. If it grows beyond an hour, leave it and say so.
- Opus 4: as planned, leave.

**T-8232-d**, on claude/t-8232-d: Opus 1, `Circuit::insert_stop` with the waypoints counted before the pass, no guess by distance; the `A C A` row with a waypoint on the loop in the second lap.

## t8181-opus

I read the diff against master's code and ran nothing. `claude/t-8181` isn't in this clone, so line numbers are for the branch's files, worked out from the diff.

**To fix**

1. **At a sharp tower, only one of the two corner squares moves the tower; dragging the other is mostly refused.** `sim/src/track/wasm/edits.rs:574-583` and `:649`.
   - **Where:** a turn of about 90 degrees or more is drawn as two corners (`tangent_arc`, `stroke.rs:899`), so the selected piece shows two squares a few metres apart. `grabbed` is meant to let either one stand for the tower.
   - **Cause:** it passes the grabbed corner to `free_joint`, whose `straight_joint` (`net/rail_end.rs:310`) needs the tower within 0.05 m of the line from that corner to the neighbouring piece. The second corner is about 1.8 m off at a right angle, so no tower moves.
   - **Then:** `turn_at_ends` sees one corner changed and keeps both. The first keeps its 3 m curve on a leg of about 1.25 m, so it only has room for a turn of up to about 53 degrees.
   - **Player sees:** "The curve is too tight" on most drags of that square, or a second tower appearing on a gentle drag. The square beside it moves the tower normally.
   - **At a station's end** no tower can move, so dragging either square of such a turn leaves the other one stranded by the station. That gives the same refusal or a doubled-back wire.
   - **Fix:** look the joint up with the corner next to the tower (`old[0]` or `old[last]`), whichever was grabbed, and move the node by the grabbed corner's drag. Where no tower can move, drop the rest of that end's corners.
   - **Test gap:** `fleet_tests.rs` drags only `pis[0]`. Add the last corner of the turn at 90 and 150 degrees.

2. **On a span under about 40 m that turns at both ends, the towers are drawn in the wrong place.** `sim/src/track/wasm/snapshot.rs:300-318`.
   - **Cause:** corners less than 40 m apart still count as one bend with its tower at the midpoint. That suited wide curves. Now the two corners sit at the two ends with straight wire between.
   - **Player sees:** one tower halfway along the straight wire and none at the two bends. If one end was dragged, that end can have its tower while the other bend has none.
   - **How to get there:** drag a tower close to its neighbour, since dragging now lays both ends of each piece again. Closing a short span onto a cable end that faces another way also does it.
   - **Fix:** group corners by the turn they belong to (`turns_of`, 1 m gap), not by 40 m. Old wide curves would need a check that they still get one tower.

**Not blocking**

3. **A dragged tower, and the towers either side of it, can turn one way and then back.** `edits.rs`, `moved_by_inner` and `turn_at_ends`; `snapshot.rs:932`.
   - **Cause:** each tower keeps its old heading. If a neighbour bent 5 degrees left and the new wire arrives 20 degrees off, it turns 20 right and then 5 left.
   - **Player sees:** a wiggle of a metre or less, with the thick blocks slightly off the wire, because they are drawn for one plain bend. The note only mentions this for hard drags of the tower itself, but small drags do it to neighbours too.
   - **On the edge:** a simpler model would give a cable tower the heading midway between its two wires on every edit, so there would be no old heading to work around. It changes both neighbours on each drag, so I wouldn't hold this up for it.

4. **Slight bends cost the full slowdown.** `geom.rs:207`. Any turn over 0.017 degrees holds cabins to 6.5 km/h, so a tower clicked one degree off straight costs about the same 3 s as a right angle. The plan accepts this. The speed limit is right, and a dragged tower's two arcs touch, so cabins slow once.

**Checked and fine**

5. **Other modes:** every new branch depends on `corner_radius`, which only the cable has. `lay_radius` returns its input for the rest, `fresh_leads` makes the same call as before, and the 8 m point rule changes only for strokes with the cable look.
6. **Old saves:** nothing is laid again on load, and 2.5 m refuses nothing that 12 m allowed. Dragging a tower straightens the pieces it touches, wide curves included. That differs from the plan, but it is what Anita asked for. Undo restores all of it as one edit.
7. **Second cable at a middle station (T-8219):** its new end is a free end on another level, so no corner is laid there and its towers are worked out separately.
8. **Cost and price:** still US$10M per km by length, so a tighter corner changes the price only by the few metres of length. Station price and upkeep are untouched.

VERDICT: FIX 1, 2

## t8181-neon

1. **Simpler code (app side):** Keeping the 0.1 m cable threshold in one place (`StrokeBuilder.add` in [trackStrokes.ts], diff L809) and widening `a_style` from `vec3` to `vec4` ([gradeMarks.ts], diff L178/L389) instead of adding a new attribute or shader is the simplest model; no derived fixups or extra stages on the app side.

2. **Strokes:** [trackStrokes.ts] (diff L809) uses `CABLE_MIN_SEG_M` (0.1 m, [networkTypes.ts]) whenever `(flags & F_LOOK) === F_CABLE`. All `MIN_SEG_M` callers for cables ([networkEdges.ts], [networkLines.ts], `strokesFromRows` in [trackStrokes.ts]) pass `F_CABLE`, and preview/ghost builders already use `minSeg = 0`. A player sees bare cable wires, casing, lines, and previews hug every 3 m bend cleanly instead of cutting chords across towers.

3. **Tower blocks:** `MARK_STRIDE` 8 ([markData.ts]) and 7-float tower rows ([clockMain.ts], [networkMarks.ts]) feed `wireAt` in [gradeMarks.ts] (diff L239-286). The heading/left-turn sign (`q.y` flipped on `v_s.z < 0`, center at `(0, -bend.y)`), pixel-radius scaling (`v_s.w * u_tower.x / LANE_M`), quad bound (`rq = 2.0 * r + 2.0`), and rounded-box SDF at small `u_tower.x` all check out; all `MARK_STRIDE` readers and `marks.push` sites match 8 floats. A player sees slim guide blocks centered on both wires through any bend (3 m new or 33 m old saves), rotating properly with the map.

4. **Picking and hover on a cable:** [pick.ts] (`topSeg`) reads the retained 0.1 m corner segments from `n.track.seg` and `n.lines.seg`, `M_TOWER` stays in `M_NO_PICK` ([markData.ts]) so `markAt` ([gradeMarks.ts]) never steals clicks/hovers from the wire or node handles, and [rendererHidden.ts] copies all 8 floats. A player's pointer hits and hovers the cable right along its tight bend.

5. **A dragged tower:** After dropping a dragged tower, `turned_joints` (diff L2693-2718) merges the two adjacent turns into one tower at the combined midpoint with combined half-turn and `long.r`, so the player sees one tower with blocks following the turn rather than two towers a metre apart. (Pre-existing, not a T-8181 regression: while dragging, `dragTrack` in [trackStrokes.ts] used by [nodeDrag.ts] floors at `TRACK_SPECS.regular`, drawing thick rail preview strokes instead of cable wires, and a refused drag at [nodeDrag.ts] / [edgeEdit.ts] omits `spec` so `describeIssues` falls back to regular's 25 m in Select tool.)

6. **The refusal text's number:** `TRACK_SPECS.cable.minRadius` is `2.5` ([trackSpecs.ts]); [issues.ts] formats it with `length()` ([format.ts]), so a player sees `"3 m"` / `"10 ft"` in the refusal (matching the 3 m lay radius), while the modes sheet ([modeFigures.ts]) uses `shortLength()` ([format.ts]) and shows `"2.5 m"` / `"8 ft"`.

7. **Other modes drawn exactly as before:** `StrokeBuilder.add` only lowers `ms` when `(flags & F_LOOK) === F_CABLE`, `GRADE_MARKS_FS` only reads `v_s.zw` inside `shape == M_TOWER`, and [trackSpecs.ts] only edits the `cable` row. A player sees no change to any other mode's strokes, marks, or radii.

VERDICT: PASS

## t8232-d-opus

I only read the code and ran nothing. Line numbers for new code are lines in `t8232-d.diff`. The rest are in `.tw-trees/t8232/trainworld/sim/src/track/`, which still holds the earlier try.

**1. FIX: a waypoint on the loop can end up on the wrong side of the new homebound stop.**
- **Shape:** Exact `A C A` where the second lap also stops at C on the way out. A right-click loop gives this, because `lap_stops` keeps only the first of two passes in a row. The second lap has a waypoint on the loop, and the player clicks D between C and the loop.
- **Why:** `lap_passes` knows from the route that D's homebound pass comes after the waypoint. `stem_stops` keeps only the hop, side and platform (diff:619-624). `put_in_laps` (diff:584-588) then lets `place` guess the waypoint's side by straight-line distance (`circuit.rs:509-528`).
- **The guess is wrong here:** on a straight stem, putting the waypoint between D and A always adds less than putting it between C and D, by |CW| + |CA| - |WA|. The second lap becomes C, D homebound, waypoint, A. The train has already been round the loop when it reaches D, and must then reach the waypoint again.
- **What a player sees:**
  - If any such route exists, it is taken with no comparison (diff:489-492), and the second lap makes a long extra trip.
  - If none exists, the old choice runs and both laps stop on D's outbound platform again.
- **Before this commit:** D was outbound in both laps, which fits the guessed order, so the detour is new.
- **Fix:** have each pass also carry how many of its hop's waypoints come before it, and insert with `Circuit::insert_stop(run, hop, slot, stop)` (`circuit.rs:337`), which already takes that number. That removes the guess for both laps. Add the `A C A` row with a waypoint on the loop in the second lap.

**2. Passes instead of hops is right in the shapes without waypoints.**
- **Lap 0:** an unpinned stop is made at the first pass in its hop, which is the pass wanted.
- **Lap 1:** the last pass is either alone in its hop or pinned by its side.
- **Second lap with C homebound:** both passes of D fall in the hop A to C, and the pin still picks the homebound one.
- **Station in one of the hop's end stops:** still skipped, as before.
- **One-way station:** passes on the wrong side are filtered out, so it still counts once per stem trip.

**3. The stored platform is safe for saves, later edits and a shared platform.**
- **Saves:** Exact pins every stop once it is routed (`runs.rs:1019-1025`), so this pin is stored like any other and needs no new save field.
- **Deleting or adding stops:** taking C off, or putting K back, leaves D homebound.
- **Moving D:** it behaves like any other pinned Exact stop.
- **One platform for both directions:** the two stops share a platform key but differ in arrival side, and `stand_on` checks the side (`runs.rs`, `p_side`). The homebound stop can't be made on the way out. The duplicate check counts each lap separately, so it doesn't refuse the click.

**4. Turning Exact off loses the homebound stop, but this is an older fault and doesn't block.**
- **Why:** `set_line_exact` unpins every stop (`wasm/lines.rs:146-152`). The next settle, or the next load (`world/load.rs:520`), puts D at the first pass in its hop.
- **What a player sees:** both laps stop on D's outbound platform, and turning Exact back on doesn't restore the other one.
- **Already there:** a homebound platform picked by hand does the same, and so does C in the new test once K is off. It contradicts that function's comment, "changes no run", so it deserves its own task.

**5. Nothing else changes, apart from one intended effect.**
- **`path_stands`:** gives the same answer as before.
- **`loop_lap_insert`:** picks the same hop.
- **`lap_places`:** only its arguments are reshaped.
- **`stem()`:** worked out once per `StopPlaces`, so a hover does no extra walks.
- **Platform clicks:** a click on D's platform in `A C A` no longer offers to restart the loop at D (diff:357). That matches the rule for other stem stations.

VERDICT: FIX 1

