# T-8633: a waypoint's dot and click use the track as shown while a move waits

Rewritten January 1 after Neon's check (`T-8633-check.md`), which is right on both faults; read again in the code, nothing run. On top of T-8366 in `.tw-trees/t8366`.
**Recommendation: leave it open until a player meets it.** It is now medium, not small: the click needs a new save block. The dot alone would mislead, so it can't go first.
If it is built: after 0.6, one landing, Opus.

**What a player sees.** They edit a line that waits for Construct, on track with a move waiting. The line and its stops are drawn where Construct will put them.
- *Built track that moves:* the waypoint's dot stays on the old track, off its line by the whole move, and a click on the drawn line misses.
- *Planned track joined to it:* the dot slides along the track, and a waypoint clicked there goes somewhere else at Construct (about 43 m on 1 km with one end moved 300 m sideways,
  hundreds of metres where a corner drag made it longer).

**Cause** [read]. `line_vias` gives a share of the laid piece; `placeVias` (`stopMarkers.ts:1094`) puts it on the points drawn now, and `trackPoint` picks on the same. Stops have `placeOf`.

**The rule, the one stops have.** While a line waits for Construct, its waypoint is shown where Construct puts it, and one clicked on the track as shown goes there.
No row in `track-rules.md` changes.
**What was wrong in the first plan**
- *Halving over the laid length:* a straight piece made 1.6 km from 1 km has no laid point that Construct carries past 1 km, so a click at 1.3 km has no answer. On curves the nearest
  point can also jump. No stored laid place can hold every click: the planned place itself has to be kept.
- *Planned places in `this.vias`:* deleting or dragging sends that list as what the player saw, and `placeNow` (`exactRows.ts:98`) looks for the same share (within 0.01) in the line's row,
  which is laid. A moved one isn't found and the click fails.

**Why not the dot alone:** on moved built track the dot would sit on the drawn line but could only be dropped on the old track. On planned track a click or drop would jump away at once.
Today's picture is wrong but at least agrees with the click.

## Change
1. **Kept places.** `MovePlan` gets `vias`: (line, the waypoint's laid `TrackSpot`) -> metres along the piece as planned. Written only by a click or drop on a piece the plan changes.
   It is in the plan, as `anchors` is, so undo, discard, switched-off groups and a partial Construct can carry it with its piece. Unlike a station a waypoint has no id, so:
   - its laid place is the nearest laid point to the click (less the step of a piece moved whole), on the same side of the same stations, and never one that line already uses there;
   - `groups_where`, `prune`, `carry_moves` and `net/append.rs` must handle it. An entry whose waypoint is gone is dropped. A cut or join of its piece drops it too, and the
     waypoint then goes by T-8366's rule: never past its stations, but not exactly where clicked.
2. **Construct.** T-8366's `waypoints_stay` takes the kept place where there is one, else the nearest point as now, with the same clearances.
3. **A second drag before Construct.** `merge_op_into_plan` carries a kept place to the nearest point of the newer planned shape, as it does for stations.
4. **The dot.** `move_plan_rows` adds a part read in `in_move_layout`: line, place on the line (`n`), x, y for each waypoint of a waiting line on a changed piece. Find lines by
   the pieces of their waypoints, not by `lines_over`, which misses a line with no route; such a line counts as waiting when that piece isn't built.
   `this.vias` stays laid. `placeVias` alone puts the dot at (x, y), as `placeOf` does for stops. After a drop, show the drop's place until the next rows.
5. **The click.** Waypoint picking alone uses `plannedMap` for a waiting line; `trackPoint` is shared with `trackReach.ts:40`, so pass the map in. `platformTrack` (`stopMarkers.ts:1281`)
   sends the station's planned share then, not its laid one. The edit says which shape `at` is along, so the sim never guesses.

**Save format: yes, it changes.** `LMP1` has no room at its end, so this is a new block with its own `sim/save-levels/T-8633.level`. Written only when there are kept places, but the level
goes up for every save, and an older build refuses a save from a newer one. So it goes in an ordinary release, never a hotfix someone may roll back.
**Old saves:** they load the same; a waypoint stored before by share has no kept place and goes by T-8366's rule.

**Cases:** lengthened piece clicked past its laid length; two waypoints past it; a piece moved whole; group off; discard, then another move; Construct of one group; delete and drag of a moved dot;
a double click; line deleted while waiting; no route; blueprints hidden; undo and redo over each.

**What else could move:** nothing for a running line, a route or a figure. Without a waiting move, `vias` is empty and no code runs.

## Check
- `vias_tests.rs`: a 1 km piece made 1.6 km, clicked at 1.3 km, is at 1.3 km after Construct (1 m), and again after save and load, and after a second drag at the nearest point. Discard leaves no entry.
- `exactRows`/`placeNow` unchanged; one game run: drag the dot on the drawn line, delete it, screenshot. Save checks (`held-saves`), typecheck, WASM, gates.
- Strings: none. Changelog: one line. No changed expected results are approved.

**Smaller choice, if only the picture matters:** none found that holds. Searching for the laid place that lands nearest the click needs no save change, but clicks on lengthened track still snap back.

## Production files
- trainworld/sim/src/track/net/move_plan.rs, trainworld/sim/src/track/net/append.rs
- trainworld/sim/src/track/wasm/move_plan.rs, trainworld/sim/src/track/wasm/vias.rs, trainworld/sim/src/track/wasm/vias_tests.rs
- trainworld/sim/src/track/save.rs, trainworld/sim/src/track/save/blocks/late.rs, trainworld/sim/save-levels/T-8633.level
- trainworld/app/src/game/types.ts, trainworld/app/src/workers/protocolEdits.ts, trainworld/app/src/workers/clockEdits.ts
- trainworld/app/src/map/movePlan.ts, trainworld/app/src/map/stopMarkers.ts, trainworld/app/src/map/lineTool.ts
