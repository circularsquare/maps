# T-8668: track continued through a station starts at its far end

Plan, 2027-01-01. Cause, cases tried and who meets it: `notes/diag-track-chain-2027-01-01.md` (read it first; "Smallest fix" there is this plan).

**For 0.6 if it is clean by the cut this afternoon, otherwise right after.** An old fault (0.5.2.1 has the same code), so small and safe comes before quick.

## Rule
A run that goes on from a station starts as a click on that station does: past the platform, on the side where the next point is. A run that goes on from plain track or from a junction away from a station starts at the join, as today.

Proposed row for `docs/track-rules.md` (R125, waits for Anita's OK on the wording; the code doesn't): "Track you continue from a station (Shift+click) leaves it on the side you go on to, as if you had clicked the station."

## Change
1. `branch_end` (`wasm/draw.rs`) also returns the station it moved the end off, its early returns included.
2. `route_op_as` (`wasm/route.rs`) keeps "where a run goes on": that station, else the end node as today. `route_end` keeps its meaning: many tests and `service.rs` build on it. The two values are set together by one small function, called everywhere `route_end` is set after a drawn piece: `route_op_as` and `drawn_single` (crossovers and merging ends, which never pass through `route_op_as`; no station there, so the run goes on from the end node). So no path can leave an old value behind.
3. One getter in `wasm.rs`; `clockEdits.ts` `case "route"` hands that value on in place of `route_end`. `clockRunEnds.ts` and `goOn` stay as they are.
4. The next leg goes through `branch_end` from the station's node, the path two separate drags take today. No new side-picking code.
5. `docs/ui-building.md`: "carries on from the join" says the rule above.

Every kind drawn with the track tool shares this (tram, high speed, busway, snapped runs). Say in the report whether cable does, and what it does then. Stops and waypoints are not touched.

## Watch
- The ghost of the next leg starts at the clicked station until the sim's preview lands, then at its far end: the same as after a fresh click on a station. Leave that as it is.
- A far end without room is now refused, as two drags are, where today a leg was laid over the platforms. The refusal and its text are the existing ones.
- The same side on a built piece: a node a hair behind the start could be missed (`0.0..JOINT_SNAP`, `wasm/stroke.rs` 584-590) and the piece split 5 m further out. Test it; if it happens, two drags do it too: report it, no mend here.
- Backspace and undo in the middle of a run; a leg that is refused, then another try.
- The next leg on the side it came in on: starts at the near junction, as today (within `JOINT_SNAP`).
- A station of one platform side, a terminal (bay) station, and a station in the middle of a long track.

## Proof
- A Rust test beside `branch_off_a_station`: route into a station, go on from where the run goes on, both directions; the second leg leaves past the far end and no piece lies over the platforms. It fails before the change. A second one: a Shift+click crossover right after a leg into a station, then on: the run goes on from the crossover's end.
- One game run with Shift+click: west to east and east to west (`artifacts/trainworld/scratch/diag-chain/` has the scripts), with a picture of each; then the same with an undo in between.
- `agent_cargo.py test --full` and held saves at the landing (sim/). No edit-work count: no edit does more work.
- One raw changelog item, no new text.

## Production files
- `trainworld/sim/src/track/wasm/draw.rs`
- `trainworld/sim/src/track/wasm/route.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/docs/ui-building.md`
- `trainworld/changelog/next.json`
