# Shift+click through a station starts the next leg at the wrong end (2027-01-01)

A real fault in the game, not the test's doing. Old: the same code is in 0.5.2.1. It can wait for the next update.

## Cause (read in the code, and seen in the game)
1. A route end on a station is moved off the platform to a junction or track end on the side the track comes from:
   `branch_end` in `sim/src/track/wasm/draw.rs`, called for both ends in `route_op_as` (`wasm/route.rs`). Right for that leg.
2. `route_op_as` then sets `self.route_end = rb.node`: that near junction. **This is where the station is lost.**
3. `clockEdits.ts` `case "route"` returns it, `clockRunEnds.ts` keeps it per edit, and `goOn` in `app/src/map/trackDraw.ts`
   starts the next leg at "the end of edit N" (`endOf`), so at the near junction and not at the station clicked.
4. The next leg runs through `branch_end` too, from a plain joint. That slides past a platform only when the joint is
   strictly within 5 m of it (`hit_on_edge`, `PLAT_TURNOUT_CLEAR`). The joint here is at 5 m or further (a new station's
   track runs 10 m past its platform), so it stays, and the leg runs back over the platform.

Two drags differ because the second click snaps to the station's own node, and `branch_end` then picks the side the
next point is on.

## Tried in the game (8800's build, new San Francisco game, own headless browser)

Station B's track runs from its west end W to its east end E. "Leg 2" is the leg leaving B.

| Case | Leg 2 starts at | |
|---|---|---|
| A, Shift+B, C, west to east, double, blueprint stations | W, 829 m | wrong |
| The same as two drags | E, 609 m | right |
| C, Shift+B, A, east to west | E, 1,082 m | wrong |
| A, Shift+B, C with the harness's `tracks: 1` (pieces laid had 2 tracks); again with stations built | W, 829 m | wrong |
| Free point, Shift+station in the middle of a 1.6 km track, free point | the near junction | wrong |
| Keep placing on, no Shift, click A then B | the run ends at B | no fault |

Real network, roads and beside-track snaps were off in the run where I read them (built stations). I did not redo the line
orders; the helper's two line results fit this track, where a train from A to C leaves it before B's platform.
Scripts and pictures: `artifacts/trainworld/scratch/diag-chain/` (`s5.png` is the first case, `s7.png` the long track).

## Who meets it
- Anyone who holds Shift on a station and goes on to the other side of it. Direction, blueprint or built made no difference.
- The game teaches it: the controls list (? in Settings) says "Shift click: Place track and keep drawing".
- Without Shift, a click that joins track ends the run even with keep placing on (the default). Touch has no Shift. Both are
  safe by the code.
- Not met when the next leg leaves on the side it came in on: the near junction is then the right one.

## Since when
- `branch_end`, `locate_or_stop` and `goOn` are identical in 56ff0943c (0.5.2.1), and it sets `route_end` the same way.
  Read, not run there.
- Starting the next leg at the last route's end node dates from a07ca5893 (2026-10-15), when Shift runs came in. T-4214
  (4a2ab2d37, 2026-11-25) changed when the leg is sent, not where it starts. I did not check when the result first went wrong.

## The rule
A run going on from a station starts as a click on that station does: past the platform, on the side the next point is.
No row of `docs/track-rules.md` covers it (R122 is about clicks near junctions). `docs/ui-building.md` says it for a first
click ("From a station") but says of a Shift run that it "carries on from the join", which is the fault in words.

Same fault, by reading only: every kind drawn with the track tool (tram, high speed, busway), real network and street snapped
runs (`snapReq` sends the same start), a Shift+click on the platform away from the station's middle, one-sided platforms.
Cable: not worked out, its snap differs. Not affected: a Shift+click on plain track or a junction away from stations (the
join is the right start), buses and ferries (own tools, no `endOf`).

## Smallest fix (not written or tried)
- `branch_end` also returns the station it moved off, its early returns included; `route_op_as` keeps "where a run goes on":
  that station, else `rb.node`. Leave `route_end` as it is: many Rust tests and `service.rs` build on it.
- Files: `sim/src/track/wasm/draw.rs`, `wasm/route.rs`, `wasm.rs` (one field, one getter), `app/src/workers/clockEdits.ts` (one line),
  the two paragraphs in `docs/ui-building.md`, a new row in `docs/track-rules.md`.
- Fixing only `goOn` (the station, when the snap is its node) is smaller but misses clicks elsewhere on the platform.
- Risk: low to medium. It only changes legs after a Shift+click on a station, but it is shared drawing code and needs a WASM
  build. Watch: the ghost before the answer, Backspace, a refused leg, and a next leg on the same side (by the code it finds
  the old junction again, within `JOINT_SNAP`, 8 m).
- Test: a Rust one beside `branch_off_a_station` (`wasm/edit_table_tests.rs`): route into a station, route on from where the run
  goes on, in both directions; the second must leave past the far end. Existing tests chain on `route_end` and never ask this.
- Today: possible, but I would not put it in tonight's cut. It is old, and two separate drags avoid it.
- Open: why a leg laid over the station's own track isn't refused as an overlap. I didn't look into it.
