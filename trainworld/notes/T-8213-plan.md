# Cable cars: a rounded station, and the wire goes round at the end with the cabins on it (plan, 12-28)

New modes planning session. Task T-8213. **After T-8181** (same files, and it stops the map dropping a cable's close points). From reading master on 12-28; nothing was
run. [R] read in the code, [I] inferred, check first. Drawing only: no rail, price, rule or trip figure moves.

**Anita, 12-28:** "would be nice if the station looked more rounded, its currently a square. also the car turns like not quite in the middle. would rather have it turn past
the middle of the station. would also like the wire to curve around and follow the path of the car. currently the two wires just continue on straight. want them to curve
around a circle into each other, and the car to follow that wire around."

Sketch: `artifacts/trainworld/scratch/t7581/cable/cable-station-2.png` (`loop.py` beside it), the right-hand one. Anita, 12-28, on the first sketch's rounded square (0.6): "maybe like 70% as much rounding as the rounded square."

## Now [R]
- The line's color stops at the platform's middle and the bare wires run on 10 m to the platform's end. The way round is a formula that never leaves the stop: `turnAt` and
  `profileS` (`app/src/map/trainEval.ts`, with their GLSL twins) swing the cabin across at the middle, where no wire is drawn.
- Every station box is drawn by `boxSdf` with square corners.

## 1. The way round, in one place
Past the platform's middle, along the track: **5 m straight on, a half circle from one wire to the other, 5 m straight back.** The wires are 4 m apart (`TRACK_PITCH_M`), so the circle's
radius is 2 m, its far point is 7 m past the middle, and a 3 m cabin on it stays inside the 10 m half platform. The way is `W = 2 * 5 + 2 * pi`, 16.3 m.
- Two constants in `params.rs` beside `CABIN_CREEP_M` (the 5 m; the radius is half the pitch), given to the app in the generated table
  (`app_tables.rs` to `trackSpecs.ts`): the shaders need them when the page loads, before `draw_params` has come.
- **`drawn_phases`** (`service.rs`): the last stop's creep runs from `len - h` to `len + W + h` in place of `len + h`, in the same 60 s: 0.6 m/s, the speed of the creep through a middle stop. The
  timetable, the trip's length and the number of cabins don't change.
- **One function of how far past the end a cabin is**, `roundEnd(past)`, answers four things: where along its run it is drawn, metres ahead of the run's end, the side (1 to -1) and the angle turned:

  | past | along the run | ahead | side | angle |
  |---|---|---|---|---|
  | under 0 | len + past | 0 | 1 | 0 |
  | 0 to 5 | len | past | 1 | 0 |
  | on the half circle, `a = (past - 5) / 2` | len | 5 + 2 sin a | cos a | a |
  | then to W | len | W - past | -1 | pi |
  | over W | len - (past - W) | 0 | -1 | pi |

  The last row matters: on its way back past the middle a cabin is on its run again, so it follows a platform that bends and meets the next trip's start (`h` along) without a jump.
  It replaces `TURN_M`, the arithmetic in `profileS` and `turnAt`, and their GLSL copies. The run has no samples past its end, so `ahead` goes along its last direction.
  **Run 1 comes to its end against the row's direction**: `ahead` is + for run 0 and - for run 1, and the angle turns the matching way. The cabin's heading gets the angle added, so its filled part keeps its place.
- Three places apply it: `TRAIN_VS`, `tripAt`'s `point` (`networkEval.ts`) and **`PROBE_VS`**, which `checkPrecision` (`main.ts`) holds against `tripAt`; without it there the check would report up to 7 m on cabins.
- Picking, the hover, following a cabin and the guard read `tripAt`, `trainFrame` and `profileS`: the check went through each (`pick.ts` and `trainCull.ts` have the margin, `trainGuard.ts` skips cabins). `goneS` stays.

## 2. The wire follows it
- **Two pieces: the 5 m straight, and the half circle.** The straight is the two tracks' own rows carried on, a pair like the rest of the wire. The half circle is **one single stroke** of about 17 points from the end of one wire to the
  end of the other, with a single wire's width. Not the pair narrowed to nothing: a pair's thickness is measured across the track, so the wire would thin out toward the far point [I, from the stroke shader].
  It is 4 m across: 3 to 7 px at zoom 16 and 1 to 2 px at zoom 14 (equator to 60 degrees). Far out it should lie under the merged wire's round end [I]; between, it could show as a small knob. "Check first" looks for that. If it does, hide the half circle below the zoom where the two wires merge.
- **The line** goes round at its last stop at each end, wherever that is (`wasm/polylines.rs`): block (b), which skips a cable
  today, takes it with its window cut at 5 m; the half circle is added after the groups as one more `LINE_STROKE` row without `LINE_PAIR`, with the flags of the row it ends.
- **The bare wire** goes round at a station with nothing beyond it, and no longer runs on to the platform's end. A cable's end with no station, and a middle station, stay as they are. Its two drawn rails end at 5 m, and the half circle goes in
  the piece's own list of extra strokes (`LanePoints.more`, `networkEdges.ts`), its points from the same function in the simulation. The rails the simulation works with stay whole. If a line ends at a middle
  station its color goes round there and the bare wire runs on.
- One function in the simulation gives the half circle's points for both, from the two constants. T-8181's rule keeps them all.
- Colored, bare, planned, selected and dimmed alike. Zoomed out, the two wires merge as they do now.
- The simulation's rail, the platform and the station's length stay straight.

**Check first:** part 2 for one end, one picture at zoom 14, 15, 16 and 18. If the half circle doesn't meet the wires, or still shows as a knob further out once hidden below the merge, stop and report with the picture.

## 3. The rounded station
- A cable car station's box has rounded corners, **0.42 of its half width** (70% of the first sketch's 0.6). All cable stations, middle ones too.
- One flag beside `ST_TRAM` in `stationGeometry.ts`, set from the station's own track kind (never its size), and one function for the corner, 0 for every other station.
- Every place that draws or measures the box takes it: `boxSdf` in the station shader (rim, white, waiting riders); the selection's outline (`SEL_FS`), whose packed shape is full, so `drawGlow` (`rendererDraw.ts`) gets one more
  texel; `CUT_FS` (`demandOverlay.ts`); the hover; `stationShape` and `stationPath` (`stationGeometry.ts`: straight segments today, rounded corners now), so the ghost and the move preview (`movePlan.ts`) follow.
- The flag goes wherever `ST_TRAM` does: `networkStations.ts` 593's mask, `lineAhead.ts` 311, `stationAhead.ts` 63. Without it a station would flash square for a moment after a click.
- **No gray platforms in a cable station**, on the map or in the ghost: Anita, 12-28, "i also think the "gray "platforms' are a bit ugly and we can maybe just drop them." The strips are left out where they are made (`networkStations.ts`, `stationTool.ts`
  609), by the same flag; the platforms themselves stay in the simulation. Clicking may keep the square.
- **No gaps in the outer wire at a sharp turn, at a station or a tower** (12-29, from `bent.png`: dashed at zoom 17 on a right angle, a line pinched at 19). The curve has too few points: `render_chainages` (`geom.rs` 854) steps
  `sqrt(8 * radius * 0.05)`, 1.1 m or 21 degrees on a cable's 3 m, and the wire 2 m outside it is drawn piece by piece, so each step leaves up to 0.7 m open. On a curve under 10 m radius (only cables have those) the step is at most
  0.08 of the radius (about 20 points in a right angle). Points only, no shader change. If it needs one, leave it and report.
- **Every cable station is the same rounded square, also where the cable turns in it** (12-29, from the builder's pictures: the box followed the bend and came out with a notch and a pointed corner, at zoom 14 too).
  Its middle is the platform's middle and it points from one end of the platform to the other; the wire turns inside it. A platform is always 20 m, so a turn and the half circle fit. One helper in
  `stationGeometry.ts` takes a `PlatformShape` and gives it back straight (`phi` 0, no `pts`), used by the look wherever a cable box's shape is made: `networkStations.ts` (built and planned), `movePlan.ts`, the ghost in
  `stationTool.ts`. Only the drawn box: the platform in the simulation, the wires and the cabins keep the bend.
- The waiting room joins at the middle of a side, which stays straight. Zoomed-out dots stay.

## Not done, and why
- Cheaper cables in hills: Anita asked and took it back the same evening ("lets not do the -0.1x thing").

## Tests
- Extend `t7883_cabins_go_round_at_both_ends` (`wasm/tests/fleet_tests.rs`, R115): the drawn way ends at `len + W + h` and the next trip starts there, `h` along the other wire. **Its expected `len + h` changes, approved by this plan.** And: the half
  circle's points start and end on the two rails, 5 m past the stop, and lie 2 m from its middle.
- Extend `app/src/map/networkEval.test.ts`: the TS and GLSL `roundEnd` agree at every row of the table; `roundEnd` goes round the same circle within 0.05 m; for both runs, on a straight and on a bent platform, no jump in place or heading over a whole turn into the next
  trip (under 0.3 m between two steps of 0.25 s). So the cabin is on its wire, each side held to the same two constants.

## Done when
Budget row: App logic, with the Rust tests for the drawing rows; no benchmarks. `agent_cargo.py test --full`; `agent_cargo.py test write_track_specs --ignored`; `agent_cargo.py wasm`; `npm --prefix trainworld/app run check`;
`npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts`, the same for `src/map/stationWidth.test.ts`; `node trainworld/checks/gates.mjs --change feature`.
One game run on a new game, a cable of 3 stops with a line on it and one without, drawn the player's way: an end station at zoom 14, 15, 17 and 19 with cabins on the loop, a middle station, a planned one, one selected, dark theme, the ghost (no gray platforms in any), and `checkPrecision`'s figure.
If it doesn't show in 2 runs, stop and report the shape you need.

Docs: `ui-map.md` "Cable cars" (where a cabin turns, the round station), `track-and-service.md` "A cable". No text a player reads. No changelog line: cable cars are new in 0.6.

## Production files
- `trainworld/sim/src/track/params.rs#CABIN_CREEP_M`
- `trainworld/sim/src/track/service.rs#drawn_phases`
- `trainworld/sim/src/track/wasm/polylines.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/sim/src/track/wasm/snapshot.rs#*`
- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*`
- `trainworld/app/src/map/networkEdges.ts#*`
- `trainworld/app/src/map/rendererDraw.ts#drawGlow`
- `trainworld/app/src/map/lineAhead.ts#*`
- `trainworld/app/src/map/stationAhead.ts#*`
- `trainworld/app/src/map/trainEval.ts#*`
- `trainworld/app/src/map/networkEval.ts#*`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/stationGeometry.ts#*`
- `trainworld/app/src/map/stationTool.ts#*`
- `trainworld/app/src/map/networkStations.ts#*`
- `trainworld/app/src/map/rendererSelect.ts#*`
- `trainworld/app/src/map/demandOverlay.ts#*`
- `trainworld/app/src/map/movePlan.ts#*`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/track-and-service.md`

## The check's points (notes/T-8213-check.md)
All taken but one: it asked for the line's half circle as a paired row that narrows, so that it merges far out. That thins the wire at the far point; a single stroke does not. "Check first" in part 2 looks at exactly that.

VERDICT: simplest
