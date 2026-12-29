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
- Two constants in `params.rs` beside `CABIN_CREEP_M` (the 5 m; the radius is half the pitch), given to the app the way it gets the others (`draw_params` or the generated table).
- **`drawn_phases`** (`service.rs`): the last stop's creep runs from `len - h` to `len + W + h` in place of `len + h`, in the same 60 s: 0.6 m/s, the speed of the creep through a middle stop. The
  timetable, the trip's length and the number of cabins don't change.
- **One function of how far past the end a cabin is**, `roundEnd(past)`: metres ahead of the run's end, the side (1 to -1), and the angle turned (0 to 180 degrees). Straight, then ahead `5 + 2 sin a` and side `cos a`,
  then straight back. It replaces `TURN_M`, the arithmetic in `profileS` and `turnAt`, and their GLSL copies; `profileS` answers the run's end while the cabin is past it. The run has no samples past its end, so
  the place is its last point carried on along its last direction. The cabin turns with the wire (its angle is added to its heading), so its filled part keeps its place.
- Picking, the hover, following a cabin and the guard read `tripAt`, `trainFrame` and `profileS`: list each reader and say it was checked. `goneS` stays.

## 2. The wire follows it
- Each of the two wires gets the 5 m and its half of the circle; the two meet at the far point with the round caps every stroke has. So each stays its own track's row and no new kind of stroke is needed [I].
- **The line** goes round at its last stop at each end, wherever that is (block (b) in `wasm/polylines.rs`, which skips a cable today: "nothing of the line lies beyond it").
- **The bare wire** goes round at a station with nothing beyond it, and no longer runs on to the platform's end. A cable's end with no station, and a middle station, stay as they are. If a line ends at a middle
  station its color goes round there and the bare wire runs on.
- The same `5` and radius, from the same constants. About 8 points to a half circle, kept by T-8181's rule for a cable's points.
- Colored, bare, planned, selected and dimmed alike. Zoomed out, the two wires merge as they do now and the round goes with them.
- The simulation's rail, the platform and the station's length stay straight.

**Check first:** part 2 for one end, one picture at zoom 14, 16 and 18. If the pair's own drawing pulls the half circles apart or doubles them, stop and report with the picture.

## 3. The rounded station
- A cable car station's box has rounded corners, **0.42 of its half width** (70% of the first sketch's 0.6). All cable stations, middle ones too.
- One flag beside `ST_TRAM` in `stationGeometry.ts`, set from the station's own track kind (never its size), and one function for the corner, 0 for every other station.
- Every place that draws or measures the box takes it: `boxSdf` in the station shader (rim, white, waiting riders), the selection outline, `demandOverlay.ts`, the hover, the ghost while placing (`stationShape`,
  `stationTool.ts`), the move preview (`movePlan.ts`). The pale platforms inside are cut to the white shape, or their corners would cross the rim. Clicking may keep the square.
- The waiting room joins at the middle of a side, which stays straight. Zoomed-out dots stay.

## Not done, and why
- Cheaper cables in hills: Anita asked and took it back the same evening ("lets not do the -0.1x thing").

## Tests
- Extend `t7883_cabins_go_round_at_both_ends` (R115): the drawn way ends at `len + W + h` and the next trip starts there, `h` along the other wire. **Its expected `len + h` changes, approved by this plan.**
- `networkEval.test.ts`: the TS and GLSL `roundEnd` agree; no jump in place or heading over a whole turn into the next trip (under 0.3 m between two steps of 0.25 s).
- In one test over both: at every point past the end the cabin's middle is within 0.05 m of its wire.

## Done when
`agent_cargo.py test --full`; `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; the tests above; `node trainworld/checks/gates.mjs --change feature`. One game run: pictures of an end station at zoom 15, 17 and 19 with cabins on the
loop, a middle station, a planned one, one selected, dark theme, and the ghost. No benchmarks.

Docs: `ui-map.md` "Cable cars" (where a cabin turns, the round station), `track-and-service.md` "A cable". No text a player reads. No changelog line: cable cars are new in 0.6.

## Production files
- `trainworld/sim/src/track/params.rs#CABIN_CREEP_M`
- `trainworld/sim/src/track/service.rs#drawn_phases`
- `trainworld/sim/src/track/wasm/polylines.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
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
