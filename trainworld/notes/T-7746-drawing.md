# Drawing batch: families, best first

Read from the code of 2026-12-24. Nothing was run. All line counts are guesses.

## 1. single-meets-double: the sim's "slide to the middle" column (NEW, on no list)

- Fixes: T-7025 here. Its follow-ups outside this batch: T-7087, T-7147, T-7156, T-7183.
- Now: the sim sends `shared_mid` with every drawn line point, how far a single track must slide to meet the middle of a
  double. Only the old drawing's rail offset reads it. The new layout has its own rule (`sim/src/track/places/near.rs`
  `ease_onto_doubles`, `table.rs` `lift_px`) and never reads the column.
- Rule: a point where ends meet has one place, and every end eases to it. Already in `places/near.rs`.
- Out: `track/drawn.rs` (`SharedMid*`, `end_double`, `double_mid_from`, `end_meets_multi`, `base_shared_mid`,
  `shared_mid_with` and helpers) ~230; `wasm/polylines.rs` pair targets ~80; app `mid` in `railPolylines.ts`,
  `networkLines.ts` (`samplePairLane`, `sampleAlong`, part of `windowPoints`) ~100; tests ~500. In: ~0. One number fewer
  of the 7 sent per point.
- T-7302's delete list (`trainworld/notes/T-7302-build-plan.md`, `trainworld/notes/T-7425.md`) names no Rust at all.
- Player notices: nothing once the new drawing's rows are in.
- Breaks a naive merge: before the first layout arrives, or if it fails, lines have no rows and singles would meet doubles
  with a gap. Also `?places=0`. Odd shapes the new rule must hold: a crossover between two doubles (T-7087), joints with
  three or four tracks (T-7156, T-7183). Real place: Great Wilson Street, Leeds.
- Held today by: `polylines_tests.rs` t7025, t7087, t7147, t7156, t7183 (old side); `places_tests.rs` and the
  `drawnJoinBreaks` check in `workers/clockInvariants.ts` (new side: single onto double, sharp corners, every joint in the
  New York save). By their names no new-side test is about a crossover or a three or four-track joint: add those first.
- Risk: low if done with or after T-7302, high before it. Size: small to medium.

## 2. old-drawing: already filed as T-7302

- Fixes: T-7347, T-6238, T-6147, T-7258, bc4da4731, 58412bf43. All six only run with `?places=0`.
- Rule: the Rust layout gives every point its row; the app only draws.
- Out ~6,250, in ~2,100 (T-7302's own guess).
- Missing from its list, besides family 1:
  - `networkEdges.ts` `railProfile`, `railOffAt`, `railFractions`.
  - The half of `besideSamples` that updates only near an edit, and `BesideState` (58412bf43). `clockPost.ts:81` passes no
    state, so do not carry that half along to `diagram/beside.ts`.
  - In `networkLines.ts`: `bandIn`, `rowOffsets`, `plan.mid/tracks/drawnOff/rowEnds`.
  - `StrokeBuilder.add`'s band, ease, knot and mid arguments; `F_EASE`, `writeBandEnd`, `bendWriter`.
  - The trains' curve table (`rendererTrains.ts` `curveTable`, `sampleCurve`), if "rendererTrains 60" does not mean it.
- Two copies that will REMAIN: the four zooms the rows are stored at, `PLACE_KEYS` in `linePlace.ts` and `KEY` in
  `places/table.rs`. `checkPlaceLayout` compares stride and scale only. Sending the zooms with the layout fixes it (~5 lines).
- Player notices: nothing, unless they use `?places=0`.
- Breaks a naive merge: a computer where the new layout fails, which today can go back to the old drawing.
- Held by: `ribbonSlots.test.ts` (goes too), `places_tests.rs`, `checkPlaceLayout`.
- Risk: medium, many shared files. Size: large. Waits for 0.5.1 to have been out a few days, as T-7302 says.

## 3. one-row-list: the sim says which drawn row each part of a run uses

- Fixes: T-6974 here (T-5854 before it).
- Now: the sim sends a line's drawn rows, and separately the rows its trains run on. `networkLines.ts` `matchRunRows`
  (~110 lines: a cursor, faded rows, turnback rows) guesses the pairing.
- Rule: the sim sends, with each run row, the numbers of its drawn rows. Would live in `wasm/runrows.rs`.
- Out: ~130 app. In: ~50 Rust.
- Player notices: nothing usually; fewer moments with trains beside their line just after an edit.
- Breaks a naive merge: just after a stop is removed, the drawn route and the running service differ, and that is the case
  T-6974 fixed. In the steady state the sim's own index (`appEntry`) already gives the answer, so using it alone passes
  every steady check and fails there. Turnback rows are the second odd case.
- Held by: `checks/t4153-net.mjs` `checkSteadyState`, which covers the steady state only. The moment after an edit needs a
  test first.
- Not proven: that the sim holds both lists at that moment. Check it first; if it does not, T-6974 is "needed".
- Risk: medium. Size: medium.

## 4. hover-asks-the-sim: the bus stop hover

- Fixes: T-7208, T-7215 (one commit).
- Now: `app/src/map/busStopPick.ts` decides if and where a stop may go, and the sim's `bus_stop_edit`
  (`wasm/bus.rs`) decides again on the click. The 50 m gap is a straight line in the app and road distance in the sim.
- Rule: the hover is the click's dry run, as T-6966 did for train stops.
- Out: ~50 app. In: ~30.
- Player notices: a hover never promises a stop the click refuses, or refuses one the click would take.
- Breaks a naive merge: a route that loops back past the same place, where straight and road distance differ most, and a
  stop placed exactly (shift). Also the hover must stay quick while the sim is busy.
- Held by: `busStops.test.ts` (app) and `wasm/bus_tests.rs` (sim); I found none that compares the two.
- Risk: low to medium. Size: small.

## Looked at, not proposed

- Lost or refused graphics (T-7650 twice, T-7628): each fallback answers a different real fault. The six records of "how
  the last opening died" have different lifetimes, so merging them would delete little.
- The 8 ms slice loop (T-6946) is written out several times in `rendererStrokes.ts`. A helper might save ~40 lines.
