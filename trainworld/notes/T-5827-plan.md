The plan for T-5827 is below. I couldn't save it to the plan file (the Write tool is turned off in this session), so this message is the plan. I read the code only and ran nothing.

**T-5827 plan: station ghost box wobbles as the cursor moves (landing C of the T-5836 diagnosis)**

**Context.** Anita's 8800 test of T-5126 on 12-08: on straight track the ghost box bends slightly, and the bends change as the cursor moves. Landing C makes the ghost read only the sim's platform way for the spot hovered. Fable's three fixes are part of this plan. Doubles keep today's look; this plan doesn't touch the shared parting rule.

**Simplest model.** The box at a spot is the sim's platform walk at that spot (`platform_way_in`, sim/src/track/wasm/polylines.rs:359), drawn at the spot it was asked for. Nothing moves a way to another spot, and nothing rebuilds the box from the centre line.

**Cause (found by reading; step 1 confirms it before any edit)**
- The worker converts the preview way in `platformWayLocal` (app/src/workers/clock.worker.ts:1153-1167). It calls `platformWayLine(raw, 0, 0, k)`. With the centre at 0, 0, the `Float32Array` that comes back holds absolute world positions.
- In the Mercator frame those positions are millions of metres (NYC x is about -8.2e6). At that size a float32 steps by 0.5-1 m, so each of the 13 box points can sit up to about 0.5 m off the track. Every new spot rounds differently.
- `shapeFromPoints` keeps those 13 points as the outline (`platformPoints` returns `sh.pts`, stationGeometry.ts:252). At street zoom that shows as roughly 1 px kinks that change from spot to spot, which matches her report.
- Built anchored stations call the same function with the station's own x, y (app/src/workers/platformLines.ts:201). They pass only small offsets through float32, so they don't wobble.
- So the noise comes from the page converting the sim's way, not from the sim's averaging or arc fit. Fable asked for the fix to go where the noise is, so it goes in the conversion.

**Invariant.** For a spot on a piece, the ghost's box line depends only on the piece, the distance along it, the platform length and the picked tracks. It is exact to within 1 cm, straight on straight track, and the same line the built station gets from `station_platform_way`.

**What the player will see.** The station preview box keeps one steady straight shape while sliding along straight track, and follows the track on curves. Placing the station doesn't make the box jump. While the pointer slides, the box stays where the last answer put it until the next answer arrives, usually a frame or two later; it never flashes straight and then bends. Where placing is refused, the red box moves in steps of up to 16 px instead of gliding. Stations on a track end or an existing node look the same as now.

**Changes (one worker, Sonnet; the design questions are settled here)**
1. **Check first, before any edit.** A scratch node script with no imports. It lays out 13 points in a straight line 150 m long at NYC Mercator coordinates and rounds them as the ghost does today (`Math.fround` of the absolute x, y). It prints the largest sideways miss from the straight line between the end points, then does the same with the points taken relative to the first point. Expected: about 0.2-0.5 m, then under 1 mm. If today's miss is under 5 cm, the worker stops and reports. The cause would then be the sim's per-track sampling or the neighbour normal (stationGeometry.ts:224-230).
2. **`platformWayLocal`, clock.worker.ts:1153-1167.** Take the middle point of the first track's raw rows (f64) as the centre, call `platformWayLine(raw, cx, cy, k)`, run `packLocal` on `cx + dx` in f64, and subtract the middle as now. About 4 lines.
3. **One helper.** `boxLineShape(way, ways, halfM)` in stationGeometry.ts uses `shapeFromPoints(way)` when there is a way, else `platformShape(ways, 0, halfM)`. It replaces four copies of that expression: stationTool.ts:400, 467 and 578, and lineAhead.ts:271.
4. **The ghost reads only its own answer, at that answer's spot** (stationTool.ts):
   - `guessFor` (908-934) takes the way from the answer kept for this track (`tried.get(id(target))`): within `KNOWN_PX`, or within `PICK_KEEP_PX` on the same lateral lane. It no longer needs a `pick`. Today a refused answer has a way but no pick, so it falls back to the centre line.
   - That answer's spot goes into the verdict as the box's spot, reusing the existing `pickAt`.
   - The `keepWas` way transplant at line 921 is deleted.
   - `stationGhost` (450-469) draws a box with a way at `pickAt`. A merge keeps `mergeSpot`'s station middle. A spot on a piece with no answer yet for that track draws no box. The centre-line fallback stays only for node spots.
   - The box and the per-track highlights, which are already drawn where the pick was computed, then sit at the same spot. Today they can be up to 64 px apart.
5. **Built stations.**
   - A click on a piece always builds an anchor station (R43, `anchor_plan`). Its line comes from `station_platform_way` (platformLines.ts:200-202), the same sim walk the ghost reads, so the box doesn't jump when placed.
   - Node stations (E14 bare ends and older node stations) get their built box from the centre line (platformLines.ts:204-217), and their ghost uses the same rule, so they already match.
   - Moving node stations onto the sim's way belongs to T-5481 (R42), not this task.
6. **Changelog.** One `--fix` item, area station placement: "The station preview box no longer bends slightly on straight track as the pointer moves." No in-game strings change.

**Files.** app/src/workers/clock.worker.ts, app/src/map/stationGeometry.ts, app/src/map/stationTool.ts, app/src/map/lineAhead.ts (one line). No Rust and no WASM build. Rules: R37 and R43. R38 and R39 are untouched.

**Minutes of one worker.** About 70. The diagnosis estimated 60 from T-5833's medians; I added time for the check and folding the four copies. I didn't run `agent_tokens.py`. It is one landing, well under 150 minutes.

**Edit time.** Nothing is added to an edit. Per pointer move the worker makes the same calls as now: `known()` still skips re-asking about a refused track within 16 px, and no call is added.

**Derived state.** Nothing added. Removed: a way taken from one spot and drawn at another (`keepWas` and the way reuse in `pickEntryAt`). `tk.tried` is unchanged: kept per track with its spot, and cleared on each world version (stationTool.ts:876).

**Readers.** Found by searching for `way`, `platformWayLine`, `platformWayLocal` and `shapeFromPoints`. The one owner is `platform_way_in` (polylines.rs:359), reached through `preview_platform_way` (530) and `station_platform_way` (523).
- clock.worker.ts:1053 and 1060: the preview answers, changed in step 2.
- platformLines.ts:201: built anchored station line, already exact. stationGeometry.ts:182 (`platformWayLine`) is unchanged.
- toolParts.ts:47 (`Verdict.way`, `pickAt`); tools.ts:748 (`lastBox.way`) and 773 (`tried`).
- stationTool.ts:
  - 387 `placePending`, 397-403 `ghostShape`, 416-440 `mergeSpot`
  - 450-469 `stationGhost`, 533-550 `mergeBoxes`, 562-598 `ghostPlatforms`
  - 718-727 built-station box, which already uses `st.line`
  - 807-810 `boxGhost`, which writes `lastBox` at the box's spot
  - 908-934 `guessFor`, 936-972 `checkGhost`, 977-984 `refreshGuess`
- lineAhead.ts:271 `standInStations`: the pending box after a click, read from `lastBox`, which now sits at the answer's spot.
- Not touched: networkStations.ts:460 and 710, and movePlan.ts:312-321, which draw built and moving stations from their own lines.
- What could break: no unit tests read these, and the typecheck covers the helper swap. checks/t671-station-snap-check.mjs (R43) covers clicks and isn't run in the tree.

**The check and the one game run**
- Check: step 1, the scratch script, about 2 minutes.
- Done commands: `npm run check --prefix app` and `node trainworld/checks/gates.mjs --change fix`. The orchestrator confirms both with `tools/worker_allowlist.py`.
- One game run (`play.mjs`, the worker's own Vite):
  - New game in NYC (`?new=1`) with a straight double track about 1 km long and one curve.
  - Station tool at zoom 18. Hover 5 spots 20 px apart on the straight part with the real pointer. At each, read `lastBox.way` and print the largest sideways miss from a straight line. Expect under 1 cm, with the same shape every time.
  - On the curve, hover two spots: the box follows the track.
  - Place the station on the straight part. The built station's `stationLine` must match the last ghost line within 1 cm.
  - If it doesn't reproduce in 2 runs, stop and report the shape needed.
  - One screenshot at zoom 18, saved to artifacts/trainworld/.
- Benchmark runs: 0. Minutes of game checks: about 10.

Ask Anita: where placing is refused, should the red preview box move in steps of up to 16 px (no extra work for the game), or glide smoothly (one more quick check per mouse move on refused track only)? I'd take the steps.

1. VERDICT: simplest - PASS. It fixes the float32 conversion in its one place and draws the sim's answer where it was asked. On the edge: the box trails the pointer by one worker reply, because the page keeps no copy of its own to draw in between.
2. VERDICT: edit time ok - PASS. Nothing per edit; the same worker calls per pointer move.
3. VERDICT: derived state: none - PASS. It removes the way that was moved between spots, and `tk.tried` is unchanged.
4. VERDICT: visible: on a refused stretch the red box steps up to 16 px instead of gliding, and while sliding the box trails by a frame or two - PASS, pending her answer to the question above.
5. VERDICT: gaps: none - PASS. Readers are listed above, and the check runs before any edit and stops the landing if the noise isn't float32.
