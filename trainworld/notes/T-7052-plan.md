# T-7052 plan: tram stop selection ring matches the dot

**Call made mid-build, 12-20 06:36 (orchestrator, to t7052):** Heads-up: tree t7205 (track reach) also changes app/src/map/rendererShaders.ts (a reach texture and uniforms, not STATION_VS) and lands first. Keep your change to TRAM_DOT and STATION_VS only. When I tell you it has landed, run node trainworld/checks/agent-tree.mjs rebase t7052 and resolve any conflict keeping both changes (agent-tree.mjs continue t7052 for resolved files).

Written against master c3b39a1c8. Paths are under `trainworld/app/src/map/`. Nothing here was run. Source: notes/code-health-sweep-2026-12-18.md finding 3.
No goal is made less true, and nothing here differs from the task as filed.

## Simplest model and invariant
- **Invariant: every station size the shader draws that the CPU also uses (dot radius, centre-line lookup, waiting room placement) is written once in stationGeometry.ts, as a TS function and the GLSL text STATION_VS splices in, and stationWidth.test.ts runs that GLSL as JS against the TS.** This is the `BOX_HW_GLSL` pattern already in the file, which has not drifted.
- Why nothing simpler works: the shader can't call TS, and reading the GPU back on every pointer move stalls the frame (sweep, "Simplicity-first check"). Adding `TRAM_DOT` to `stationShape` alone fixes today's bug but leaves the next one (a waiting room resize) free to drift.
- **The drift today:** `stationShape` sets `dot = max(radius, cover)`. STATION_VS draws `max(radius * TRAM_DOT, cover)` for `ST_TRAM`. So a zoomed-out tram stop's selection ring, glow, demand-bubble cut-out and click area are 1/0.7 = 43% wider than its dot. `kind.flags` already carries `ST_TRAM` from the same station buffer the shader reads (rendererSelect.ts `stationShapeOf`, `extraShapeOf`; movePlan.ts; stationTool.ts `ghostShape`), so no caller changes.
- **Track rules:** renderer only. Adds 0 rows, removes 0.

## Changes
- **stationGeometry.ts**
  - Export `TRAM_DOT` (0.7), beside `TRAM_BOX`.
  - New `dotCoverPx(st)`: the "dot covers a plain line" width (`0.5 * PLAIN_COVER * linePx + ringPx + 1`). `stationShape`, `stationReachPx` and `stationMarginPx` call it in place of their three inline copies.
  - New `DOT_GLSL`: a GLSL `dotRadius(flags, radius, line, ring, pixel)` built from `TRAM_DOT` and `PLAIN_COVER`. `stationShape`'s `dot` applies `TRAM_DOT` when `kind.flags & ST_TRAM`, the same formula.
  - New `CENTRE_AT_GLSL`: the shader's `centreAt`, moved here beside the TS `centreAt`. Write it with function calls only (`distance`, `mix`, `clamp`, `floor`), never vector operators, so the test can run it as JS with shims the way curvedTerminus.test.ts runs `waysGlsl`.
  - New `ANNEX_GLSL`: two scalar GLSL functions, the waiting room's half length (from hl, hw) and its offset from the centre line (from edge, hw, ring, pixel). Their numbers (0.35, 1.2, 2.5, `ANNEX_SINK`) become named consts that `stationAnnexes` also reads. The vector part (direction, `ST_FLIP` side) stays in each copy: it has no numbers to drift.
  - `waysThrough` takes over `waysFrom`'s one caller. Both halves start at the nearest point on the polyline (as `waysFrom` does) with the interpolated z (as `waysThrough` does). For `stationAhead.ts` `drawnBox` the station point is already on the piece, so nothing moves.
- **rendererShaders.ts** `STATION_VS`: splice in `DOT_GLSL`, `CENTRE_AT_GLSL`, `ANNEX_GLSL`, and call them for `v_dot`, the annex edge, its length and its offset. Drop the local `TRAM_DOT` and the inline `cover`.
- **stationTool.ts** `boxParts`: `waysThrough` in place of `waysFrom` (the type is already `ArrayLike<number>[]`).
- **checks/station-geometry.mjs**: its import and its one call switch to `waysThrough`. Its expected values stay as they are: with the nearest-point start, both halves still begin at (30, 0) and the forward one ends at 100.
- `centreAt` in stationGeometry.ts becomes exported, so the test can compare it with `CENTRE_AT_GLSL`.
- **stationWidth.test.ts**, new block `stationTwins`. It must show:
  - `DOT_GLSL` run as JS equals `stationShape(...).dot` for plain, transfer and tram flags across zooms 9-13. The tram case fails on master.
  - `CENTRE_AT_GLSL` run as JS equals the TS `centreAt` on a straight and a curved centre line, inside and past both ends.
  - `ANNEX_GLSL`'s functions run as JS give `stationAnnexes`' half length and offset on a straight and a curved `ST_ROOM` box.
  - `STATION_VS` includes all three strings (as curvedTerminus.test.ts:134 checks `TRAIN_VS`).

## Readers, from a search (one owner each: stationGeometry.ts)
- **`TRAM_DOT`:** rendererShaders.ts:23, :930.
- **`StationShape.dot`** (tram stops get smaller): stationGeometry.ts:637 (written), :671 `stationDistance` (so `insideStation`, `stationAt` picking), :765 `stationAnnexes`, :901-902 `stationPath`; rendererDraw.ts:1218-1221 (selection outline texture); demandOverlay.ts:634-650 (bubble cut-outs); dragHandles.ts:87 (only `> 0`).
- **cover:** stationGeometry.ts:621, :648, :654; rendererShaders.ts:927.
- **`centreAt`:** stationGeometry.ts:751, :778; rendererShaders.ts:871, :989.
- **Annex placement:** stationGeometry.ts:764 `stationAnnexes`, read by rendererSelect.ts:214 `annexesOf` (then :85 `stationAt`, :199 `selectedShapes`, :223 upgrade hover); rendererShaders.ts:978-1004; facilityPlace.ts:3 (comment).
- **`waysFrom`:** stationGeometry.ts:410; stationTool.ts:30, :752; checks/station-geometry.mjs:18, :35-36 (asserts the cut point is the nearest point, (30, 0) for a query at (30, 1)). **`waysThrough`:** stationGeometry.ts:113; stationAhead.ts:14, :50.

## Deletes
- `TRAM_DOT` const in rendererShaders.ts.
- STATION_VS's own `centreAt` function, its inline `cover` line, and the inline annex numbers.
- `waysFrom` in stationGeometry.ts, and its imports in stationTool.ts and checks/station-geometry.mjs.
- The inline cover expressions in `stationReachPx` and `stationMarginPx`.

## What the player will see
Zoomed out to dots, a selected tram stop's outline and glow sit tight on its dot instead of 43% wider, and with demand bubbles on, the hole cut around it is the dot's size. The area that hovers or clicks a tram stop dot shrinks to the dot drawn: its radius goes down by 30%. Train stations, boxes and waiting rooms look and click as now. No new player text. One changelog item (fix, schematic area): "A selected tram stop's outline fits its dot when zoomed out."

## Not asked for
- Nothing in the build. One idea: tram stop dots zoomed out are small (0.7 of a station's), and the click area now shrinks with them. If they turn out fiddly to click, a few px of pick padding for dots only would help without drawing anything bigger. Want that looked at as its own task?

## Edit time and derived state
- Edit time: unchanged. Per pick or frame, one multiply more; no scans, no caches touched.
- Derived state: none.

## Production files
- trainworld/app/src/map/stationGeometry.ts#TRAM_DOT#dotCoverPx#DOT_GLSL#CENTRE_AT_GLSL#ANNEX_GLSL#stationShape#stationReachPx#stationMarginPx#centreAt#stationAnnexes#waysThrough#waysFrom
- trainworld/app/src/map/rendererShaders.ts#TRAM_DOT#STATION_VS
- trainworld/app/src/map/stationTool.ts#boxParts
- trainworld/app/src/map/stationWidth.test.ts#stationTwins
- trainworld/checks/station-geometry.mjs (the `waysFrom` import and call at the top)
- Read only: rendererSelect.ts, rendererDraw.ts, demandOverlay.ts, stationAhead.ts, curvedTerminus.test.ts (the shim pattern).
- No open tree touches these files (checked `git diff master...tw/*` for all 8 trees).

## Done command, fixture, budget
- `npm run test:ts --prefix trainworld/app -- src/map/stationWidth.test.ts` (passes; the new tram-dot assert fails on master, which is the stop rule)
- `npm run test:ts --prefix trainworld/app -- src/map/curvedTerminus.test.ts` (untouched, still passes)
- `node trainworld/checks/station-geometry.mjs` (passes with its expected values unchanged)
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- Fixtures: `style(zoom)` and the straight `PlatformShape` at stationWidth.test.ts:40 and :54. For dot mode, the same style with `boxes: false`. For a curved box, a `pts` centre line bent as in the test's first block.
- Budget: "UI, text, CSS": typecheck plus 1 screenshot on the builder's own Vite: a selected tram stop zoomed out to dots (z11) on NYC, ring tight on the dot. No benchmarks.

## Estimate
- Similar finished folds from the same sweep: T-7056 (+91/-31, launched 07:06, landed 07:44: about 40 min) and T-7051 (+65/-81, about 58 min launch to landing).
- This one: about 70 lines added, 45 removed, most of it the test. **About 35-45 min, Gemini Neon** (the task names a Neon fold; every command above is one Neon workers already run).

VERDICT: simplest
