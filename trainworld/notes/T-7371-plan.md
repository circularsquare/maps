# T-7371 plan: Redraw 2a, joins, zoomed-out copies and posting

**Call made mid-build, 12-21 17:37 (orchestrator, answering t7371's question 1):** Report done, no more game runs. Your diff only touches map stroke files, so the 70 'T-6673 check: crowding' errors aren't from your change; T-6838 already tracks that same check and I'll add your New York case there. In the report give the save and exact step where they appear, and say plainly that you did not run master for comparison. Remove checks/t7371-probe.mjs and .codex/ from the tree first unless the plan keeps them. Question: "T-7371 all named checks passed including NYC copyLine 62 patch, identical whole PNG, GL 0, I5 0, T-1381/1028/4274 clean. My temporary probe additionally asserted zero console errors of ANY kind and got 70 T-6673 check: crowding errors from LinesTab.tsx:213 comparing cached linesPeriods with a fresh query. This is separate from strokes and the plan only names the three drawing errors. Should I report the extra failure as follow-up and mark done, or leave T-7371 or run a comparison? I recommend done with separate crowding follow-up and no more game runs under the budget. No expectation changed."

Written against master after T-7369 (`dd8fa53e1`). Design: `notes/T-7302-build-plan.md` (landing 2a). Serves Goal Lines 3 (stays untrue until landings 1b–6 turn the new layout on); no goal is made less true, and nothing differs from what Anita asked. All paths are under `trainworld/`.

## What no longer fits `T-7302-build-plan.md`, and T-7390 overlap
- **`map/strokeGather.ts` needs no edit:** T-7369 packed the place row index into `Strokes.band`, which `StrokeGather` already carries unread (`strokeGather.ts:146`).
- **`map/rendererDraw.ts` and `map/renderer.ts` need no edit:** T-7369 already wired `u_places`, `u_line_places`, `u_place_zoom` (`rendererDraw.ts:201-205, 265`), `strokeBends` (`renderer.ts:744`), and `bendGeneration` gating for `lineRuns` (`renderer.ts:742`). Because T-7371 reuses `BendRange` and `bendGeneration` for the active table (`places` when `placesOn`, `bends` when off), `renderer.ts`, `rendererDraw.ts`, `clockPost.ts`, and `networkEval.ts` work without changes.
- **Added files not in the build plan's 2a line:** `app/src/map/linePlace.ts` (two small read helpers so `linePlace.ts` stays the single owner of the 22-int16 layout), `app/src/map/bandConstants.ts` (export `sameEnd`), `app/src/map/strokePost.ts` (T-7369 left place patching to 2a), and `app/src/map/rendererStrokes.ts` (`strokeBends` incremental row upload for `placeTex`).
- **Shared files/functions with T-7390 (`notes/T-7390-plan.md`):** **none.** T-7371 does not touch `renderer.ts`, `rendererDraw.ts`, or `strokeWidth.ts`, so it does not need to wait for T-7390.

## Simplest model and invariant
- **Invariant:** With `?places=1`, `linePlace.ts` is the sole reader of the stored place table (`Strokes.places`). Joins compare the two ends' drawn places at the union of both ends' seven key zooms; zoomed-out copies merge consecutive segments whose joint shares one place and whose intermediate vertices stay within `LOD_TOL_PX` of the chord across zoomed-out keys 13, 14 and 15; and `StrokeSender` / `planStrokes` / `strokeBends` patch `Strokes.places` in one append-only arena keyed by `bendGeneration`, the same way `Strokes.bends` patches when the switch is off.
- **Why nothing simpler works:** Breaking LOD runs whenever adjacent vertices have different place rows (T-7369's `bandDiffers` stopgap) prevents merging whenever places vary smoothly along a bundle; posting `places` whole on every edit defeats `StrokeSender`, `carryLod`, and incremental GPU uploads; and checking joins only at fixed zooms misses a mismatch inside a swap where two ends disagree on swap zoom.
- **Track rules:** Adds 0 rows, removes 0 rows. Enforces existing R38 and R39 (`docs/track-rules.md`).

## Changes (by file and function)
1. **`app/src/map/linePlace.ts` (`placeKeys`, `placeLodError`, new):**
   - `placeKeys(table, row)`: returns the 7 key zooms of `row` (`13, 14, 15, swap - 0.1, swap + 0.1, 17.2, 18.5`; or `[13, 14, 15, 17.2, 18.5]` if `row < 0`), keeping the key/swap layout owned here.
   - `placeLodError(table, rLo, rV, rHi, t, keyScale, widthWeight)`: returns the maximum local-unit stray across keys 0, 1, 2 (zooms 13, 14, 15 — the only keys read below `LOD_TOP_ZOOM = 15`) between `rV` and linear interpolation of `rLo` and `rHi` at `t`: `(hypot(emx, emy) + widthWeight * |ew|) * keyScale[k]`. Fast-returns 0 when `rLo === rV && rV === rHi`.
2. **`app/src/map/bandConstants.ts` (`sameEnd`):** Export existing `sameEnd` so `strokeLod.ts` can compare two meeting segment ends without altering `bandDiffers`.
3. **`app/src/map/drawnJoins.ts` (`drawnEnd`, `joinGapPx`, `drawnJoinBreaks`):**
   - Extend `DrawnEnd.at` return type with optional `dx` and `dy` (local-aligned px shift); `joinGapPx` uses `ea.dx ?? a.axis.x * ea.shift` and `ea.dy ?? a.axis.y * ea.shift` so existing scalar-shift callers stay unchanged.
   - When `s.places` is present, `drawnEnd` reads `row = s.band ? placeRow(s.band, seg, side) : -1`, evaluates `placeAt(s.places, row, view.zoom)` -> `[mx, my, share]`, returns `dx = mx * view.line`, `dy = my * view.line`, `shift = 0`, `spread = loneSpread * (1 - share)`, and `width = loneW * (1 - share * (1 - BAND_SHARE))` (matching `rendererShaders.ts` `strokeEnd`), and exposes `row` so `drawnJoinBreaks` can query `placeKeys`.
   - When `s.places` is present, `drawnJoinBreaks` evaluates `joinGapPx` at the sorted deduplicated union of `placeKeys(s.places, a.row)` and `placeKeys(s.places, b.row)` (piecewise-linear endpoints, so any mismatch at any zoom — including mismatched swap zooms — is caught). When `s.places` is absent, the existing `bandViews(k)` path runs unchanged.
4. **`app/src/map/strokeLod.ts` (`significance`, `runBreak`, `patchSimplified`):**
   - Precompute `LOD_KEY_SCALE` for zooms 13, 14, 15 as `lineRampPx(z, 1, 1) / pxPerUnitAt(z)`.
   - In `significance` and `runBreak`, when `s.places` is present, a run continues across segment `b - 1` -> `b` iff `sameEnd(s.band, (b - 1) * BAND_STRIDE + BAND_END, s.band, b * BAND_STRIDE, s.places, s.places)` holds (same place at the meeting vertex, independent of run start `a`, preserving `patchSignificance`).
   - Inside `significance`'s Douglas-Peucker loop, when `s.places && s.band`, add `placeLodError(s.places, rLo, rV, rHi, t, LOD_KEY_SCALE, 1 - BAND_SHARE)` to the track chord distance `hypot(ex, ey)`. When `s.places` is absent, run the exact existing squared-distance loop.
   - In `patchSimplified`, also return `null` if `!ob.places !== !s.places`.
5. **`app/src/map/strokePost.ts` (`lay`, `StrokeSender`, `planStrokes`):**
   - Generalize `bendCount` to count active table rows (`places.length / PLACE_STRIDE` when `placesOn`, else `bends.length / BEND_FLOATS`).
   - In `lay`, allocate `places` with `room * PLACE_STRIDE` when `kind === "lines" && placesOn`, pass `start + placeEnd / PLACE_STRIDE` to `put` (fixing the rebase offset for `start > 0`), and set `s.places = places.subarray(0, placeEnd)`.
   - In `StrokeSender.post`, remove `&& !(kind === "lines" && placesOn)` so `"lines"` uses `"same"`, `"patch"` (appending new places into the arena via `BendRange`), and `"whole"` compaction (bumping `this.generation` / `s.bendGeneration` when outgrowing `this.bendRoom`).
   - In `planStrokes`, when `kind === "lines"` and `prev.places || msg.places`, validate `old = prev.places` and `tail = msg.places` against `PLACE_STRIDE`, `old.buffer.byteLength`, and `range` (`start * PLACE_STRIDE === old.length`, `generation === prev.bendGeneration`), create `new Int16Array(old.buffer, 0, old.length + tail.length)`, copy `tail` on `write()`, and carry `out.bends = prev.bends` and `out.bendGeneration = prev.bendGeneration`.
6. **`app/src/map/rendererStrokes.ts` (`strokeBends`):**
   - Pass incremental `rows` to `keepTexture` for `v.placeTex` just as `bendTex` does (`width = data === emptyPlace ? 1 : PLACE_TEXTURE_WIDTH`, `rowBytes = width * 4 * 2`; when `prev?.width === width && prev.data.buffer === data.buffer`, pass `[]` if `before === data.byteLength` else `[first, Math.ceil(data.byteLength / rowBytes) - first]`).
7. **Tests (no existing expectations loosened; one T-7369 temporary assertion updated):**
   - `app/src/map/linePlace.test.ts`: `placeKeys` returns the 7 keys including swap ±0.1; `placeLodError` is 0 for constant or linear places and positive for a bent move or width step at keys 13, 14, 15.
   - `app/src/map/drawnJoins.test.ts`: with `strokes.places`, matching places at all keys report 0 gaps; a move mismatch at key 14 or mismatched swap zooms between two meeting rows reports a `drawn gap`.
   - `app/src/map/bandConstants.test.ts`: with `s.places`, a straight run with constant or linearly varying places merges (`runBreak` false, `simplified` collapses to 1 segment); a joint whose two sides have different place rows breaks (`runBreak` true); a vertex whose place bends mid-run stays unmerged at fine tolerance.
   - `app/src/map/strokePost.test.ts`: **update** T-7369's temporary `mode === "whole"` assertion (`strokePost.test.ts:44`) to assert `"same"` on unchanged lines, `"patch"` with `planStrokes` appending into the same `Int16Array` buffer and keeping old/new place rows readable, and `"whole"` compaction bumping `bendGeneration` when outgrowing room.

## Readers, from a search
- **Owner of place layout and reads:** `app/src/map/linePlace.ts`. Readers: `bandConstants.ts:1,404`, `bandConstants.test.ts:2,21-25`, `linePlace.test.ts:3-60`, `networkLines.ts:1`, `rendererDraw.ts:1,202,265`, `rendererParts.ts:1`, `rendererShaders.ts:1,473-477`, `rendererStrokes.ts:1,124-132`, `strokePost.ts:1,85-100,150`, `strokePost.test.ts:2,29-49`, `strokeWidth.test.ts:1,105-148`, `trackStrokes.ts:1,148-154,251-257`, `clock.worker.ts:1`, `clockClient.ts:1,482`, `clockMain.ts:1,477`, `railPolylines.ts:1,210-231`.
- **Owner of `drawnJoinBreaks` / `joinGapPx`:** `app/src/map/drawnJoins.ts`. Readers: `workers/clockInvariants.ts:7,44`, `map/drawnJoins.test.ts:7,36-71,103,144,151`.
- **Owner of `significance` / `runBreak` / `patchSimplified`:** `app/src/map/strokeLod.ts`. Readers: `map/rendererStrokes.ts:7,727,794,867,874,898,901`, `map/bandConstants.test.ts:6,148-155`.
- **Owner of `StrokeSender` / `planStrokes` / `BendRange`:** `app/src/map/strokePost.ts`. Readers: `workers/clockPost.ts:14,165,246-266`, `map/network.ts:61`, `map/networkEval.ts:10,60`, `map/networkTypes.ts:8,116,412`, `map/renderer.ts:742`, `map/rendererTrains.ts:179-180` (inert when `bends` is empty because `rows` has no key `-1`), `map/strokePost.test.ts:6,41-98`, `map/trackWorld.test.ts:3,31`.

## Deletes
None in this landing. Landing 6 (`T-7302`) deletes the old band drawing (`lineBands.ts`, `ribbonSlots.ts`, `trafficBands.ts`, `bandRuns.ts`), `Strokes.bends`, the old `bandAt` path in `drawnJoins.ts`, and the `?places=1` switch.

## What the player will see
Nothing: `?places=1` remains off for everyone. No player text changes and no changelog item.
- **Not asked for:** none.

## Edit time and derived state
- **Edit time:** ok (improves `?places=1` edits). Switch off: zero extra work. Switch on: removes the forced whole-line post and full `placeTex` upload per edit; `significance` does at most 3 key checks per vertex in a run (no whole-world scan).
- **Derived state:** none added (`Strokes.places`, `placeTex`, and LOD copies already exist and refresh via `bendGeneration` and `keepTexture`).

## Production files
- `app/src/map/linePlace.ts#placeKeys#placeLodError` (new: `placeKeys`, `placeLodError`)
- `app/src/map/bandConstants.ts#sameEnd`
- `app/src/map/drawnJoins.ts#drawnEnd#joinGapPx#drawnJoinBreaks`
- `app/src/map/strokeLod.ts#significance#runBreak#patchSimplified`
- `app/src/map/strokePost.ts#lay#StrokeSender#planStrokes`
- `app/src/map/rendererStrokes.ts#strokeBends`
- `app/src/map/linePlace.test.ts#*`
- `app/src/map/drawnJoins.test.ts#*`
- `app/src/map/bandConstants.test.ts#*`
- `app/src/map/strokePost.test.ts#*`

## Done command, checks, fixtures, budget
- **Fixtures:** New York (`trainworld/T-007-real-nyc.save`), Warsaw (`C:/Users/anita/Downloads/trainsworld-trainsworld-warsaw-day-356-day-382.save`).
- **Switch-off verification (unchanged):** Same exact data digest + 24 overlay-only PNG check as T-7369 (`notes/T-7369.md`): before and after edits, New York and Warsaw posted stroke digests match byte-for-byte (zero tolerance), and the 24 overlay PNGs (Woodside, Times Square, Warsaw East; Line & Traffic; zooms 14, 15, 16, 17; basemap hidden, clock paused, repeatable baseline first) match pixel-for-pixel. Stop if any byte or pixel differs.
- **Switch-on verification (`?places=1`):**
  - **LOD + screenshots:** New York with `?places=1`, Woodside at zooms **12, 13, 14, 15** (and **16** full-set control); verify `lodOf.get(lines).bands.get(bz)` has fewer segments than `lines.count` at zoomed-out bands (`bz < 15`) and overlay screenshots show clean merged lines with no missing segments or spikes.
  - **Patching + LOD carry + joins:** New York with `?places=1&patch=check&invariants=1`: make a real edit (e.g. move/add a station or edit a line), verify `lines` posts as `"patch"`/`"same"` (not forced `"whole"`), `renderer.patched` increments, zero console errors from `T-1381`, `T-1028`, or `T-4274` checks, zero GL errors, and zero `drawn gap` I5 breaks from `drawnJoinBreaks`.
- **Commands:** `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/map/linePlace.test.ts` (and `drawnJoins.test.ts`, `bandConstants.test.ts`, `strokePost.test.ts`, `strokeWidth.test.ts`, `networkEval.test.ts`, `trackWorld.test.ts`), `node trainworld/checks/gates.mjs --change feature`.
- **Budget:** "App logic" (typecheck + unit tests + 1 switch-off/on browser check run on private Vite; no Rust/WASM build, no benchmarks).

## Estimate
- **Similar finished tasks (`notes/landings.jsonl`):** `t7369` (+264/-68, Rust+WASM+app), `t7358` (+118/-101), `t7357` (+86/-53).
- **Estimate:** ~140 lines added, pure TypeScript: **60–80 min**. **Builder:** Astra (per `T-7302-build-plan.md` and `TASKS.md`).

VERDICT: simplest
