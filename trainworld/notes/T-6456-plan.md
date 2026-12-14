# T-6456 landing 3 plan: `DrawTool` dispatch map and shared loop-route queries (drawing finding 3)

Written against master `87a746f45` (2026-12-14); revised after Opus check (`notes/T-6456-check3.md`). Paths under `trainworld/`.

## Named problem
- `BusDraw` (`app/src/map/busDraw.ts`, 1,448 lines), `FerryDraw` (`app/src/map/ferryDraw.ts`, 1,382 lines), and `BuildingDraw` (`app/src/map/buildingDraw.ts`, 620 lines) share an unwritten 10-method tool interface (`clear`, `move`, `click`, `tap`, `key`, `confirm`, `touchBack`, `touchState`, `touchPoint`, `place`), dispatched through 11 separate `if (t === "bus") ... if (t === "ferry") ... if (t === "building")` chains across `tools.ts`, `toolMarks.ts`, and `toolTouch.ts`.
- `BusDraw` and `FerryDraw` also duplicate the same loop-route queries and rotations with `pts`/`legs` renamed `ports`/`ways`: `endIndex`, `closed`, `joinAt`, `looped`, `isSeam`, `rightAction` (word for word), the `finishesAt` check (7 inline copies), `openAt`'s circular rotation, and `begin`'s loopback collapse.

## Simplest model and invariant
- **Invariant:** One `DrawTool` interface in `app/src/map/drawTool.ts` (implemented by `BusDraw`, `FerryDraw`, `BuildingDraw`) plus one `drawTool(t)` lookup method on `Tools` owns every tool-name dispatch across `tools.ts`, `toolMarks.ts`, and `toolTouch.ts`; one set of stateless loop-route functions in `drawTool.ts` owns the loop/seam/right-action/open-loop/collapse rules shared by `BusDraw` and `FerryDraw` (called directly at each site with no one-line private wrapper methods).
- **Why nothing simpler works:**
  - Replacing only the `if`-chains leaves the 9 duplicated loop-route rules in `busDraw.ts` and `ferryDraw.ts` to drift apart.
  - A `drawTool(t)` method over the three existing `readonly` fields avoids storing a second copy of those references and avoids ES2022 field-initializer order issues.
  - Wrapping `pts`/`legs`/`head` inside a stateful `LoopRoute` class would require rewriting ~200 `this.pts`/`this.ports`/`this.legs`/`this.ways` accesses across 2,800 lines for no extra safety; stateless functions parameterized by `same: (a: P, b: P) => boolean` remove all duplicated logic with minimal churn.
  - `loopBack`'s `head === true` branch is intentionally kept separate in each class: `BusDraw` (`busDraw.ts:1037-1042`) keeps the original direction of `[0..i]` (for one-way roads and boarding direction), whereas `FerryDraw` (`ferryDraw.ts:887-895`) reverses the whole array. Likewise, `BusDraw`'s undo/redo and Esc-cancels-drag stay untouched (no behaviour change).
  - Keeping `readonly bus`, `readonly ferry`, `readonly building` fields on `Tools` leaves direct callers (`StationUpgrades.tsx` `live.tools.building.begin`, `stationPort.ts` `tk.ferry.water`) untouched.
  - **Why `collapseLoopBack` is safe for both tools:** for `BusDraw`, using `pts[k]` instead of `pts[last - k]` yields identical coordinates, bus code compares points by coordinates only (`samePt`), and `moveSeam`/`moveJoin` assign new objects (`busDraw.ts:773`, `:787`); for `FerryDraw`, saved ports always have a numeric `node` (`protocolState.ts:476`), so `samePort` matches the previous `.node ===` check.

## Changes
- **New `app/src/map/drawTool.ts`** (~+55 lines):
  - Export `interface DrawTool` (`clear`, `move`, `click`, `tap`, `key`, `confirm`, `touchBack`, `touchState`, `touchPoint`, `place`).
  - Export `type RightAction = "open" | "stop" | "delete" | "close" | "loopBack"`.
  - Export pure loop-route helpers: `endIndex(n, head)`, `closed(pts, same)`, `joinAt(pts, same)`, `looped(pts, same)`, `isSeam(pts, same, i)`, `finishesAt(pts, same, head, i)` (includes `pts.length >= 2`), `rightAction(pts, same, head, i)`, `openLoop(pts, legs, i, fallbackLeg?)`, and `collapseLoopBack(pts, legs, same)` (`pts.slice(0, last - k).concat([pts[k]])` and `legs.slice(0, last - k)`).
- **`app/src/map/tools.ts`** (~-10 lines):
  - Add `drawTool(t: Tool): DrawTool | undefined` returning `t === "bus" ? this.bus : t === "ferry" ? this.ferry : t === "building" ? this.building : undefined`.
  - Keep one `effect` per tool for `clear()` (`:190-194`), created in a loop over `["bus", "ferry", "building"] as const` so signal dependencies and error isolation stay identical.
  - Replace the 4 three-way `if`-chains in `move` (`:507-509`), `clickNow` (`:564-566`), `tapNow` (`:581-583`), and `key` (`:627-629`) with `this.drawTool(t)`.
- **`app/src/map/toolMarks.ts`** (~-10 lines):
  - Replace the 3 `bus`/`ferry`/`building` blocks in `placeMarks` (`:177-191`) with one `const d = tk.drawTool(t); if (d) { tk.ring.style.display = "none"; d.place(); return; }`.
- **`app/src/map/toolTouch.ts`** (~-10 lines):
  - Replace the 5 three-way `bus`/`ferry`/`building` chains in `touchConfirm` (`:28-30`), `touchBack` (`:61-63`), `touchStop` (`:75`), `touchState` (`:121-123`), and `placeTouch` (`:147`) with `tk.drawTool(...)`, branching strictly on `d` (never `d?.touchPoint() ?? ...`).
- **`app/src/map/buildingDraw.ts`** (~+1 line):
  - Add `implements DrawTool` on `BuildingDraw`.
- **`app/src/map/busDraw.ts`** (~-45 lines):
  - Add `implements DrawTool` on `BusDraw`; define module-level `samePt`.
  - Delete `endIndex`, `closed`, `joinAt`, `looped`, `isSeam`, `rightAction` (no private wrappers) and call `drawTool.ts` directly; replace the 4 inline `finishesAt` expressions (`:947`, `:950` keeping its outer `this.pts.length >= 2 && !finishesAt(...)`, `:976`, `:1411`), `openAt`'s rotation (`:1007-1010`), and `begin`'s loopback collapse (`:260-268`).
- **`app/src/map/ferryDraw.ts`** (~-45 lines):
  - Add `implements DrawTool` on `FerryDraw`.
  - Delete `endIndex`, `closed`, `joinAt`, `looped`, `isSeam`, `rightAction` (no private wrappers) and call `drawTool.ts` directly; replace the 3 inline `finishesAt` expressions (`:626`, `:838`, `:1343`), `openAt`'s rotation (`:875-877`), and `begin`'s loopback collapse (`:240-248`).

## Readers, from a search
- **`Tools.bus` / `.ferry` / `.building`** (owners `tools.ts:138`, `:140`, `:142`, fields kept):
  - Dispatched via `drawTool(t)`: `tools.ts:190-194`, `:507-509`, `:564-566`, `:581-583`, `:627-629`; `toolMarks.ts:177-191`; `toolTouch.ts:28-30`, `:61-63`, `:75`, `:121-123`, `:147`.
  - Direct callers (unchanged): `stationPort.ts:54`, `:114` (`tk.ferry.water`); `ui/inspector/StationUpgrades.tsx:143`, `:146` (`live.tools.building.begin`).
- **`BusDraw` loop helpers** (private to `busDraw.ts`): `endIndex` (`:333`, `:507-508`, `:947`, `:950`, `:976`, `:987`, `:1123`, `:1342`, `:1411`), `closed` (`:338`, `:353`, `:359`, `:746`, `:826`, `:874`, `:905`, `:985`, `:1006`), `joinAt` (`:345`, `:353`, `:360`, `:379`, `:747`, `:825`), `looped` (`:313`, `:323`, `:352`, `:874`, `:905`, `:947`, `:950`, `:958`, `:976`, `:986`, `:1082`, `:1411`, `:1429`), `isSeam` (`:357`, `:875`, `:947`, `:950`, `:976`, `:1411`), `rightAction` (`:982`, `:995`, `:1414`).
- **`FerryDraw` loop helpers** (private to `ferryDraw.ts`): `endIndex` (`:361`, `:389-390`, `:626`, `:838`, `:856`, `:972`, `:1088`, `:1266`, `:1290`, `:1343`), `closed` (`:366`, `:380`, `:845`, `:854`, `:874`, `:939`, `:951`), `joinAt` (`:289`, `:296`, `:372`, `:380`, `:846`), `looped` (`:329`, `:379`, `:626`, `:654`, `:671`, `:677`, `:794`, `:838`, `:855`, `:939`, `:951`, `:1032`, `:1343`, `:1363`), `isSeam` (`:626`, `:838`, `:843`, `:941`, `:1343`), `rightAction` (`:851`, `:863`, `:1346`).

## Deletes
- `tools.ts`: 2 redundant `clear()` effects and 8 repeated `if (t === "ferry" | "building")` dispatch lines.
- `toolMarks.ts`: 2 repeated `ferry`/`building` `place()` blocks.
- `toolTouch.ts`: 10 repeated `ferry`/`building` touch-dispatch branches.
- `busDraw.ts` & `ferryDraw.ts`: 2 copies each of `endIndex`, `closed`, `joinAt`, `looped`, `isSeam`, `rightAction`, inline `finishesAt` checks, `openAt` rotation math, and `begin` loopback collapse.

## What the player will see
Nothing. Pure internal refactor: bus, ferry, and building drawing tools handle mouse, keyboard, touch, loop closing/opening, and editing identically. No player text changes and no changelog item.

## Edit time and derived state
- **Edit time:** Unchanged (pointer/key dispatch is a single object lookup instead of 3 string comparisons).
- **Derived state:** None.

## Production files
- `trainworld/app/src/map/drawTool.ts#*`
- `trainworld/app/src/map/tools.ts#Tools`
- `trainworld/app/src/map/toolMarks.ts#placeMarks`
- `trainworld/app/src/map/toolTouch.ts#touchConfirm#touchBack#touchStop#touchState#placeTouch`
- `trainworld/app/src/map/buildingDraw.ts#BuildingDraw`
- `trainworld/app/src/map/busDraw.ts#BusDraw`
- `trainworld/app/src/map/ferryDraw.ts#FerryDraw`

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change refactor`
- Game checks (separate check run after build): `checks/t2899-loops.mjs` (bus and ferry loops closed by right click + reload), `checks/t3149-clicks.mjs` (bus/ferry clicks + touch Back/Loop buttons), `checks/t3109-loopclick.mjs` (bus loopback by right click + touch Loop), `checks/t2217-buildings.mjs` (building tool), plus one `play.mjs` reopen step on a looped-back bus line and a looped-back ferry line comparing point counts before and after.
- **Stop rule:** Any TypeScript error, gate failure, or failure in bus/ferry/building tool checks stops the build.
- **Budget:** App logic (typecheck + gates + existing bus/ferry/building tool checks, no benchmarks).

## Estimate
- **Similar work:** Finding 4+10 (3 files, -148 lines) took ~20 min; this touches 7 files (~80 lines removed) with straightforward mechanical replacements.
- **Estimate:** **40-50 min** (Gemini Neon).

VERDICT: simplest

---

# T-6456 landing 2 plan: one `InstanceGather` and `CameraKey` for culled station, platform, bridge and train draws (drawing findings 4 + 10)

Written against master `28e7f7550` (2026-12-14); revised after Opus check (`notes/T-6456-check2.md`). Paths under `trainworld/`.

## Named problem
- `StationGather`, `PlatGather`, `BridgeGather` (`app/src/map/stationCull.ts`) and `TrainGather` (`app/src/map/trainCull.ts`) each reimplement the same `WebGLVertexArrayObject` creation, local instanced `gl.FLOAT` `bind` helper (`vertexAttribPointer` + `vertexAttribDivisor(l, 1)`), power-of-two `grow` with `Float32Array` staging arrays, `bufferSubData` upload, and `dispose` (~215 lines of repeated WebGL boilerplate).
- `StationIndex.query` (`stationCull.ts:284-301`) and `TrainIndex.updateCamera` (`trainCull.ts:226-242`) also duplicate the same 40-float `LocalCamera` (`m`, `globe`, `plane`, `at`) equality check and copy loop into a `Float64Array` `camKey`.

## Simplest model and invariant
- **Invariant:** One `InstanceGather` in `app/src/map/gl.ts` owns VAO creation, contiguous instanced `gl.FLOAT` attribute binding (skipping dropped attributes with `if (l < 0) continue` while advancing offsets), power-of-two `DYNAMIC_DRAW` buffer + `Float32Array` staging growth, and `upload(bufIndex, count)` for all four culled gather classes; one `CameraKey` in `gl.ts` owns the `LocalCamera` + scalar cache check/update for both `StationIndex` and `TrainIndex`. The four uncalled `dispose()` methods are deleted instead of moved.
- **Why nothing simpler works:**
  - Sharing only a `bind` helper still leaves four copies of `grow`, staging array allocation, `bufferData`/`bufferSubData` upload, and `dispose`.
  - Trying to merge `StrokeGather` (`strokeGather.ts`, 10 separate typed buffers with `Uint32Array`/`Uint8Array`/`Int16Array` and `BAND_ATTRS`) or `rendererStrokes.ts#attrib` (generic integer/normalized/divisor helper) into `InstanceGather` would complicate it for mixed types; keeping `InstanceGather` strictly for packed `gl.FLOAT` instanced buffers (`divisor = 1`) fits all four culled gathers cleanly, including `TrainGather.selVao` as a `minCap = 1` `InstanceGather` with `ensure(1)` in the constructor.
  - Keeping the public surface of `StationGather`, `PlatGather`, `BridgeGather`, and `TrainGather` unchanged means zero edits in `renderer.ts`, `rendererDraw.ts`, or `pick.ts`.

## Changes
- **`app/src/map/gl.ts`:**
  - Export `type FloatAttr = readonly [name: string, size: number]`.
  - Export `class InstanceGather`:
    - `readonly vao: WebGLVertexArrayObject`; takes `(gl, prog, specs: readonly (readonly FloatAttr[])[], minCap = 64)`.
    - Computes each buffer's float stride and attribute offsets from `specs`, creates one `WebGLBuffer` per spec, binds instanced `gl.FLOAT` attributes (`divisor = 1`, skipping any `l < 0` while advancing `offF`), and unbinds VAO + `ARRAY_BUFFER`.
    - `ensure(n: number): boolean`: if `n <= cap`, returns `false`; else doubles `cap` from `Math.max(minCap, cap)` until `>= n`, allocates fresh `Float32Array(cap * stride)` staging arrays and `gl.bufferData(..., cap * stride * 4, gl.DYNAMIC_DRAW)` for every buffer, unbinds `ARRAY_BUFFER`, and returns `true`.
    - `staging(i: number): Float32Array`: returns staging array `i` (always read after `ensure()`).
    - `upload(i: number, count: number)`: binds buffer `i`, calls `gl.bufferSubData(gl.ARRAY_BUFFER, 0, staging[i], 0, count * strides[i])`, unbinds `ARRAY_BUFFER`.
    - No `dispose()` (none of the four gather classes' `dispose()` methods are called anywhere).
  - Export `class CameraKey`:
    - Holds a `Float64Array(45)` and `valid = false`.
    - `same(lc: LocalCamera, a: number, b: number, c: number, d: number, e = 0): boolean`: compares the 5 scalars + 40 `LocalCamera` floats (`m`, `globe`, `plane`, `at`); if equal and valid, returns `true`; else updates the buffer in place, sets `valid = true`, and returns `false`.
    - `reset()`: sets `valid = false`.
- **`app/src/map/stationCull.ts`:**
  - `StationIndex`: replace `camKey`/`camValid` fields and the 18-line compare/copy block in `query` with `private cam = new CameraKey()`, `this.cam.reset()` in `syncNetwork`, and `if (this.cam.same(lc, w, h, margin, isSnap ? 1 : 0, minLevel)) return this.out;` in `query`.
  - `StationGather`: hold `private g: InstanceGather` (3 buffer specs: static `[a_st(3), a_axis(2), a_shape(4), a_idx(1)]`, sel `[a_sel(1)]`, crowd `[a_dcrowd(2), a_crowd(4)]`, `minCap = 64`), assign `readonly vao: WebGLVertexArrayObject` in the constructor. In `sync`: `const grew = this.g.ensure(count); const setChanged = grew || this.lastNet !== n || this.lastKey !== key;` so buffer growth invalidates all three buffers just as `grow` previously reset `lastKey`/`lastSelV`/`lastCrowdV`; fill `this.g.staging(0|1|2)` and call `this.g.upload(0|1|2, count)`. Delete `dispose()`.
  - `PlatGather`: hold `private g: InstanceGather` (2 buffer specs: static `[a_st(3), a_axis(2), a_shape(4), a_plat(4)]`, sel `[a_sel(1)]`, `minCap = 64`), assign `readonly vao` in the constructor. In `sync`: `this.g.ensure(pc)` inside `if (setChanged)` (which already forces both static and sel uploads), fill `staging(0|1)` and `upload(0|1, ...)`. Delete `dispose()`.
  - `BridgeGather`: hold `private g: InstanceGather` (2 buffer specs: static `[a_ends(4), a_idx(1)]`, flag `[a_bflag(2)]`, `minCap = 64`), assign `readonly vao` in the constructor. In `sync`: `this.g.ensure(pc)` inside `if (setChanged)`, fill `staging(0|1)` and `upload(0|1, ...)`. Delete `dispose()`.
  - Drop unused byte-stride constants (`ST_STATIC_B`, `ST_CROWD_B`, `PL_STATIC_B`, `BR_STATIC_B`, `BR_FLAG_B`).
- **`app/src/map/trainCull.ts`:**
  - `TrainIndex`: replace `camKey`/`camValid` fields and the 17-line compare/copy block in `updateCamera` with `private cam = new CameraKey()`, `this.cam.reset()` in `syncNetwork`, and `if (this.cam.same(lc, w, h, margin, isSnap ? 1 : 0)) return;` in `updateCamera`.
  - `TrainGather`: build `private g: InstanceGather` (`minCap = MIN_CAP`) and `private sel: InstanceGather` (`minCap = 1`, with `this.sel.ensure(1)`) in the constructor body, and assign `readonly vao` and `readonly selVao` fields there. In `fill`: `this.g.ensure(count)`, pack into `this.g.staging(0)`, `this.g.upload(0, count)`. In `fillOne`: pack into `this.sel.staging(0)`, `this.sel.upload(0, 1)`. Delete `dispose()` and `STRIDE_B`.

## Readers, from a search
- **`StationGather`** (owner `stationCull.ts:425`, public API unchanged): `renderer.ts:30`, `:337-338`, `:381`, `:1281`; `rendererDraw.ts:19`, `:573`, `:863`.
- **`PlatGather`** (owner `stationCull.ts:572`, public API unchanged): `renderer.ts:30`, `:339-340`, `:382`, `:1282`; `rendererDraw.ts:19`, `:580`, `:870`.
- **`BridgeGather`** (owner `stationCull.ts:707`, public API unchanged): `renderer.ts:30`, `:341-344`, `:383-384`, `:1283-1284`; `rendererDraw.ts:19`, `:586`, `:592`, `:876`, `:882`.
- **`TrainGather`** (owner `trainCull.ts:396`, public API unchanged): `renderer.ts:29`, `:331`, `:379`, `:1279`; `rendererDraw.ts:18`, `:977`, `:986`, `:1063`, `:1070`.
- **`StationIndex`** (owner `stationCull.ts:68`, public API unchanged): `renderer.ts:30`, `:336`; `rendererSelect.ts:117`; `stationCull.ts:627`.
- **`TrainIndex`** (owner `trainCull.ts:105`, public API unchanged): `renderer.ts:29`, `:330`.

## Deletes
- `stationCull.ts`: 3 local `bind` helpers, 3 `grow` methods, 7 raw `WebGLBuffer` fields, 7 raw `Float32Array` staging fields, 3 `cap` fields, 3 manual `dispose` loops, 5 byte-stride constants (`ST_STATIC_B`, `ST_CROWD_B`, `PL_STATIC_B`, `BR_STATIC_B`, `BR_FLAG_B`), `StationIndex.camKey`/`camValid` + 18-line compare/copy block.
- `trainCull.ts`: `makeVao`, local `bind`, `grow`, `buf`/`selBuf`/`staging`/`selStaging`/`cap` fields, `STRIDE_B`, `TrainIndex.camKey`/`camValid` + 17-line compare/copy block.

## What the player will see
Nothing. Pure internal refactor: the exact same vertex attributes, instance order, buffer growth, and camera cache keys are produced for culled stations, platforms, bridges, connectors, and trains. No player text changes and no changelog item.

## Edit time and derived state
- **Edit time:** Unchanged (zero per-frame allocations; identical `bufferSubData` byte counts and camera cache hit rates).
- **Derived state:** None.

## Production files
- `trainworld/app/src/map/gl.ts#FloatAttr#InstanceGather#CameraKey`
- `trainworld/app/src/map/stationCull.ts#StationIndex#StationGather#PlatGather#BridgeGather`
- `trainworld/app/src/map/trainCull.ts#TrainIndex#TrainGather`

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts` and `src/map/bandConstants.test.ts`
- `node trainworld/checks/gates.mjs --change refactor`
- Game check (separate check run after build): one paused `play.mjs` run on `T-007-real-nyc.save` at zoom 15.5 on a station with platforms and a bridge, with a station and a train selected (exercising `stationGather`, `platGather`, `bridgeGather`, `trainGather`, `selVao`, and crowds), compared with master with `gl.getError() === 0`, plus a zoom-out to ~13 to exercise gather growth.
- **Stop rule:** Any TypeScript error, WebGL error in `boot-smoke`, or visual/pixel diff on culled stations, platforms, bridges, or trains stops the build.
- **Budget:** App logic (typecheck + `boot-smoke` + `gates`, no benchmarks).

## Estimate
- **Similar work:** Finding 7 (5 files, -9 lines) took ~20 min; this is 3 files removing ~150 lines with no shader changes.
- **Estimate:** **35-45 min** (Gemini Neon).

VERDICT: simplest

---

# T-6456 plan: one GLSL rule and uniform setter for track display-mode colours (drawing finding 7)

Written against master `13489b6d8` (2026-12-13); revised after Opus check (`artifacts/trainworld/claude-reviews/T-6456-check.md`). Paths under `trainworld/`.

## Simplest model and invariant
- **Invariant:** One GLSL definition in `rendererShaders.ts` owns every track display-mode leaf colour function (`levelRgb`, `speedRgb`, `bpFadeRgb`, alongside `profitRgb`/`profitAt` and `directionRgb`), and one `setTrackPaint` helper with one `TRACK_PAINT_UNIFORMS` list owns the shared uniform upload for both track strokes and track chevrons.
- **Why nothing simpler works:**
  - Folding only GLSL leaves the 10 shared uniforms uploaded in two places with mismatched mode names (`u_paint` in `rendererDraw.ts` vs `u_mode` in `oneWayMarks.ts`), so adding a display mode or palette uniform still edits both uploaders and both uniform tables.
  - Folding only the uniform setter leaves the speed ramp, level ramp (3 copies) and blueprint lightening (`0.8` toward `u_bp_off_fade` / `0.45` toward white, 5 copies) repeated across shaders.
  - A shared `trackModeRgb` dispatcher is unnecessary because `STROKE_VS` mixes stroke-only rules (ghost, casing, bad-track flag, `u_kind == 2`, placement exclusions, per-fragment `profitParted`, two-colour Direction split `v_color_l`) into its dispatch; sharing the leaf functions keeps both shaders clear and minimal.

## Changes
- **`app/src/map/rendererShaders.ts`:**
  - Export `LEVEL_RGB_GLSL` (`vec3 levelRgb(float lv)`), `BP_FADE_GLSL` (`vec3 bpFadeRgb(vec3 c, bool swOff)`), and `TRACK_PAINT_GLSL` (combining `LEVEL_RGB_GLSL`, `DIRECTION_GLSL`, `PROFIT_GLSL`, `BP_FADE_GLSL`, and `vec3 speedRgb(float v)`). None of `LEVEL_RGB_GLSL`, `SPEED_RGB_GLSL`, or `BP_FADE_GLSL` declare uniforms; each goes after the host shader's uniform declarations (`DIRECTION_GLSL` keeps its own `u_heading`).
  - Have `TOUCHED_GLSL` call `bpFadeRgb(c, swOff)` when `lighter` is true.
  - Export `TRACK_PAINT_UNIFORMS` (`u_paint`, `u_level_colours`, `u_heading`, `u_casing_rgb`, `u_profit`, `u_profit_n`, `u_track`, `u_bp_off_rail`, `u_bp_off_fade`, `u_level_hide`), `TrackPaint` interface, and `setTrackPaint(gl, u, paint)` (binds `profitTex` on `TEXTURE12`, restores `TEXTURE0`, resolves `mode === 3 && !profitTex ? 0 : mode` once).
  - In `STROKE_VS`: replace `${DIRECTION_GLSL}`, `${TOUCHED_GLSL}`, `${PROFIT_GLSL}` with `${TRACK_PAINT_GLSL}` then `${TOUCHED_GLSL}` (so `bpFadeRgb` precedes `touchedRgb` and nothing is defined twice); call `levelRgb(...)` and `speedRgb(a_speed)`.
  - In `STROKE_FS`: include `${BP_FADE_GLSL}` before `${TOUCHED_GLSL}`.
- **`app/src/map/oneWayMarks.ts`:**
  - In `VS`: rename `u_mode` to `u_paint`; replace `${DIRECTION_GLSL}` and `${PROFIT_GLSL}` with `${TRACK_PAINT_GLSL}`; keep a 4-line `if/else` calling `directionRgb`, `levelRgb`, `speedRgb`, `profitRgb(profitAt(..., a_along))` and one `if (bp) col = bpFadeRgb(col, swOff)` for modes 1-4 (mode 0 stays `swOff ? u_bp_off_rail : bp ? u_bp_rgb : u_track`).
  - Narrow `TrackChevronStyle` to `{ paint: TrackPaint; bpRgb: Float32List; darken: number; apartPx: number }`.
  - In `OneWayChevrons.init`: spread `...TRACK_PAINT_UNIFORMS` in `uniforms(...)`.
  - In `OneWayChevrons.draw`: call `setTrackPaint(gl, u, tr.paint)` when `tr` is set; in the `else` branch (loop chevrons), zero `u_paint`, `u_profit_n`, `u_darken`, `u_apart`, `u_level_hide` as before.
- **`app/src/map/gradeMarks.ts`:**
  - Include `${LEVEL_RGB_GLSL}` in `FS` after its uniform declarations and replace the inline `M_RAMPEND` level blend with `levelRgb(v_s.y)`.
- **`app/src/map/renderer.ts`:**
  - In `NetworkRenderer.init`: spread `...TRACK_PAINT_UNIFORMS` into `this.strokeU`.
- **`app/src/map/rendererDraw.ts`:**
  - In `strokeUniforms`: construct `paint: TrackPaint` once, call `setTrackPaint(gl, u, paint)`, and return `paint` on `Ctx2` (flowing into `Ctx3`).
  - In `trackChevronStyle`: reuse `c.paint` (or `{ ...c.paint, mode }` when `mode !== c.paint.mode`), keeping `darken` outside `TrackPaint` since it depends on the passed `mode`.

## Readers, from a search
- **`PROFIT_GLSL`** (owner `rendererShaders.ts:81`, becomes module-private): `rendererShaders.ts:245`, `:601`; `oneWayMarks.ts:15`, `:429` (replaced by `TRACK_PAINT_GLSL`).
- **`rampBlend`** (owner `rendererShaders.ts:70`, becomes module-private): `rendererShaders.ts:76`, `:94`; `oneWayMarks.ts:15`, `:387` (deleted).
- **`DIRECTION_GLSL`** (owner `directionColour.ts:67`, unchanged): `rendererShaders.ts:21`, `:243`; `oneWayMarks.ts:16`, `:428` (now pulled in via `TRACK_PAINT_GLSL`).
- **`u_mode`** (owner `oneWayMarks.ts:402`, renamed `u_paint`): `oneWayMarks.ts:436`, `:485`, `:488`, `:493`, `:498`, `:593`, `:668`.
- **`TrackChevronStyle`** (owner `oneWayMarks.ts:540`): `oneWayMarks.ts:572`; `rendererDraw.ts:446` (`trackChevronStyle`).
- **`STROKE_VS`** (owner `rendererShaders.ts:124`, width/band slice untouched): `renderer.ts:415`; `strokeWidth.test.ts:30-40`; `bandConstants.test.ts:30`, `:180-182`.
- **`u_level_colours` / `u_bp_off_fade` / `u_bp_off_rail` / `u_track` / `u_heading` / `u_casing_rgb`** (shared paint uniforms, owner `setTrackPaint`): `renderer.ts:430`; `rendererDraw.ts:149-153`, `:173-179`, `:202-203`; `oneWayMarks.ts:593`, `:668-684`; `gradeMarks.ts:116`, `:155`, `:327` (keeps its own `u_level_colours` upload, shares `LEVEL_RGB_GLSL`).

## Deletes
- `oneWayMarks.ts`: `SPEED_BLEND_CHEV`, the 4 repeated blueprint-mix lines, the inline level-ramp math in `VS`, the 10 repeated uniform fields on `TrackChevronStyle`, and their 10 individual `gl.uniform*` uploads in `OneWayChevrons.draw`.
- `rendererShaders.ts`: `SPEED_BLEND` constant, `export` on `rampBlend` and `PROFIT_GLSL`, inline level-ramp math in `STROKE_VS`, separate `${DIRECTION_GLSL}` and `${PROFIT_GLSL}` lines in `STROKE_VS`.
- `gradeMarks.ts`: inline level-ramp math in `M_RAMPEND`.
- `rendererDraw.ts`: 10 individual track-paint `gl.uniform*` calls in `strokeUniforms`, and duplicate `headingTable`/`rgbf` construction in `trackChevronStyle`.

## What the player will see
Nothing. Pure internal refactor: track strokes, one-way track chevrons, and ramp-end marks produce identical colours in every display mode (Line, Level, Speed, Profit, Direction) and in both light and dark themes. No player text changes and no changelog item.

## Edit time and derived state
- **Edit time:** Slightly better (eliminates duplicate `headingTable`/`rgbf` allocations per stroke redraw when track chevrons are visible); zero new loops or scans.
- **Derived state:** None.

## Production files
- `trainworld/app/src/map/rendererShaders.ts#LEVEL_RGB_GLSL#BP_FADE_GLSL#TRACK_PAINT_GLSL#TOUCHED_GLSL#TRACK_PAINT_UNIFORMS#TrackPaint#setTrackPaint#STROKE_VS#STROKE_FS`
- `trainworld/app/src/map/oneWayMarks.ts#VS#TrackChevronStyle#OneWayChevrons`
- `trainworld/app/src/map/gradeMarks.ts#FS`
- `trainworld/app/src/map/renderer.ts#NetworkRenderer`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#trackChevronStyle`

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts`
- `npm run test:ts --prefix trainworld/app src/map/bandConstants.test.ts`
- Screenshot + warning check on the real NYC save (`T-007-real-nyc.save`) at chevron zoom across display modes (Level, Speed, Profit, Direction), compared against master (expecting 0 pixel diff and zero `"not drawn"` console warnings from `compileOptional`), saved to `artifacts/trainworld/review/T-6456-*.png`.
- `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** Any WebGL shader compile error, `"not drawn"` console warning, non-zero pixel diff vs master in any display mode, or failure in `strokeWidth.test.ts`/`bandConstants.test.ts` stops the build.
- **Budget:** Typecheck + 2 unit tests + colour screenshots vs master (no benchmarks).

## Estimate
- **Similar work:** Small 5-file map tidy removing ~60 production lines, no Rust/WASM rebuild needed.
- **Estimate:** **35-45 min** (Gemini Neon).

VERDICT: simplest
