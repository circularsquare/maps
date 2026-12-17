# T-6894 plan: the station ghost, rings and tag are built once per change and only moved while the map pans

Written 12-17 against master bf5d8e167, read only (nothing run). Starting point: notes/T-6891-survey.md section 2
("Station tool `place()` every frame") and fix B; T-6892 (landed e5d9c4d2e) already stops the hover being worked
out again on a drag pan. Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`.

## Simplest model and invariant
- **What happens now.** `Tools.place` runs from `afterMapFrame` on every MapLibre frame and calls `placeMarks`
  (toolMarks.ts). With the station tool on track, every frame: `checkGhost`, `stationRings`, `stationGhost` (`boxParts`
  with `w.edges.filter` at node spots, `outsideSide` filtering every edge per node walked, `pickSpans`, then
  `mergeBoxes`, `ghostPlatforms`, `pickPreview` making new SVG paths and `replaceChildren`), then `helpLines`
  (`pickWords` with `stations.find`, `lastPlacedName` looping every station, new divs, a Preact `render` of the kind
  icon) and `showTag` (`replaceChildren`). Style and layout are recalculated on top. During a drag pan none of the
  inputs change: T-6892 keeps `tk.hover` and the verdict the same object for the whole drag.
- **Store once.** The snapped station branch of `placeMarks` records what it built from (the key below) and the
  screen point of one map spot (the hover's lx, ly). On a later call with an equal key it builds nothing: it moves the
  ghost, the rings, the snap ring (the red refusal mark) and the tag by the change in that spot's screen point.
- **Invariant:** the station marks are rebuilt only when something they show changed; otherwise each is moved by the
  same screen shift as the map under it, landing within 0.5 px of where a rebuild would put it.
- **Why a shift is exact.** The camera has no pitch (mapView.ts `maxPitch: 0`). With zoom and bearing unchanged and the
  flat map (`overlay.cam.globe === null`, overlay.ts; the globe blends in below zoom 12, gl.ts `Camera.t`), a pan is a
  pure translation of every screen point. All four marks are placed at screen points of map spots with contents drawn
  relative to that point (ghost paths relative to `shape.x/y`, ring radii, tag offset 14, 12), so translating them is
  what a rebuild would draw. Zoom, bearing or the globe in the key send everything else down the full rebuild.
- **The key** (compared item by item with `===`):
  - `tk.hover`, `tk.verdict()` (both objects; a new pointer move, guess or worker answer is a new object), `tk.ghostSpent`
  - the real station name under the pointer (`realStationUnder`, a string; real station regions load while the map
    rests, and this is a spatial lookup, cheap)
  - `clickWorld()` and `tk.pickNet` (both kept objects until the world or pending patches change, clickMap.ts),
    `heldLegs()` (cellLegs.ts), `tk.lastPlaced`, `unitMetres()`, `stationKind.peek()`
  - `map.getZoom()`, `map.getBearing()`, the flat-map flag, and the station style numbers the ghost reads (`ringPx`,
    `linePx`, `halfPitchPx`): `renderer.stationStyle` is a new object every draw (rendererDraw.ts, the line that sets
    `rnd.stationStyle`), so its identity can't be in the key.
- **Inputs outside the key.** The station settings (`buildPlatform`, `buildTramPlatform`, `stationKind`,
  `stationTemplate`, `stationTracks`) already redraw through the constructor effect that clears `hoverInput`
  (T-6892); that effect also clears the kept key. A language change mid-hover keeps the old tag words until the pointer
  moves (accepted; the page reloads its strings anyway).
- **Scope.** Only the snapped branch (station tool, rail or tram kind, `h.kind !== "free"`, no open-ground first click,
  not port, not bus). It is where the cost is and what players use on track. The open-ground, BRT and port branches
  rebuild as today, and clear the kept key so a switch back rebuilds once.
- **Where a shift needs each element's last point.** `placeAt` (screenPlace.ts, the one placer every mark goes
  through) also writes the unrounded point it placed at (x + dx, y + dy) and its rounding into a module `WeakMap`; a
  new `shiftPlaced(el, ddx, ddy)` places the element at that point plus the shift (same rounding) and records the new
  point. Rounded elements (tag, ring) therefore round from the unrounded point each frame and never drift.
- **Why nothing simpler works.** Moving one wrapper element instead: the tag lives outside the marks layer
  (tools.ts constructor, so no demand tag covers it, T-526) and pending station ghosts share the layer and are placed
  on their own, so one wrapper can't carry all four. Throttling the hook (as stationLabels does while moving) would let
  the ghost lag the map. Caching only `lastPlacedName` and the edge filters still leaves new SVG paths, new tag divs and
  the layout recalc every frame.
- **Track rules:** none touched. Rows added 0, removed 0.

## Places that change
- **toolMarks.ts `placeMarks`:** at the top, for the station tool, compare the key with `tk.stationKept`; on a match
  call a new local `shiftStationMarks(tk)` (moves `tk.ghost`, `tk.rings`, `tk.ring`, `tk.tag` by the anchor's shift with
  `shiftPlaced`, updates the recorded anchor point) and return. Otherwise clear `tk.stationKept` and run as today; at the
  end of the snapped branch (after the tag is shown or hidden) write the key and the anchor's screen point. The key is
  built by one helper in the same file, used both to compare and to write.
- **tools.ts `Tools`:** the field `stationKept` (key, anchor lx/ly, anchor screen point), null by default; the
  constructor's station-settings effect clears it beside `hoverInput`.
- **screenPlace.ts `placeAt`:** records its placed point; new `shiftPlaced`.

## Readers, from a search
- **`placeMarks`:** tools.ts:864 (`Tools.place`), its only caller; owner toolMarks.ts:104.
- **`Tools.place` from frames:** tools.ts:200 (`overlay.afterMapFrame.push(() => this.place())`); every other `place()`
  call (stationTool.ts:130, :966, :990; stationFree.ts:60, :135, :168; stationPort.ts:59; trackDraw.ts, toolWait.ts,
  toolTouch.ts, toolDelete.ts, tools.ts) goes through the same key, so a state change they follow rebuilds if it
  changed a key item.
- **`stationGhost`:** toolMarks.ts:277, its only caller; owner stationTool.ts:455.
- **`helpLines`:** toolMarks.ts:230 (bus), :248 (open ground), :262 (free spot), :320 (snapped; the one kept).
- **`placeAt`:** 34 calls in 20 files (map/, game/, ui/); owner screenPlace.ts:28. The new record is read only by
  `shiftPlaced`, whose only caller is toolMarks.ts.
- **The settings effect:** tools.ts:213-217; T-6892's `hoverInput` clear sits there.
- **`stationStyle` writer:** rendererDraw.ts:79. **`overlay.cam`:** overlay.ts:81, written at :148.

## Deletes
Nothing.

## What the player will see
Dragging the map with the station tool picked and the pointer on track is smoother: the ghost box, its rings and the
tag stay glued to the same spot on the map as now, without being rebuilt each frame. Zooming, the arrow keys, a fly-to,
moving the pointer and the worker's answer all redraw them exactly as today. No new player text. A changelog item only
if the measure shows a clear gain (area: the orchestrator's pick; "Panning while placing a station is smoother").

## Not asked for
- Her 12-17 words also name the track tool ("while placing track is also quite laggy"). This plan doesn't touch it.
  What is left there per the survey: fix C (the visible track re-sent to the graphics card every moving frame, all
  tools), D (the Snap beside band projecting all track, off by default) and E (the stroke cache while moving). Those are
  T-6891's; no question for her.
- Idea, only if the bench shows a wheel zoom with the station tool is still slow: index `lastPlacedName` by
  (`lastPlaced`, world) and the node-spot edge filters in `boxParts` and `outsideSide` by the tools' existing
  `edgesAt_` map. Not a visible change; a follow-up task if measured.

## Edit time and derived state
- **Edit time:** nothing added per edit or preview. Per frame with the station tool: one key build (a dozen reads and
  one spatial lookup) and one `toScreen`; `placeAt` gains one `WeakMap.set` for every caller (well under 0.1 ms a
  frame at the 400-mark cap of endMarkers).
- **Derived state:** `tk.stationKept` and the placed points. One writer each (`placeMarks`'s snapped branch;
  `placeAt`/`shiftPlaced`); cleared by any other `placeMarks` branch and by the settings effect.

## Production files
- trainworld/app/src/map/toolMarks.ts#placeMarks#shiftStationMarks#stationKey
- trainworld/app/src/map/tools.ts#Tools#constructor
- trainworld/app/src/map/screenPlace.ts#placeAt#shiftPlaced

## Done command and tests
- `npm run check --prefix trainworld/app`
- One game run (App logic budget) through `checks/play.mjs` on a fresh Berlin game (`?new=1`; US packs are offline):
  lay one straight segment with `act.drawTrack`, pick the station tool, hover the middle of it (`act.hover({ edge })`)
  and wait for the worker's answer (`tools.answer` set). It must show:
  - during a mouse drag of the map (Playwright `page.mouse.down`, 20 moves, `up`), the tag's first child and the
    `g.pick-preview` children stay the same DOM nodes on every step (no rebuild);
  - after the drag, the ghost's, rings' and tag's `style.transform` match, within 0.5 px, what a rebuild gives
    (set `tools.stationKept = null`, call `tools.place()`, read them again);
  - one wheel step rebuilds (the tag's first child is a new node).
  One screenshot of the ghost after the drag: scratch/t6894/t6894-drag.png (the orchestrator copies it to review/).
- `node trainworld/checks/gates.mjs --change fix`
- No unit test: the claims are DOM identity and position, checked by the run.

## Measuring before and after (orchestrator; a bench builder, after landing)
- Save: `artifacts/trainworld/perfbench/saves/asianita-day633.save` (her Asia save; no NYC while US data is offline).
- Dists as notes/b6751.md: `<b>-master` and `<b>-tree`. Runs back to back in one hold, master first:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/fps_bench.mjs <dist> --save asianita-day633 --workers 0 --tool station --label <b>-master-station"`,
  then the same on `<b>-tree`. About 3 min each.
- Report per run and phase: fps, p95 ms, jank, overlayDrawMs.
- **Stop rule:** if the tree's `drag_pan` p95 is not below master's in the same hold, report both runs' phases and
  stop (no retry). The three jumpTo phases move the pointer's map spot, so they rebuild as before and should match
  master within noise.

## Goals
No goal is made less true; none is about frame rate. No refusal or rollback added.

## Estimate and builder
- About 60-80 lines (key helper and shift about 40, `placeAt` record and `shiftPlaced` about 15, field and clear about
  5). Similar: T-6892 (+76 -16, Astra, with the bench flag) took one run plus one Berlin follow-up. **About 60-75 min.**
- Builder: Astra (app code). Budget row: App logic (typecheck + 1 game run); the fps runs are the orchestrator's.

VERDICT: simplest
