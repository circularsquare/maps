# T-6938 plan: build tool marks keep their DOM nodes while the camera moves

Written 12-18 against master 827a0387e (T-6948, T-6949, T-6951, T-6952, T-6953, T-6963, T-6936, T-6937 and T-6894 in),
read only, nothing run. Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`.

## Simplest model and invariant
- **What happens now.** `Tools.place` runs on every MapLibre frame and calls `placeMarks`. Every build tool writes its
  marks by throwing the old DOM away and inserting new nodes:
  - the cursor tag: `showTag` does `replaceChildren` with rows `helpLines` or `placementTag` just built, then `waitSpin`
    prepends a new spinner while a click waits (so the spinner restarts its animation every frame);
  - the station ghost's groups: `mergeBoxes`, `ghostPlatforms` and `pickPreview` each `replaceChildren` with new paths;
  - the track tool's marks: `el()` clears every mark's content (`textContent = ""`) on every call, so the curve labels
    (`setCurveLabel` then misses its cache) and the slot arrows are rebuilt every frame;
  - the bus, ferry and building tools and the port kind write their route ghost with `svg.innerHTML` and their tag with
    `replaceChildren` on every `place()`.
  T-6894's shift covers only a drag pan with the station tool snapped on a flat map. Open ground, arrow keys, the glide,
  wheel zoom and all other tools still insert nodes every frame. Each insertion costs a style pass that grows with the
  page (notes/pan-lag-world-size-2026-12-17.md; T-6936 cut it from 11.5 to 0.5 ms an insertion on asianita).
- **Store once.** The live DOM is the one copy of each mark. Producers keep building what the mark should show (detached
  nodes or an SVG string, as now), and one helper writes it into the live mark by keeping every node that matches.
- **Invariant:** a build tool mark gains or loses a DOM node only when the rows or shapes it shows change in number or
  kind. On every other frame it writes only the text and attributes that differ. Camera moves with unchanged content
  therefore insert nothing.
- **The helper, `keepKids(parent, next)`** (screenPlace.ts, beside `placeAt`, the module every mark already goes
  through). It walks the children by index:
  - equal (`isEqualNode`): keep the old node;
  - same node type and name: text nodes get the new `data`; elements copy differing attributes, drop missing ones, and
    recurse into the children (copy `childNodes` to an array first, since appending moves nodes);
  - otherwise: `replaceWith`;
  - extra old children are removed.
  **`keepHtml(svg, html)`** parses the string once through a reused `<template>` (wrapped in `<svg>` for the SVG
  namespace) and calls `keepKids`.
- **Why nothing simpler works.**
  - *Skip the write when the content is equal:* covers a pan with the same tag text, but wheel zoom changes every ghost
    path and the draw tools' ghosts move in screen px every frame, so those would still rebuild every node. The
    by-index keep is about 15 lines more and covers them.
  - *Preact components for the tags:* Preact already diffs, but every row producer (`placementTag`, `factRow`, `chip`,
    `lineBullets`, `deleteTag`, `withName`, `portMarks`) builds real DOM. Converting them is a large change across
    trackTagRows.ts. `keepKids` adapts at the one write point and leaves them alone.
  - *Widen T-6894's shift to more branches:* a shift is right only for a pure translation. Arrow keys and the glide
    change the hover, and zoom changes the scale.
  - *A pool per site (like `CurveLabelPool`):* one pool per group or tag would make seven copies of the same idea.
- **Track rules:** none touched. 0 rows added, 0 removed.

## Places that change
- **screenPlace.ts:** new `keepKids` and `keepHtml`. Update the header comment so it says that mark content is written through them.
- **labelLayout.ts `tagLines`:** builds its row divs as now and writes them with `keepKids` (stop tags, track hover,
  diagram and bus stop tags get the same reuse for free).
- **toolMarks.ts `showTag`:** turns `content` into nodes (a string becomes one text node), adds the click-waiting
  spinner itself (`clickWaiting(tk)` and no `.spin` in the content: an `i.spin.row-dot` first in the first element row,
  else first in the list, which is what `waitSpin` produces today), then `keepKids(tk.tag, nodes)`. It still sets the
  class and the place.
- **toolMarks.ts `placeMarks`:** the slot-target mark writes its arrow with `keepKids(m, [wayArrow(...)])`, not `append`.
- **stationTool.ts `el`:** sets the class and clears the content only when the class changes. A mark that keeps its
  class keeps its children, so `setCurveLabel`'s cache works for the track tool's curve labels.
- **stationTool.ts `mergeBoxes`, `ghostPlatforms`, `pickPreview`:** `keepKids(g, kids)` for `g.replaceChildren(...kids)`.
- **stationTool.ts `stationRings`:** sets a label's text only when it differs.
- **stationTool.ts `lastPlacedName`:** kept answer on `tk` keyed on `tk.lastPlaced` and `clickWorld()` (both
  identities), like `tripsNear`'s `nearKept`. Today it loops every station in the save on every station-tool frame
  that rebuilds (3,207 on asianita).
- **tools.ts `Tools`:** field `lastKept` next to `nearKept`.
- **toolWait.ts `waitSpin`:** keeps only the branch for a hidden tag (the spinner alone by the click, through `showTag`).
  The in-row prepend goes, because `showTag` now adds the spinner.
- **stationPort.ts `portMarks`; busDraw.ts, ferryDraw.ts, buildingDraw.ts `place`:** `keepHtml(this.svg, parts.join(""))`
  instead of `innerHTML`. Their `placeTag`: `keepKids(tag, rows)` instead of `replaceChildren`.

## Readers, from a search
- **`showTag`** (owner toolMarks.ts:376): toolMarks.ts:239, :258, :273, :274, :276, :289, :292, :306, :343, :346, :357,
  :359, :362, :368; toolWait.ts:168; stationPort.ts:85, :87, :90, :94, :105 (through the callback at toolMarks.ts:258).
- **`tagLines`** (owner labelLayout.ts:70): labelLayout.ts:76 (`tipBeside`, used by capacityMarkers.ts and
  reversalMarks.ts), diagram/view.ts:1302, busStops.ts:284, stopMarkers.ts:1169, trackHover.ts:477.
- **`el` / `tk.marks`** (owner stationTool.ts:358): toolMarks.ts:157, :173, :174, :180, :185, :198, :206, :214.
- **`setCurveLabel`** (owner trackTagRows.ts:402): trackTagRows.ts:425 in `placeCurveLabels`, called from toolMarks.ts:185
  and `CurveLabelPool` (trackTagRows.ts:440).
- **Ghost groups:** `mergeBoxes` stationTool.ts:469, `ghostPlatforms` :471, `pickPreview` :472, all from `stationGhost`
  (owner stationTool.ts:455, called only from toolMarks.ts:319). The CSS reading them is style-screens.css:461-469 (by class, unchanged).
- **`waitSpin`** (owner toolWait.ts:159): tools.ts:867. It reads `tk.tag` at toolWait.ts:161-165.
- **`lastPlacedName`** (owner stationTool.ts:336): toolMarks.ts:390. `tk.lastPlaced` (owner tools.ts:152) is written at
  stationFree.ts:174, stationTool.ts:244, :344 and read at tools.ts:446, toolMarks.ts:121.
- **SVG ghosts:** busDraw.ts:1299, ferryDraw.ts:1268, buildingDraw.ts:593, stationPort.ts:103. **Draw tool tags:**
  busDraw.ts:1350, ferryDraw.ts:1322, buildingDraw.ts:623.
- **Tag content read elsewhere:** checks/t3109-loopclick.mjs:220, :253; t3149-clicks.mjs:37; t2430-station-tag.mjs:59;
  busdrag-extend.mjs:24 (innerText or textContent, unchanged by reuse); toolTouch.ts:151, :171-175 (display and size
  only); tools.ts:373 `tagShown` (display only).

## Deletes
- `el`'s unconditional `m.textContent = ""` (it now runs only on a class change).
- `replaceChildren` in `showTag`, `tagLines`, `mergeBoxes`, `ghostPlatforms`, `pickPreview` and the three draw tools' `placeTag`.
- `svg.innerHTML =` in busDraw, ferryDraw, buildingDraw and stationPort.
- `waitSpin`'s in-row prepend branch.

## What the player will see
Nothing new. Panning, arrow keys, the glide and wheel zoom with any build tool look the same and cost a little less
per frame. The tag, ghost, curve labels and route ghosts stay where they are today. One small fix comes along: while a
click waits, the tag's spinner keeps turning during a pan, where today it restarts every frame and looks stuck. No new
player text. No changelog item unless the bench shows a clear gain ("Panning with a build tool is smoother", the
orchestrator's call).

## Not asked for
- Idea, not built: arrow-key pans and zoom with the station tool snapped at a node still run `boxParts` and
  `outsideSide`, which filter every edge in the world per frame (`w.edges.filter`). An index by node (the tools' existing
  `edgesAt_`) would make that frame cost independent of save size. File it as a follow-up if this landing's bench still
  shows station-tool zoom frames slower than track-tool ones?

## Edit time
Nothing per edit or preview. Per frame the plan adds one `isEqualNode` per tag row or ghost path (a handful). It removes
one whole-save loop (`lastPlacedName` over every station) from each station-tool frame that rebuilds. No cache is
skipped.

## Derived state
- `tk.lastKept`: one writer (`lastPlacedName`), keyed on two identities, so it can't go stale.
- Otherwise none. The live DOM is the only copy of each mark, and `keepKids` only writes toward what the producer built
  this frame.

## Production files
- trainworld/app/src/map/screenPlace.ts#keepKids#keepHtml
- trainworld/app/src/map/labelLayout.ts#tagLines
- trainworld/app/src/map/toolMarks.ts#showTag#placeMarks
- trainworld/app/src/map/stationTool.ts#el#mergeBoxes#ghostPlatforms#pickPreview#stationRings#lastPlacedName
- trainworld/app/src/map/tools.ts#Tools
- trainworld/app/src/map/toolWait.ts#waitSpin
- trainworld/app/src/map/stationPort.ts#portMarks
- trainworld/app/src/map/busDraw.ts#place#placeTag
- trainworld/app/src/map/ferryDraw.ts#place#placeTag
- trainworld/app/src/map/buildingDraw.ts#place#placeTag

Overlap: tree t5900 changes ferryDraw.ts (a merge risk only; the edit here is two lines). No other open tree touches these files.

## Done command and tests
- `npm run check --prefix trainworld/app`
- One game run (App logic budget) with `node trainworld/checks/play.mjs` on a fresh Berlin game (`?new=1`; US packs are
  offline). Fixture: T-6894's run (notes/T-6894.md). Lay one straight segment with `act.drawTrack`. A `MutationObserver`
  (childList, subtree) on `tools.tag` and `tools.box` counts added nodes per camera step. The run must show:
  - **station tool on open ground:** 15 `map.jumpTo` steps of a few px each (the arrow-key and glide case: the pointer
    stays still, the hover changes) add no node to the tag on any step where its row count stayed the same;
  - **station tool snapped on the segment's middle**, after the worker's answer: 10 wheel steps about the pointer add
    no node to the tag or the ghost's groups, and the ghost's `d` attributes do change (it really redrew);
  - **track tool with a segment started:** 15 jumpTo steps add no node to the tag or `tk.marks` on any step where the
    tag's row count and the curve label count stayed the same;
  - **bus tool with two points placed:** 10 jumpTo steps add no node to its SVG;
  - after the steps, the tag's text equals what a fresh `replaceChildren` of the same content gives, so reuse changed
    nothing a player reads. One screenshot of the station tag and ghost after the wheel steps, saved as
    artifacts/trainworld/scratch/t6938/t6938-zoom.png.
- `node trainworld/checks/gates.mjs --change refactor`
- No unit test. The claims are node identity and counts, and the run checks them.

## Measuring before and after (orchestrator; a bench builder, after the tree is ready)
- Save `artifacts/trainworld/perfbench/saves/asianita-day633.save` (no NYC while US data is offline). Dists
  `<b>-master` and `<b>-tree`, back to back in one hold, master first, for `--tool station` and then `--tool track`:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/fps_bench.mjs <dist> --save asianita-day633 --workers 0 --tool station --label <b>-master-station"`.
  About 3 minutes each, 4 runs.
- Report each phase (drag_pan, street_pan, city_pan, zoom_sweep): fps, p95 ms, jank, overlayDrawMs.
- **Stop rule:** if the tree's p95 in city_pan or zoom_sweep (the phases that rebuild on master) is above master's in the
  same hold for either tool, report all four runs and stop (no retry). Expect a small gain, about 1 ms a frame from the
  T-6936 figures (0.5 ms an insertion plus building), so a tie is possible. In that case the game run's node counts are
  the result.

## Goals
None is made less true. Performance 1 to 3 are about edit waits and loading; this touches neither. No refusal, rollback
or undo is added.

## Estimate and builder
- About 90-110 lines added and 30 removed over 10 files. The helper is about 30 lines and the rest are one- or two-line
  swaps. Similar finished Astra runs: T-6894 (+59 -12) 10 min, T-6937 (+48 -32) 31.5 min, T-6948 32.9 min, T-6949
  (+114 -62) 3.7 min plus a follow-up. **About 35-50 minutes**, one run plus the game check.
- Builder: **Astra** (app code only; docs/orchestrator.md "Which model does what"). Code review by Neon.

VERDICT: simplest
