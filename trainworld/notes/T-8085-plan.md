# T-8085 plan: the finished line layout's working arrays go

**Call made mid-build, 12-28 23:09 (orchestrator, answering t8085's question 1):** I'm running it now from your tree; don't run it yourself. Finish the note's part on the workers' empty WASM and report; leave one line in the note, 'Measured by the orchestrator: ...', which I fill in. Question: "T-8085 close check wants the missing t8085-drop-layout proof. The launch Decision reserved measurement for you and forbade extra measuring. Should I now run node trainworld/checks/memory-breakdown.mjs big --snap --label t8085-drop-layout once and compare it here, or are you running it? I recommend I run it now if you have not started it, to satisfy Proof without duplicating the run."

By Astra, 2026-12-28, on a fresh measurement of the big save.

## T-8085 — settled big save

**The simplest cut is to stop keeping the finished line layout's working arrays.** The clock has already copied their contents into the drawing rows. I would build that first.

One correction to the brief: the supplied measurement has **three solving workers and one auxiliary worker**, despite the description saying one. It records 336 lines, 5,884 stations and 204 open zones.

Source below abbreviated as **JSON** = `artifacts/trainworld/t5382/t8085-master-big.json`, lines 314–374. All MB use 1,048,576 bytes.

## Where the memory goes

| Owner | MB | What holds it | Evidence |
|---|---:|---|---|
| Page | 438 | 138 JS, 299 buffers | Measured, JSON:490–497 |
| Clock worker | 669 | 210 JS, 459 buffers | Measured, JSON:474–481 |
| Clock WASM | 279 | Simulation and track model | Measured, JSON:480,892–894 |
| Demand solving workers | 1,988 | 1,764 WASM, 224 JS and buffers | Measured, JSON:435–442,450–465 |
| Demand auxiliary worker | 71 | 33 WASM, 38 JS and buffers | Measured, JSON:466–473 |
| Graphics process | 568 | Map, overlay, textures, buffers and driver allocations | Measured, JSON:318–324 |
| Remaining workers together | 54 | MapLibre, demand sums and terrain | Measured, JSON:427–434,443–449,482–489 |
| Renderer outside used heaps | 673 | Native allocations, unused heap capacity, browser rendering | Inferred by subtraction |
| Browser and utilities | 80 | Chrome's remaining processes | Measured, JSON:319–324 |
| **All processes** | **4,819** | **Settled at 741 seconds** | **Measured, JSON:314–318** |

Rounding accounts for the one MB difference. The GPU process figure is private memory, not a measurement of physical graphics-card memory.

Bucket calculation checked against `trainworld/checks/memory-breakdown.mjs:36–54` and `trainworld/docs/memory-breakdown.md:39–49,244–259`.

### Inside those totals

These rows overlap the owner totals above.

| Holder | MB | Cause |
|---|---:|---|
| Demand solving allocator live | 852 | Measured. The three workers report 251 + 359 + 242. JSON:330–354 |
| Solving WASM above live allocations | 912 | Inferred. Memory retained after larger allocations. It cannot simply be freed by dropping a JS array. `trainworld/docs/memory-breakdown.md:61–64` |
| Renderer WebGL contexts | 123 | Measured. JSON:593–594,613–614. Overlaps browser memory accounting. |
| Page's main strokes and places | ~52 | Inferred. About 328,000 track and 393,000 line segment slots, including room, at 62 and 58 bytes respectively, plus places. JSON:1216–1218,1241–1263 |
| Page's train samples and phases | ~44 | Inferred from roughly 786,000 samples at 40 bytes each and the measured phase table. JSON:1211–1213,1231–1238,1276–1303 |
| Clock's original packed line rows | 49 | Measured. JSON:902–904. Used to recognise unchanged lines and lay them out again. |
| Clock's finished layout reply | ~80 | Inferred. Measured 28 MB of places plus approximately 52 MB of packed rows, assuming one view. JSON:907–909 |
| Clock's unnamed buffer chains | 54 | Measured. JSON:897–899. I cannot establish their owner or whether they duplicate anything. |
| Page's unnamed buffer chains | 25 | Measured. JSON:1201–1203. Same uncertainty. |

The snapshot identifies 248 MB of page buffers against 299 MB in the context reading. It identifies 686 MB in the clock **including** its 279 MB WASM. The remaining differences are unattributed.

`trainworld/checks/lib/heapsnap.mjs:63–88` follows the first strong holder and groups the largest 30 paths. It cannot prove that two differently named holders own independent copies.

## Held twice, largest first

Sizes below describe the second representation. They are not additive savings.

### 1. Clock's completed layout reply — approximately 80 MB

**Read.** `trainworld/app/src/workers/linePlaces.ts#settlePass:120–135` assigns the entire `pass` to `settled`, including `rows` and `places`.

`trainworld/app/src/workers/railPolylines.ts#lineRailsOf:245–274` copies coordinates and places into new arrays. The caller replaces the returned key with the original simulation key.

Only `keys` and `traffic` are subsequently consulted by `ofRows`, `madeOf`, `placesFinal` and `askPlaces`, at `linePlaces.ts:55–80`.

**Inferred size.** The measured 28 MB place table represents about 1.05 million points at 28 bytes each. Packed coordinates cost 48 bytes per point, plus 136 bytes per row.

`trainworld/app/src/map/linePlace.ts:3–9`, `trainworld/app/src/workers/railPolylines.ts:15,183–206`, `trainworld/sim/src/track/wasm/bundles.rs:39–46`.

I cannot directly identify the packed reply's backing store in the snapshot. With two views the coordinate estimate would be smaller. The 28 MB place table alone clears the threshold.

**Drop:** retain only `{ keys: pass.keys, traffic: pass.traffic }` in `settlePass`.

**Player cost:** none expected. No extra calculation, copying, redraw or edit work.

### 2. GPU stroke buffers and places — approximately 61 MB

**Read and inferred.** About 640,000 live segments at 66 bytes, a quarter extra room, and the places texture. The page retains its approximately 52 MB source alongside them.

`trainworld/app/src/map/rendererStrokes.ts#slotted:284–316`, `#strokePlaces:134–150`, `trainworld/app/src/map/strokeSlots.ts:26–32`.

The GPU reads these during drawing. The page reads the originals for picking, gathering visible segments, applying edits and restoring graphics.

`trainworld/app/src/map/pick.ts#topSeg:156–169`, `trainworld/app/src/map/strokeGather.ts#fill:130–160`, `trainworld/app/src/map/renderer.ts#restore:1315–1355`.

**Drop:** removing the GPU copy means uploading again to draw. Removing the page copy means replacing picking and gathering and requesting a new network after graphics loss.

**Player cost:** slower drawing or interaction. Keep both.

### 3. Clock's drawing pieces beside page strokes — approximately 50 MB

**Read and inferred.** The clock retains world-coordinate pieces. The page receives separately packed local coordinates. The clock's pieces use larger coordinates but omit some repeated fields.

`trainworld/app/src/map/trackStrokes.ts#pack:203–231`, `trainworld/app/src/map/network.ts:329–340`, `trainworld/app/src/map/strokePost.ts:27–35,189–198`.

The clock reads them on incremental edits and when the drawing origin moves.

`trainworld/app/src/workers/clockPost.ts#netForPost:227–255,309`, `trainworld/app/src/workers/clockMain.ts#redrawNetwork:971–976`.

**Drop:** discard the clock drawing cache after posting and rebuild from the world when needed.

**Player cost:** small edits become whole-network builds. Keep it.

### 4. GPU's two cached drawing layers — approximately 48 MB at four samples

**Read and inferred.** At the measured 1098 × 823 overlay, two multisampled colour buffers, shared depth/stencil and two resolved textures cost 56 bytes per pixel at four samples. The actual sample count was not recorded.

JSON:375–387. `trainworld/app/src/map/strokeCache.ts#fits:60–67`, `#allocate:88–127`.

`trainworld/app/src/map/rendererDraw.ts:97–108,490–501,1032` reuses these pictures while the camera and styling stay unchanged.

**Drop:** draw directly each frame instead of keeping the layers.

**Player cost:** redraw the network even while watching moving trains on a stationary map. Keep it.

### 5. Train tables across clock, page and GPU — approximately 44–60 MB per representation

**Read and inferred.** The page holds approximately 44 MB. The clock retains the corresponding tables in world coordinates. The GPU holds separately packed textures with slot room.

`trainworld/app/src/map/network.ts:351–366,423–432`, `trainworld/app/src/map/rendererTrains.ts#trainSrc:173–201`, `trainworld/app/src/map/trainSlots.ts:107–122`.

The clock compares them on edits. The page checks train positions and visibility. The GPU reads them every frame.

`trainworld/app/src/workers/clockPost.ts:232–244`, `trainworld/app/src/map/trainCull.ts#buildBlocks:31–32`, `trainworld/app/src/map/trainGuard.ts:401,839`, `trainworld/app/src/map/rendererDraw.ts#bindTrainTextures:1395–1415`.

**Drop:** rebuild or resend tables when needed, or move train positioning entirely onto the CPU.

**Player cost:** slower edits or more work every frame. Keep them.

## The earlier note's proposals

**On the edge.** Extra zoom bands can be expensive, but this run contains no pan and gives no count of completed bands. I cannot establish a removable 20 MB here.

`trainworld/app/src/map/rendererStrokes.ts#workBand:728–764` retains them. `#pickStrokes:518–526` reuses them. `#carryLod:878–892` already releases unused bands on edits. Eviction means rebuilding when revisiting a zoom.

The three individual array cuts in `trainworld/notes/T-8085.md:15–19` do not clear the threshold on this save. I would leave them out.

## Build plan

Keep the original line keys and traffic widths once. Let the completed worker reply die immediately after `settlePass` has built the independent drawing rows. No eviction policy, new cache or repair step.

In `settlePass`, replace `settled = pass` with `settled = { keys: pass.keys, traffic: pass.traffic }`.

## Production files
- `trainworld/app/src/workers/linePlaces.ts#settlePass`

## Proof

Run the existing tests in `trainworld/app/src/workers/linePlaces.test.ts:111–147,172–235,258–275` for unchanged lines, edits, stale replies, failure and Traffic.

Make one comparable measurement using the original automatic worker selection:

```text
node trainworld/checks/memory-breakdown.mjs big --snap --label t8085-drop-layout
```

Require the same save, three solving workers, one auxiliary worker and no errors. The `places@Object <- settled` holder must disappear. Expect at least 28 MB less retained clock data, potentially around 80 MB. Check clock buffers and snapshot totals together.

Loading, small edits, Traffic switching, zooming, picking and train drawing must not get slower. This change adds no work to those paths.

**PASS — build the one-line lifetime cut first.** The larger apparent copies have active readers. The zoom proposal needs a flight measurement before it earns its complexity.

VERDICT: simplest
