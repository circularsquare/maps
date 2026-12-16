# T-6269 design round: can line bands and slots run beside the rows at load?

Written 12-16 against master bc31b1de5, read only. Paths under `trainworld/app/src/`. Times are Node, NYC re-saved save,
packing off (notes/T-6269.md part B and L4, T-6751.md, the T-6738 master profile), unless marked guessed.

## Who waits on whom now (one thread, the clock worker)
At load, `clockMain.ts#sendState` -> `stateSteps` runs in one go: before a network is posted, `rowsCanGo` is false, so
there are no yields (clockMain.ts:929-931, :981-992). Then the first state is posted and trips start (`sendTrips`, :1019).
1. **Rows A** (`buildStateSteps`, :663-686): edges with drawn parts and rails (`sEdges` 0.57-0.61 s), nodes (`sNodes`
   0.42-0.46), lines (`sLines`), each line's drawn rows `lineLists` (`sLineRails` 0.27-0.28). About 1.3-1.4 s.
2. **Rows B** (:698-803): ends, syncs, `tablesForRuns` (`sSamples` 0.88 after T-6738), marks, full track, costs,
   phases, buildings. About 1.0 s. Then `complexOfNodes` (`cxOf` 0.23) and the buildings' lon/lat.
3. **Network** (`map/network.ts#networkStepsFrom`): counts and splits, `buildEdges` (`edges.loop` about 0.14), then
   `networkLines.ts#buildLines`: setup and arrays, band rows, **`lineBands` (`lines.bands`, of which corridors 1.24)**,
   plans, **`ribbonSlots` (`lines.slots` 2.0-2.4)**, then strokes and samples. Then speeds, stations, marks, post.
- The first state is about 6.3 s; bands plus slots about 3.4-3.6 s of it, all after rows B.

## What each step needs (from the code)
- `lineBands` reads `s.lines` (paths, run rows, stops), `s.edges`, `edgePts`/`edgeEnds`/rails from `buildEdges`, and each
  line's drawn rows (`drawnRailsOf(r, l)` <- `r.lineRails`, rows A). `ribbonSlots` reads the bands' ribbons, the plans
  (`planOf`: drawn rows, `edgesSeen`, lengths) and `edgePts`. Neither reads rows B, the WASM or `cs` (imports: geo,
  bandConstants, bandRuns, corridors, selfTest, networkEdges types).
- Rows B needs the WASM state, so it cannot leave the clock worker. `buildLines`' setup reads `r.lineTable`/`r.samples`
  (rows B) before the bands (networkLines.ts:914-952), but uses them only after the slots (`makeSamples`, :1237-1247).
- Speeds and stations take `lb`, the lines' result (network.ts:287, :292), so they wait for the slots. Whether stations
  read only the plans (and could also move ahead) was not checked.

## Simplest model (one invariant)
**The first whole build of bands and slots is a pure function of rows A; it runs on a helper worker while the clock worker
reads rows B, and the clock worker then owns the result and the caches as it does today.** Posted state byte-identical:
the same code on structured-cloned inputs (floats and Map order survive a clone). Edits stay inline, as now.

Order after: rows A -> counts, splits, edges loop, band rows, plans -> post inputs to the helper -> rows B, `cxOf`,
buildings -> wait -> strokes, samples, speeds, stations, marks, post. The critical path loses min(helper's 3.4-3.6 s,
the clock's rows B plus `cxOf`, about 1.2-1.3 s) minus the input clone on the clock side.

## What would have to change
1. **Caches that can move.** `BandState.last.out` holds functions (`rule`, the ribbon's `place`/`at`, lineBands.ts:40-44,
   :80, :1246), and `lineBands` and `ribbonSlots` find what changed by object identity (`pts.get(e) === was.pts.get(e)`,
   lineBands.ts:107, :877). Caches built on the helper's clones would make the first edit look whole. Either the caches become plain
   data rebuilt into closures and re-pointed at the clock's own arrays on adoption (a second copy to repair, which the
   project avoids), or the first edit after load runs whole (about +3.5 s on that edit), or the clock worker rebuilds them
   inline after the post (3.5 s of the clock worker while trips start).
2. **A gap to overlap in:** `stateSteps` split into rows A and rows B; `buildLines` split at the bands (its setup that
   reads the tables moved after the slots), each piece byte-identical inline first.
3. **The helper:** a worker started at boot with lineBands/ribbonSlots/corridors; `sendState` at load becomes async (the
   first build awaits the helper), so ticks, money and edits can arrive mid-build: edits held until the first post, as
   `cs.midLoad` holds other work during a load (clockMain.ts:926, clockDemand.ts:975). If the helper fails or is slow, the build runs inline.
- Files: workers/clockMain.ts#stateSteps#buildStateSteps#sendState, map/network.ts#networkStepsFrom,
  map/networkLines.ts#buildLines, map/lineBands.ts#lineBands#BandState, map/ribbonSlots.ts#ribbonSlots#SlotState, a new
  workers/bands.worker.ts, workers/clock.worker.ts (load message), checks for byte-identity at load.

## Risks
- **Memory:** a second heap with its own app modules plus a copy of the inputs (edge points, rails, lines, plans with drawn
  arrays): guessed 50-150 MB at the load peak, judged first in the Loading budget. Ending the helper after the first build
  frees it, at the cost of restarting it per load.
- **Cores on Auto:** demand's workers already start during the load (12-12 probe: both builds lose about 2 s to it).
  On 2-4 cores the helper competes with them, and the saving shrinks; on 2 cores it may be nothing.
- **Clone cost on the critical path:** not measured. The inputs are likely 10-40 MB on NYC; at a guessed 0.1-0.4 s it eats
  a third of the gain.
- **Edits during load:** a new async window at load, the kind of window that has broken before.

## Expected saving
- **Measured:** rows B about 1.0 s plus `cxOf` 0.23 s, the most the clock worker can do while it waits.
- **Guessed:** minus 0.1-0.4 s of cloning, Node to browser 0.73x, some contention: **about 0.3-0.8 s off NYC's first
  map, 3-7% of about 11 s.** That is a third of the 1.7-2.5 s gap at best, not most of it, because bands plus slots
  (3.4-3.6 s) are three times longer than the work left to overlap with them.

## Estimate
First a 15-minute measurement: the rows A/B laps on current master, the clone time of the helper's inputs, and what
`buildStations` reads from `lb`. Then three landings, Astra, about 80-120 minutes each (4.5-6 hours): (1) split rows and
`buildLines` at the gap, inline, digests unchanged; (2) caches for the first edit, whichever way is chosen; (3) the helper,
the async load and its fallback, with the held bench run.

## L6
**Before.** With the overlap, bands plus slots stay the long pole, so L6's cut still comes off the first map in full; it
also helps edits. It is ready, about 65 minutes, with no design risk. The overlap waits for the measurement.

## Simpler things
- **Two-stage first map:** post track and stations first and the lines when bands and slots are done. That needs no new
  worker and puts the first frame about 3.5 s of Node work sooner, but the player sees lines arrive late on every load. It
  changes what she sees at load, so it is her call (the "lines jump apart" objection was to unslotted lines, not this).
- Nothing simpler keeps the same first frame.

Ask Anita (for the orchestrator to put to her if it pursues this): on load, may the track and stations show first and the
lines a few seconds later, or must the first frame have the lines?

VERDICT: simplest way to overlap, but it is worth about a third of the gap at three landings and a new async load window.
The two-stage first map is simpler, if she accepts lines arriving late. Land L6 first.
