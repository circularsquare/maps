# T-6963 diagnosis: the far-z9 pan's 177 ms frame "in demandQueries" (2026-12-18, read-only)

## Which code the frame names
The probe (artifacts/trainworld/scratch/pan-after/probe.mjs) logs each long frame's script entry as file:charPosition.
far-z9 after: one LoAF, 199 ms, entry `demandQueries.ts:70191`; before: `demandQueries.ts:70008`. The 183-char gap is
exactly da477e8c5's diff above that point (an import and the line-301 change), so both runs hit the same function.
Transforming today's demandQueries.ts with Vite's own oxc (rolldown/utils transformSync) puts raw 70002 at the arrow
`w.onmessage = (e) => {` in `DemandQueries.inSums` (line 1287); Vite's import and worker-URL rewrites above it add
about 190 chars, landing on 70191. Empty function name fits an anonymous arrow. So the entry is certain:
**the sums worker's reply handler** (workers/demandQueries.ts `inSums`, `w.onmessage`).

## What runs in that task
The handler only resolves a promise, but every microtask it releases runs in the same task, so the frame holds the
whole continuation of whoever awaited `inSums`. Callers: `flowsAt`, `intercitySelectionAt`, `intercityStationAt`
(all need a selection; the probe selects nothing) and `DemandClientPublish.daysOf` (workers/demandClientPublish.ts:192,
kind "days"). So it is a demand publish landing mid-pan (likely, about 80%):
1. Panning far opens new zones (`nearbyZones` effect, demandClient.ts:288, `packs.ensure`), which starts a whole
   "zone opened" solve (`dispatch`, `newZones`, demandClientSolve.ts:255) in the workers: off the main thread.
2. Each round (`fillNewZones`, demandClientPublish.ts:395) and the final (`publish`, :277) run through `inOrder`
   -> `daysOf` -> sums worker packs the day views -> reply -> on the main thread, in the reply's task:
   `unpackDays` (every line of the save x every day kind x purposes x periods, plus station maps), then
   `this.days = ...` (`mainDemandByDay`/`demandByDay` signals in a `batch`: every map layer, panel and bubble
   subscribed to demand recomputes synchronously), `settle`, `lodShown`, caches.
This is whole-save work in one task, nothing dropped or rebuilt by mistake: it costs what a publish costs on the Asia
save. It was there before too (the before run lists it beside zonePlace); T-6951 removed the zone frame and left it.
Not measured: how the 177 ms splits between `unpackDays` and the signal subscribers.

## The general rule
Demand figures arriving while the camera moves should not take a frame from the move. Every publish path (publish,
refreshDays, fillNewZones, the cluster and aside publishes in demandAside.ts) goes through one chokepoint,
`DemandClientPublish.inOrder`, so one gate covers them all.

## Fix (simplest first)
1. `inOrder` waits for the camera to be still before each job: `this.dayQueue.then(cameraStill).then(work)`.
   `cameraMoving.now` already exists (game/ui.ts:373, set by map/overlay.ts movestart/moveend); add a
   `cameraStill(maxMs)` beside it that resolves on moveend, **capped at about 2 s** so camera follow
   (map/cameraFollow.ts, a camera that never stops) cannot hold figures forever. Same shape as audioOut.ts `later()`.
2. Yield one task between the sums reply and applying it (in `daysOf`, after `await inSums`, a `setTimeout(0)`
   promise), so `unpackDays` and the signal updates are two frames. The probe's LoAF entries then show which half
   is heavy, should the frame at rest still need work.
Caveat for the goal: (1) moves the frame off the drag to the moment the camera stops; the probe counts frames in the
gaps between strokes too, so it can still show one there. A long task with the map still is far less visible; if the
goal must hold literally, the next step is the heavy subscriber (2) points at, not more gating.
Store once / do it off the frame: the packing already runs in the sums worker; the rest builds Maps and sets
Preact signals, which must be on the main thread.

## Estimate
Astra (app code), about 40 min: two small edits (game/ui.ts helper, demandClientPublish.ts `inOrder` and `daysOf`),
typecheck, one probe run of far-z9 on asianita-day633 (bench_hold) to show the frame left the drag.
