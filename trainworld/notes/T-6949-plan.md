# T-6949 plan: pick grid levels are built in slices, never by a pointer move

**Call made mid-build, 12-18 01:00 (orchestrator, answering t6949's question 1):** Keep all snap bases synchronous; slice only the pick grid levels the profile measured (pick.ts segsNear / CellLevels.for on pointer moves). No scan fallback and no second synchronous mode: that adds a branch per reader. Record this as a mid-build call in your notes and say in your report how much of the measured 57-205 ms hitch the pick grid alone accounts for, if you can tell from the code. Question: "T-6949: grep found snapIndex readers that treat null as no matches (rendererHidden.hideMarks per mark, trackDraw.trackHeading/heightOf, trackSnap.besideAt, stationTool.placedBox), and stationNames can scan per station. Moving snap base grids off synchronous builds would regress results and risk quadratic scans. I recommend keeping whole snap levels sliced, giving the missing-result pointer readers a shared scan fallback and using explicit synchronous exact levels only for non-pointer batches hideMarks and stationNames, preserving their old large-set cost. Alternative keep all snap bases synchr"

**Call made mid-build, 12-18 01:12 (orchestrator, to t6949):** The T-4284 'edges not in ascending ids' error is on master too, not from your tree (notes/T-6949-diagnosis.md on master: clickMap.ts carries the edge grid in drawn order, built edges before blueprint; filed as T-6958, not yours). Ignore that one message and finish your remaining checks: hover tags at z11 and z15, two edits with no other T-1030 or grid-diff errors, the gates, and the probe2.mjs timing against master. Any other failing check: fix your own code and carry on; ask before changing a test's expected result, loosening a check, or changing a rule.

**Call made mid-build, 12-18 01:13 (orchestrator, answering t6949's question 1):** Neither: skip the probe2 timing. Don't copy master files into your tree and don't add a probe under checks/. The before and after timing runs later in one Claude builder on two clean trees together with T-6948, T-6951 and T-6952. Finish the hover tags at z11 and z15, the two edits with no other errors, and the gates, then report, with the timing named as owed to that builder. Question: "For the required probe2 timing the worker rules forbid another Vite or 8800. I propose adapting probe2 in checks/t6949-probe.mjs against :6152 with the three app files temporarily copied from master into my tree for before and restored for after, backing up my edits first. The checks runner may start its own headless Chrome against hosted Vite per worker rules. Is that the intended approach or is there another master URL and invocation to use?"

Written against master 2d59288dc by p6949 (read-only). Profile: notes/T-6946.md cause 2. Nothing here was run.

## Model and invariant
- **Invariant: no pointer query builds a grid level. A level is built by a background job in slices of ~4 ms; until it
  is in, a query uses the nearest built level of the same set** (any level's `near` is a superset, and `topSeg` checks
  each candidate exactly), else scans.
- The 57-205 ms: `CellLevels.for` (cellIndex.ts) builds a whole `CellIndex` at once for sets of 4,096 items or more
  (`BUILD_NOW`, T-2404) on the first query wanting a level. A set has none after a load, a re-anchor or an edit too big
  to carry, and each zoom band wants its own of the 4 levels. After T-6948, re-anchors are rare at city zoom, so most
  builds left are zoom bands, which fall back on the band just left.
- Hover picks already skip while a button is held (main.ts:763, trackHover.ts:506, hoverRest.ts:147); the profiled
  hitches are the button-up move between drag strokes. So the suggested gate exists already: no change there.
- Slices on a timer task, not idle callbacks: T-1861/T-2404 found a big set scanned on every move leaves no idle time,
  so an idle build never ran. A budgeted timer task always progresses (about 15-50 frames a level on the Asia save).
- Prewarm, so the scan is rare: when `carryGrids` cannot carry (load, re-anchor), the new set queues the levels its
  predecessor had built, else the coarsest (side 131072, usable by every query).
- Rejected: building in the worker (the edit carry, T-1030/T-4284, would have to move too); carrying grids across a
  re-anchor by the offset (needs identical segment order across posts, unproven). Track rules rows: 0 added, 0 removed.

## What the player will see
The first mouse move after a zoom or a long pan no longer freezes for up to a fifth of a second on a big save. Not
asked for: nothing.

## Readers (grep; one owner: cellIndex.ts `CellLevels`)
- `for`: pick.ts:105 (`segsNear`), snapIndex.ts:24 (`near`); both treat the grid as a superset and filter.
- `new CellLevels`: pick.ts:103; snapIndex.ts:64, :250. `now = true` (snapIndex.ts:96, :152, :301, :347) still builds at once.
- `carried`: pick.ts:86 via main.ts:434; `verify`: pick.ts:88. `whenIdle` (unchanged): stationNames.ts:169, :172,
  stationTool.ts:52. `BUILD_NOW`: cellIndex.ts:10, :256 only.
- Each network posts new stroke arrays (pick.ts:84 keys grids by `seg`); the builder confirms nothing writes a posted
  `seg` between slices.

## Changes and deletes
- cellIndex.ts: the `CellIndex` constructor's three passes become a resumable build (same arrays and answers); one job
  queue runs slices on a budgeted timer task. `for`: built level, else queue it and return the nearest built level,
  else null. A set superseded by `carried` or `after` is retired and its queued builds dropped. New `CellLevels.after`.
- pick.ts `carryGrids`: when no patch carries, the new seg gets `CellLevels.after(old, ...)`.
- docs/architecture.md:104-107 (pick grids): built in background slices, a coarser level meanwhile.
- **Deletes:** `BUILD_NOW` and the build-at-once branch (its T-2404 reason is met by slices plus the fallback).

## Production files
- trainworld/app/src/map/cellIndex.ts#CellIndex#CellLevels#BUILD_NOW
- trainworld/app/src/map/pick.ts#carryGrids
- trainworld/docs/architecture.md

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/play.mjs` on NYC: after a fresh load, hover a line and
  a track at z11 and z15, tags correct; `?patch=check` shows no T-1030 error after two edits; gates `--change fix`. No
  unit test (same answers as the old constructor; `verify` compares carried with fresh).
- Timing (a Claude builder: `node <own scratch>/probe2.mjs` is allowed for Claude, refused for Gemini): copy
  artifacts/trainworld/scratch/d6946/probe2.mjs with its own Vite URL and a new scenario file, "dense" at zoom 6, 9, 12,
  15 in that order (one grid level each), 2 strokes each, on artifacts/trainworld/perfbench/saves/asianita-day633.save
  after the trips card is gone; before (its tree before the edit) and after in one run. Report frames over 50 ms, worst
  frame per scenario, LoAF entries naming `for`/`CellIndex`. Stop rule: none in after, worst below before. Launch after
  T-6948 lands so re-anchors don't mix in (no shared file: T-6948 edits geo.ts and checks).

## Estimate and builder
About 50 min of code (~100 lines, mostly the resumable constructor; T-6937's 50-line app fix took 31.5 min) plus ~20
for timing. Astra (app only). No function shared with T-6951 or T-6952.

## Plan check, answered
1. VERDICT: simplest (queries never build; the worker build and anchor-offset carry are bigger and unproven).
2. edit time ok (an edit's carry is unchanged; a non-carried set's build moves off the pointer move into slices).
3. derived state: none new (levels stay a cache of the set; a retired set's queued builds are dropped).
4. visible: as asked.
5. limits: ok (stop rule compares with before in the same run; BUILD_NOW held up T-1861's starved idle builds, which timer slices and the fallback level cover).
6. gaps: none; goal P1 still untrue as a whole (pan smoothness; edits too big to carry also stop hitching on the next hover); held by other edit-speed tasks.
