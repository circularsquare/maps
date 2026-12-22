# T-7397 plan: old trip results, click grids and views are let go after each edit

**Plan check 12-21 (notes/T-7397-check.md): PASS.** VERDICT: simplest. After it lands here it is carried over to beta 0.5.0.6 (T-7414), so keep each change separable and name in the report any line that 0.5.0.5 (9433eb1f5) has differently.

This was written against master at 4a3e4b6fc, with paths under `trainworld/`. I read code only: no test, build or measurement was run.

## Say first
- **The plan matches her ask and makes no goal less true.** Track-rules rows: 0 added, 0 removed.
- **notes/T-7397.md is wrong in two places, so don't build its recommended fixes as written.**
  - **Part lists (`partsIn`):** it says finished solves keep them. In fact `receive` already deletes each list once it is summed, in 0.5.0.5 too. What stays is the unfinished lists of solves an edit replaced, plus their `results`, `byRound` and `clusterRes` until a later final.
  - **Marks:** it stamps them `version:round`. New figures often arrive in a new view with the same version and round (`publishCluster`, `publishNewLines`, `publishStep`, focus rounds, side jobs), so the marks would go stale. The key must stay the view object.
- **It also misses a fourth place:** two link tables in the clock worker (`ptsFrom`, `drawFrom`) chain every edit's edge map to the one before. This is from the code only, because that heap was never snapshotted.

## Simplest model
**Invariant: once an edit replaces something, nothing keeps it except what is still on screen or in work.**
- **Trip calculations:** only the solve in hand holds what the workers sent. The last final keeps its own results, in `settled`. Being replaced is what empties a solve, not a later final landing.
- **Everything else:** a lookup or freshness key never holds an older network, view or edge map strongly.

Why nothing simpler works:
- Clearing `partsIn` on line 309 too still leaves every replaced solve full until a final lands, and the next new field would be forgotten the same way.
- A shorter log only makes the leak smaller, and questions still need old entries' `plan`, `svc` and `cities`.

## What still reads a replaced solve
None of these needs the solve's own arrays:
- **Queued publishes** hold their own `res`, taken when called.
- **Figures on screen** are in `mainDays` and `settled`.
- **T-4220's snapshot** has its own store (`shownSnap`).
- **A side job** has its own results map.
- **Questions** read the log entry's `plan`, `svc`, `layout` and `cities`.
- **`refreshDays`** is the one real reader of an old solve's results: the final on screen, while a newer solve runs. It moves to `settled`.

## Changes
1. **New `app/src/workers/solveGot.ts`**
   - One type, `SolveGot`: `results`, `byRound`, `clusterRes`, `partsIn`.
   - `newGot` makes an empty one. `replaceSolve(old, next)` gives `old` an empty one and returns `next`; it does nothing when they are the same solve.
   - It imports only `PERIODS` and types, and takes the round count as an argument, so it loads in Node.
   - It swaps in a new object and never empties arrays in place, because queued publishes hold those arrays.
2. **`demandClientCores.ts` `Solve`:** the four fields become `got: SolveGot`. All other fields stay.
3. **`demandClient.ts` `DemandClient.cur`** and **`demandAside.ts` `DemandAside.fsolve`** become get/set pairs whose setter calls `replaceSolve`. No assignment can skip it, including the null in `stopFocusPool`.
4. **`demandClientPublish.ts`**
   - `settled` also holds the version, layout and results. `settle` takes the queued `res`, never `s.got`, which may be empty by then.
   - `refreshDays` reads `settled`, and only when its version is the shown view's.
   - A failed pool clears only `settled.day`, so `refreshDays` works as it does today.
5. **`cellIndex.ts` `CellLevels`** takes the box array itself or a function. `pick.ts` passes `seg`, so no closure is stored. `snapIndex.ts` keeps its functions.
6. **`attractionMarks.ts`, `airportMarks.ts`:** `at` becomes a `WeakRef` to the view, still compared by identity. `snapIndex.ts` already does this with `lastMain`.
7. **`networkEdges.ts`:** new `cutEdgeLinks(pts, draw)`, exported through `network.ts`. `netForPost` calls it where it stores `posted.net`, for whole posts too. The next post only walks back to that map.
8. **Outside readers:** `checks/t3303-local-fares.mjs` reads `got.clusterRes`. `tools/perf_bench.mjs` reads `byRound` from `got` or the solve itself, because it also measures older builds.

## Deletes
- The clearing loop in `publish` (demandClientPublish.ts:309).
- The four loose fields on `Solve`.
- `refreshDays`'s search of the log for results.
- The `() => seg` closures in `pick.ts`.

No old path is kept beside the new one.

## Readers, from grep
**The four fields** (owner: `replaceSolve`)
- demandClientSolve.ts:216, 270, 619-628, 637-655, 661-681
- demandAside.ts:819, 866, 895-915, 922 (241 is a side job's own `results`: leave it)
- demandClient.ts:392, 400, 402, 480, 524
- demandClientCache.ts:219
- demandClientPublish.ts:232, 272, 309 (562 and 570 take a cluster entry as an argument: no change)
- demandProgress.ts:226, 281; demandQueries.ts:360
- checks/t3303-local-fares.mjs:61; tools/perf_bench.mjs:463, 525

**Assignments**
- `cur`: demandClientSolve.ts:216, 270
- `fsolve`: demandAside.ts:781, 867

**`settled`** (owner: `settle`): demandClientPublish.ts:90, 93, 97, 241, 290; demandClient.ts:310

**`CellLevels`:** pick.ts:96, 97, 114; snapIndex.ts:64, 250; cellIndex.ts:330, 394; cellIndex.test.ts:48, 79

**Marks' `at`:** attractionMarks.ts:111, 143, 151; airportMarks.ts:47, 80, 102

**Links** (owner: `netForPost`): networkEdges.ts:500, 513, 728, 729; clockPost.ts:270, 289; re-exported at network.ts:16, 26, 66, 72

## Other places with the same two shapes
- **Leaks:** only the clock worker's links (change 7).
- **Limited in size, no change:**
  - `commuterView` keeps 6 zones' views, up to about 87 MB at the notes' 14.5 MB a view.
  - The log keeps 50 solves' `svc` and `layout`. It fills during the first hour, so it can look like growth.
  - `rendererTrains` `stretchFor` and the demand layers' last-drawn values keep one older network or view each.
- **Street fetches** grow with zones visited, not edits. **Face sprites** are about 16 KB each and grow with looks seen. Neither matters here.

## Do the freezes come from this memory?
- **Proven:** memory grows by about 1 GB in 75 minutes, and the notes' trial fixes stopped two of the growing places. Long freezes rise from 63 to 121 per 5 minutes.
- **Only likely:** that the memory causes the freezes.
  - Garbage collection in the profiled pans was 79, 208, 62 and 40 ms, which is no steady rise.
  - The 632-1,650 ms freezes fell outside those profiles.
  - "Relaunching fixes it" was not timed.
- **Against a busy machine as the cause:** freezes grew while other load fell.
- The 75-minute repeat decides it. Until then, report "memory stops growing", not "lag fixed".

## What the player will see
Nothing new on screen. Memory should stop climbing with each edit, and the game should stay smoother in long sessions if the freezes come from it. There is no new text. The changelog item waits for the 75-minute repeat.

## Edit time and derived state
- **Edit time ok.** Each solve swaps one small object and each post deletes two links. There are no scans.
- **Derived state: none.** `settled` already exists and gains fields from the same solve at the same moment.

## Production files
- `trainworld/app/src/workers/solveGot.ts#*` (new)
- `trainworld/app/src/workers/solveGot.test.ts#*` (new)
- `trainworld/app/src/workers/demandClientCores.ts#Solve`
- `trainworld/app/src/workers/demandClient.ts#cur#constructor#diagnosis#viewHasFinal#checkHold`
- `trainworld/app/src/workers/demandClientSolve.ts#roughSoon#dispatch#receive`
- `trainworld/app/src/workers/demandClientPublish.ts#settled#showSettled#settle#refreshDays#publish`
- `trainworld/app/src/workers/demandClientCache.ts` (only the function that adds the cached log entry)
- `trainworld/app/src/workers/demandAside.ts#fsolve#stopFocusPool#focusTarget#focusSoon#focusMessage#publishFocus`
- `trainworld/app/src/workers/demandProgress.ts#progress`
- `trainworld/app/src/workers/demandQueries.ts#target`
- `trainworld/app/src/workers/clockPost.ts#netForPost`
- `trainworld/app/src/map/cellIndex.ts#CellLevels`
- `trainworld/app/src/map/pick.ts#carryGrids#segsNear`
- `trainworld/app/src/map/attractionMarks.ts#modesOf#load`
- `trainworld/app/src/map/airportMarks.ts#known#load`
- `trainworld/app/src/map/networkEdges.ts#cutEdgeLinks` (new function)
- `trainworld/app/src/map/network.ts` (export only)
- `trainworld/checks/t3303-local-fares.mjs`
- `trainworld/tools/perf_bench.mjs#COUNTS#runOnce`

**Overlap:** t7347, t7407 and t7408 have uncommitted app changes, none in these files. I did not compare commits already made in open trees.

## Tests and proof
Budget row: **Loading, memory**.
- **New unit test, the guard.** Fill all four slots of a solve with typed arrays, then make another solve current. It must show that:
  - no typed array is reachable from the old solve;
  - a result list taken beforehand is still whole;
  - setting the same solve again keeps its data.
- **Commands**
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/workers/solveGot.test.ts`
  - `npm run test:ts --prefix trainworld/app src/map/cellIndex.test.ts` (I did not run it on master)
  - `node trainworld/checks/gates.mjs --change fix`
- **The one game run:** `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7397/heap_diff.mjs 12 landed`, then `quantify_m12.mjs landed`. The build tree must be named `t7397`: the script imports from that tree, and workers may only run scripts in their own scratch folder. Before the run, add to its per-minute line how many log entries hold a typed array in `got`.

| 12-minute growth | Master | Must show |
|---|---|---|
| Log entries holding arrays | not counted | never more than the solve in hand plus the focus solve |
| Click grids | +48.8 MB | flat, as in the notes' trial (+0.1) |
| Marks | +29.2 MB | flat, as in the notes' trial (+0.2) |
| Page array memory | +157.8 MB | below master; name whatever is left by bucket |

- **Stop rule:** if a third log entry holds arrays, or grids or marks grow as on master, stop and report what holds them.
- **Don't run `t3303-local-fares.mjs`.** T-2188's and T-4233's notes record it failing. Only its field name changes.
- **The orchestrator's runs:** one `perf_bench` New York run for bytes, and the 75-minute session at night. That session also judges change 7: the clock worker grew +25 MB JS and +37 MB buffers on master, too slowly to show in 12 minutes.

## Not asked for
- Ask Anita: should the commuter bubbles remember 3 recent zones, not 6, on small-memory devices? It saves up to about 40 MB, but going back to an older zone would load its bubbles again.

## Estimate
**60-75 minutes, builder Opus:** about 30-40 for the code and test, and about 30 for the heap run (12.5 minutes of loading, 12 of play, then snapshots).
- Launch to landing for similar fixes on 12-21: T-7353 21 min, T-7390 19, T-7380 115, T-7389 128.
- One landing is enough. If it must split, changes 5-7 go first, since they don't touch the solves.
- For 0.5.0.6 (T-7414), changes 1-4, 5, 6 and 7 are separate groups that can each be carried over alone. The notes found the first three leaks in 0.5.0.5. I did not check change 7 there.

edit time ok
derived state: none
visible: as asked
limits: ok

VERDICT: simplest
