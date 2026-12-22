# T-7423 plan: old trip results let go once newer ones replace them

**Plan check 12-22 (notes/T-7423-check.md): pass with fixes, VERDICT: simplest once these are in. They win over the steps below.**
- **Item 1: no shared helper.** The five places are not one pattern. Four direct `WeakRef<DemandView>` changes, about two lines each; `today.ts` stays as it is. None of the cached answers holds the view.
- **Item 2: `svc` is not dropped by hand.** Clearing it where `got` is cleared would crash a station click during an edit and several publishes that read it after an `await` (the check lists every reader). Instead the log stops owning old solves: whoever really uses a solve (current, focus, shown, cached, a publish under way) holds it itself, and the log keeps only what its readers need of the rest (a small record, or a WeakRef). Find what reads `log` first. If a reader finds a solve through the log by its version, that solve needs a real owner. If this grows past about 40 lines, leave item 2 out and say why.
- **Item 3:** clear `platNet` before `syncNetwork`'s early return on track-only edits, and treat `StationGather.lastNet` and `PlatGather.lastNet` in the same file the same way.
- **Item 4 is out:** the release leak check does no trip calculation, so it can't count these without new machinery.
- **Checks:** name the TypeScript tests you run (one file a call, `src/workers/solveGot.test.ts` among them). The game run uses T-007-real-nyc.save: click a station while an edit is still calculating, then the panels.

Written by the orchestrator 12-22 from artifacts/trainworld/scratch/t7414/leak.md (heap snapshots at 10, 25 and 40 minutes on the 0.5.0.6 build, reading by Neon). No plan check: app memory only, each fix named with its place. Line numbers are from the 0.5.0.6 tree: find each on master first.

**Rule:** once a newer calculation or network has replaced an old one, only what still shows or uses the old one may hold it. Nothing keeps it just because it was the last thing computed.

## What changes
1. **Memos keyed by a `DemandView`** hold the last view they were asked about, dead or not: `game/regionMoney.ts` (`sharesMemo`), `game/achievements.ts` (`sleeperView`, `stationRowsLast`), `game/stretchMoney.ts`, `game/stationUse.ts`, and T-7397's fixed one in `game/today.ts` (`askedDv`). Five copies of one pattern: make one small helper that remembers an answer for a view without keeping the view alive (WeakRef or a WeakMap keyed by the view), and use it in all five. An answer that itself holds the view, or its arrays, must not be kept strongly either.
2. **`workers/demandClientSolve.ts` `Solve.svc`:** T-7397 empties a replaced solve's `got`; `svc` (about 3 MB) stays in `DemandClient.log`, up to 50 of them. Drop it at the same moment and in the same place as `got`, unless something still reads it. Check every reader first: `demandAside.ts`, `demandClient.ts`, `demandQueries.ts`, and the solve kept for the shown view. If one needs it after replacement, say which and keep only that.
3. **`map/stationCull.ts` `platNet`:** holds the last network's buffers (about 9 MB) while zoomed out. Clear it when the network changes.
4. **The release leak check** (T-7415, docs/orchestrator/publish.md names it): add what it takes to count 1 and 2, if it reads such lists already. If it would need new machinery, leave it and say so.

## Left alone
The simplified shapes kept per zoom level (`map/rendererStrokes.ts`, up to about 174 MB after zooming through every level) are in use, cleared on each edit, and dropping them would make zooming recompute them. Say in the report what rebuilding one level costs, by reading, so it can be judged later.

## What the player sees
Nothing, except less memory after many edits. No strings.

## Checks
Typecheck, the TypeScript tests, the release leak check on a build from the tree, gates. The one risk is a panel that shows old or empty figures: name how each memo's reader behaves when the view is gone (it recomputes), and make one game run that opens the region money, achievements and station use panels before and after an edit.

## Production files
- trainworld/app/src/game/regionMoney.ts
- trainworld/app/src/game/achievements.ts
- trainworld/app/src/game/stretchMoney.ts
- trainworld/app/src/game/stationUse.ts
- trainworld/app/src/workers/demandClientSolve.ts
- trainworld/app/src/workers/demandClient.ts
- trainworld/app/src/map/stationCull.ts
- trainworld/app/src/workers/demandClientCores.ts
- trainworld/app/src/workers/demandAside.ts
- trainworld/app/src/workers/demandQueries.ts
- trainworld/app/src/workers/solveGot.ts
