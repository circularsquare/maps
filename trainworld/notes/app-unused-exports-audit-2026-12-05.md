### Summary

Swept all `export` declarations in `trainworld/app/src/map/` (excluding `lineBands.ts`, `corridors.ts`, `bandSweep.ts`) and `trainworld/app/src/workers/` (focusing on the 37 `demand*.ts` modules plus `clock*.ts` state splits). Nothing overlaps `sim/src/track/` or the 3 hands-off map files, and nothing duplicates Batches A–C of [app-deadcode-audit-2026-12-05.md](file:///C:/Users/anita/projects/maps/trainworld/notes/app-deadcode-audit-2026-12-05.md).

- **`app/src/map/`**: Very few genuinely dead exports remain (~23 lines across 5 functions). Larger wins are internal split-forwarding one-liners in `tools.ts` / `renderer.ts` and a 3× duplicated `RawStations` VAO upload block in `renderer.ts`.
- **`app/src/workers/`**: The 14.4k → 18.6k demand-worker growth is heavily **split-adapter boilerplate**: 8 single-caller `*Host` interfaces (406 lines) + 8 IIFE getter/setter proxy bags in `demandClient.ts` (437 lines), 38 `put*` ES-module-`let` setters in `demandWorkerState.ts` / `demandWorkerPacks.ts` (+ 85 more in `clock*.ts`), and 74 lines of redundant intermediate job interfaces in `demandWorkerPlan.ts`.

| Batch | Scope | Mechanism | Est. net non-test lines | Risk |
|---|---|---|---|---|
| **D1** | `workers/demandClient*.ts`, `demandAside.ts`, `demandProgress.ts`, `demandQueries.ts` | Collapse 8 single-caller `*Host` interfaces + 8 IIFE proxy literals in `demandClient.ts` by passing `this` (`DemandClient`) directly | **−780 to −840** | Low (pure TS refactor, 0 behaviour change) |
| **D2** | `workers/demandWorker*.ts`, `demand.worker.ts` | Replace 38 `export let` + `put*` setters with one exported mutable state object; infer `PreparedJob`/`PlannedJob`/`RunState` from `prepareJob`/`planJob`/`setupWork`; add `waitWake()` helper | **−135 to −160** | Low |
| **D3** | `workers/clockState.ts`, `clock*.ts` | Same mutable-state-object collapse for 85 `put*` setters across `clock*.ts` (update 5 calls in `checks/t4153-net.mjs`) | **−80 to −95** | Low |
| **M1** | `map/boundaryGeometry.ts`, `coarseOutlines.ts`, `fareZoneCells.ts`, `tools.ts`, `renderer.ts` | Delete 5 dead exports, dedupe 3× `RawStations` VAO upload in `renderer.ts`, drop internal-only 1-line forwarding methods in `tools.ts` & `renderer.ts` | **−105 to −130** | Low |
| **Total** | | | **−1,100 to −1,225** | |

---

### Batch D1: Collapse `DemandClient` `*Host` interfaces & proxy bags (≈ −780 to −840 lines)

None of the 8 sub-controllers is instantiated or mocked anywhere outside `DemandClient` (grep-verified across `trainworld/`). Passing `this` directly (making the shared `DemandClient` fields/sub-controllers package-internal public instead of `private` + proxy getters/setters) removes both halves of the adapter.

| File | Lines removed | What goes |
|---|---|---|
| [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L350-L786) | −429 | 8 IIFE proxy objects (`bars`, `queries`, `asides`, `cache`, `memCtrl`, `packs`, `pub`, `solver`: 437 lines → 8 one-liners) |
| [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L48-L139) | −92 | `SolveHost` interface |
| [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L61-L118) | −58 | `MemoryHost` interface |
| [demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L53-L105) | −53 | `PacksHost` interface |
| [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L62-L109) | −48 | `AsideHost` interface (+ `import type { QueriesHost }` at `:32`, comment `:3`) |
| [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L57-L102) | −46 | `PublishHost` interface |
| [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L204-L244) | −41 | `QueriesHost` interface (+ comments `:2, :249`, `demandClient.ts:258`) |
| [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L48-L85) | −38 | `ProgressHost` interface (+ comments `:2, :91`) |
| [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L64-L93) | −30 | `CacheHost` interface |

- **Whole-word collision check (`deletes.mjs`)**: All 8 `*Host` names have **zero** hits outside these 9 files and `trainworld/notes/` (which `deletes.mjs:71` ignores).
- **Note**: Keep `DemandLod` (`LodHooks`, `demandClient.ts:329-348`, 20 lines) unless desired — its `reopen` hook has real orchestration logic, not pure field forwarding.

```
## Deletes
symbols: AsideHost, CacheHost, MemoryHost, PacksHost, PublishHost, SolveHost, ProgressHost, QueriesHost
net lines: <= -750
```

---

### Batch D2: Collapse `demandWorker*` `put*` setters & intermediate job interfaces (≈ −135 to −160 lines)

| File | Lines saved | What goes |
|---|---|---|
| [demandWorkerState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerState.ts#L15-L656) | ≈ −50 | 37 `export function put*(...)` setter wrappers (put mutable scalars on one `export const ws = { ... }` object; shrinks import lists across `demand.worker.ts` and `demandWorker*.ts`) |
| [demandWorkerPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerPacks.ts#L136) | −1 | `putAttractions` |
| [demandWorkerPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerPlan.ts#L29-L104) | ≈ −70 | Hand-written `PreparedJob` (30 lines), `PlannedJob` (22 lines), `RunState` (22 lines) → replace with `export type RunState = ReturnType<typeof setupWork>` and inferred parameter types `NonNullable<Awaited<ReturnType<typeof prepareJob>>>` / `planJob` |
| [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L62-L100) + `demandWorkerTools.ts:350` | ≈ −15 | Repeated `await new Promise<void>((res) => putWake(res)); putWake(null);` → 1-line `waitWake()` helper |
| [demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L62-L322) | 0 (API cleanup) | Drop unused `export` on 11 functions (`setUpOrder`, `setUpPops`, `sumAll`, `ownOfIn`, `comeRaw`, `comeOf`, `xferDays`, `figures`, `sharedOf`, `addOwn`, `localSolve`) — only `jobTools` is imported externally |

- **Whole-word collision check (`deletes.mjs`)**:
  - `putViewZones` **collides** with [clockGround.ts:723](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L723) — omit from Batch D2's `symbols:` unless Batch D3 lands together.
  - All other 37 `put*` symbols (`putStarted`, `putAux`, `putBareToo`, `putJobCities`, `putMarketPacks`, `putMarketRows`, `putBordersHeld`, `putBordersWanted`, `putIntercity`, `putMarketZones`, `putMine`, `putMkt`, `putShareMarkets`, `putExactSums`, `putReverseSums`, `putUnits`, `putPlanKinds`, `putPending`, `putBusy`, `putCurrent`, `putViewDay`, `putStageRound`, `putGo`, `putStageGroup`, `putWake`, `putJobClusters`, `putJobNodes`, `putWholeGo`, `putWholeEarly`, `putEndLocalGo`, `putGroupMasks`, `putAsideCities`, `putDealt`, `putPanicInSolve`, `putStallInSolve`, `putOomPanic`, `putWork`, `putAttractions`) + `PreparedJob`, `PlannedJob` have **zero** hits in `checks/`, `sim/`, `tools/`, or any other source file.

```
## Deletes
symbols: PreparedJob, PlannedJob, putStarted, putAux, putBareToo, putJobCities, putMarketPacks, putMarketRows, putBordersHeld, putBordersWanted, putIntercity, putMarketZones, putMine, putMkt, putShareMarkets, putExactSums, putReverseSums, putUnits, putPlanKinds, putPending, putBusy, putCurrent, putViewDay, putStageRound, putGo, putStageGroup, putWake, putJobClusters, putJobNodes, putWholeGo, putWholeEarly, putEndLocalGo, putGroupMasks, putAsideCities, putDealt, putPanicInSolve, putStallInSolve, putOomPanic, putWork, putAttractions
net lines: <= -125
```

---

### Batch D3: Collapse `clock*.ts` `put*` setters (≈ −80 to −95 lines)

| File | Count | Locations |
|---|---|---|
| [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L289-L488) | 59 | `putPiece` (`:289`), `putAchievements`..`putUpkeepRegions` (`:430-488`) |
| [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L607-L724) | 7 | `putLoadMaskWait` (`:607`), `putPackBase`..`putWorldWaterIn` (`:719-724`) |
| [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L519-L930) | 5 | `putView` (`:519`), `putAnchorMoves`..`putShiftWas` (`:927-930`) |
| [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L95-L320) | 5 | `putReplay`, `putDownTold`, `putModelDown`, `putPanicAfterEdit`, `putPanicOnLoad` |
| [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L589-L591) | 3 | `putDiagramOn`, `putDiagramWhole`, `putPatchMode` |
| [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L954-L955), [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L299-L300), [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L737-L738) | 6 | 2 each |

- **Collision / check caveat**: [checks/t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L47-L96) calls `putApi`, `putEpoch`, `putPatchMode`, `putShiftFrom`, `putShiftWas` — update those 5 calls to set the state object directly in the same batch. `putViewZones` collides with `demandWorkerState.ts:113` unless D2 lands first.
- **Note**: `ClockHost` ([clockSaves.ts:14](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L14)) and `SlotHost` ([slots.ts:17](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L17)) are small (~10-20 lines each) and cross worker/client boundaries cleanly; not worth churning.

```
## Deletes
symbols: putAchievements, putApi, putClk, putDemandBuilt, putDemandCosts, putDemandFine, putDiagramCities, putDiagramInside, putEmptyTrack, putEpoch, putFares, putFirstBuiltAt, putFrame, putFreezeMemory, putFreezePort, putFreezeTimer, putGoals, putGuide, putGuideWanted, putHiddenLines, putHolidaysSent, putHome, putLegacyAsked, putHourLedger, putIncomePerHour, putInitIncoming, putLedger, putLineFirstStops, putLineIncome, putLineNotes, putLinePoints, putLineRides, putLineShapes, putLineShares, putLoan, putMessages, putMidLoad, putModded, putBorders, putNewLineCars, putNewLineHeadway, putNewLineWeekendShare, putOpened, putOutlinesRead, putPageModded, putMoneyFrozen, putMoneyLag, putPartCost, putPartFare, putPartHour, putPrices, putRidesPerHour, putRowsSent, putSettledT, putStars, putTiming, putTrackVersion, putUpkeepRegions, putPatchMode, putShiftFrom, putShiftWas
net lines: <= -75
```

---

### Batch M1: `app/src/map/` dead exports, duplicated VAO upload & internal forwarding (≈ −105 to −130 lines)

| File | Lines saved | What goes | `deletes.mjs` safe? |
|---|---|---|---|
| [boundaryGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/boundaryGeometry.ts#L768-L773) | −6 | `outsideCityAndSea` (0 callers anywhere; also drop mention in `:4` comment) | **Yes** (`outsideCityAndSea`) |
| [coarseOutlines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/coarseOutlines.ts#L259-L268) | −10 | Backwards-compat whole-file loaders `packedOutlines`, `coarseOutlines`, `coarseWater` (0 callers anywhere; all callers migrated to `allPackedOutlines` / `coarseOutlinesNow` / `coarseWaterNow`) | **Yes** for `packedOutlines`, `coarseWater`; **NO** for `coarseOutlines` (matches `"./coarseOutlines"` import paths) |
| [fareZoneCells.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/fareZoneCells.ts#L102-L108) | −7 | `inCell` ("for checks", 0 callers anywhere) | **Yes** (`inCell`) |
| [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1012-L1028), [:1212-1228](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1212-L1228), [:1312-1326](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1312-L1326) | ≈ −30 | 3 verbatim copies of `RawStations` VAO + `rg32f` texture upload → fold into one `uploadRawStations(s, res)` helper | N/A (consolidation) |
| [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L405-L432), [:713-755](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L713-L755), [:775-786](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L775-L786) | ≈ −45 to −55 | Internal-only 1-line forwarding methods on `Tools` (`withJoin`, `joinPoint`, `edgeById`, `edgeTrackJoin`, `pointerJoin`, `nodeWideEdges`, `trackEndPts`, `outerTracks`, `pxPerMetre`, `doubleEnds`, `tramEdgeSet`, `buswayEdgeSet`, `tramSpot`, `besideAt`, `besideFor`, `onStart`, `routeReq`, `joinReq`, `streetAt`, `streetMove`, `streetReq`, `realReq`, `tangentSpec`, `localGhost`, `startLocal`, `localAs`, `drawStandIn`, `standIn`, `drawLaid`, `clickEnd`, `clickAhead`, `drawOnward`, `trackHeading`, `heightOf`, `straightOn`, `nearPts`, `ownTrackOut`, `dropRun`, `waitFrom`, `tooFar`, `clearPreview`, `showPreview`, `drawGhost`, `ghostStrokes`) called only by `trackSnap.ts`/`trackDraw.ts`/`tools.ts` themselves; call module functions directly. Keep public/check methods (`snap`, `viaTrack`, `toggleStop`, etc.). | N/A (module functions stay) |
| [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1068-L1080), [:1161-1167](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1161-L1167), [:1336-1344](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1336-L1344) | ≈ −15 to −20 | Internal-only 1-line forwarding methods on `NetworkRenderer` (`putTrain`, `checkTrains`, `blankFill`, `freshFill`, `putStaged`, `releaseStaged`, `shownColours`, `lotHidden`, `sampleLevels`, etc.) where only `renderer*.ts` calls them | N/A (module functions stay) |

```
## Deletes
symbols: outsideCityAndSea, packedOutlines, coarseWater, inCell
net lines: <= -95
```

- **Uncertainties**: `map/` has ~790 exports; because this read-only session has no script runner, I checked all suspicious/low-fanout exports via grouped `git grep` rather than running an automated AST import graph over all 790 symbols. A few more 1–5 line unused constants/types may still exist in `map/`, but no dead files or large dead subsystems were missed.
- **Verification row**: Each batch fits `App logic` (`npm run check --prefix app` + 1 game run; Batch D3 also runs `checks/t4153-net.mjs`).
