# T-7697 — demand runtime

The guide follows one question from dispatch to the screen. A reader needs the holders, network,
periods and round behind a figure, especially while an edit waits. A stale answer can otherwise look
like zero riders, an early final or a long line carrying only one city's riders. Documentation only.

## Readers and owners

- Pool and plan → demandClient, demandClientCores, demandClientMemory, deviceMemory, demandPlan,
  exactSum, game/memoryCheck and SettingsTab.
- Load and levels → demandClientPacks, cityReach, demandLod, demandLodState, demandWorkerPacks,
  demandClientCache, game/loading, game/zones, game/ui and map/zoneFocus.
- Solve → demandClientSolve, demandWorkerPlan, demandWorkerNet, demandView, demandClusters,
  demandWorkerState, demandWorkerSolve, demandWorkerTools, demandWorkerMarket and marketWindow.
- Results → demandClientPublish, demandSteps, demandSums, demandQueries, demandWorkerQuery,
  demandAside, demandFocus, game/{demand,demandFeed,achievements,lineFigures,cityBubbles,zoneLengths},
  map/cellLegs, StatusTag and TopBar. Worker names below are under app/src/workers unless qualified.
- Incoming references include architecture, zones, demand rules, market and worldwide, map, panels,
  demand views, world, track and service, adding a city, pipeline/merge_cells.py, app and sim tests,
  worker comments and archived task notes. Keep the old headings and named topics in place.
  The separate shown calculation was already absent. The focus pool's refinement aside remains live.

## Corrections against master

| Earlier reading | Current rule and evidence |
| --- | --- |
| Auto just takes fewer workers on small devices | demandClientCores.ts poolSize, coresByRule, coresMax and deviceMemory.ts smallDevice distinguish Auto's one, unknown desktop's cap of two, a picked count, lighter load cap, 32-bit limit and URL override. demandClient.ts 255–260 shares aux only on a one-worker phone/tablet load. |
| Only a solving worker's memory failure halves the pool, then the last failure shows an error | demandClientMemory.ts workerDied and memoryShort 200–245 include aux, floor the halved count and fall through to panic recovery at one. The replacement loses local state. Architecture owns the failure limits and lighter reloads are in ui-panels. |
| Only copy above 15% imbalance, using fixed weights | demandPlan.ts buildUnits, planHolding and laid use measured costs first. Guesses use 40% market and PERIOD_COST. HEDGE = 0.5 can split a large guess immediately subject to room and copy size. A fitting, faster everywhere plan can win. keepPlaced maximises retained bytes. |
| At least 8% shorter | demandPlan.ts maybeRedeal 296–309 rejects peak plus slowest new openings >= 0.92 of old peak. The 25% imbalance test is also strict. |
| Only split=0 holds all, and a barrier starts by splitting morning origins | exactSum.ts SPLIT also has all. demandWorkerPlan.ts 58, sharing and share, demandWorkerSolve.ts splitRound and runBarrier distinguish holding plans, unsplit market dealing and origin parts. Only a rough/only job tries parts in runBarrier. Ordinary load estimates use morning after agreement. demandClientCores.ts marketsOfWorkers tests a separate 80% assumption and 11% gain. |
| Every worker opens a reached pack or changes its level, viewed always full, selected missing from aux | demandClientPacks.ts needed, viewedSet, auxWanted, isBare and bareFirst distinguish full holders, viewed bare zones, zoomed-out picks and selected aux. bareFirst requires a shown final outside a load and no city view or bare figures. The bare send can wait for nearby copies. |
| Market opens for stations, city or bubbles unconditionally | demandClientPacks.ts pickedZone and marketZones 487–492 also cover a trip leaving the zone and honour game/ui.ts marketOff. demandClientPublish.ts 387–397 and demandClientSolve.ts fits keep a network waiting when a new pack invalidates coverage. |
| Sampling rates without rounding, detail budget without unknown desktop | sim/src/demand/lod.rs Sampling::count rounds fine site homes down and ordinary samples up. demandLod.ts zoneGB and lodBudgetGB use 0.0012 GB per million local trips, 70% coarse, 8 GB default desktop basis. demandWorkerPlan.ts refine tests require a frozen city even at the half-population boundary. |
| Warm-up held in demandClient.ts for every pool | demandClient.ts 260 requests warm-up only with multiple solvers. demand.worker.ts 70 passes 150. demandClientPacks.ts held and worker0Ready gate the sends. |
| Longer trips always wait for flows to post | demandQueries.ts FLOWS_FIRST_MS and FLOWS_IDLE_MS bound the head start at 1 s updating and 5 s idle. |
| Same times and trains suffice to retain a period | sim/src/demand/api/service.rs same_periods checks both directions and span and gaps, treating absent rows as ones. demandView.ts applies separate tolerances and the three-stop pad exception. |
| Each worker decides the 35% test alone, idle worker forces whole | demandWorkerPlan.ts agreeSplit 276–329 combines facts and pass times, checks trails and market coverage, uses override index zero and shares editN even on an untouched holder. The independent path uses the worker index. demandClientSolve.ts 637–647 handles conflicting plans. demandWorkerSolve.ts 565 and demandWorkerState.ts WHOLE_WAIT_MS bound the wait at five minutes. |
| Changed run and end-to-end shift unspecified by direction and stop changes | demandWorkerNet.ts editedStations checks hops in all rows but measures changed spans in the first forward row. The three-minute comparison requires unchanged stops and checks either way in every period. |
| Every edit gets a viewed-cluster preview, all first periods show in sequence | demandWorkerPlan.ts 58 disables previews for split jobs. demandWorkerSolve.ts 635–660 gates preview and byPeriod separately. demandClientPublish.ts 685–697 only mixes a step with an available preview. publishNewLines allows rough round zero to fill missing lines even over an existing view (demandClientSolve.ts roughSoon). |
| Last six versions without qualification | demandWorkerState.ts pruneVersions protects current and on-screen versions. |
| New pack always means barrier, any edit below 40% restarts | demandClientSolve.ts dispatch 273–280 checks shown and ended cities, estimates, hold and cache. firm, restarts and the quiet check require the chain limits too. Border override is in the whole-work path. A refresh follows that same decision. |
| First whole solve alone marks game solved and supplies goals | demandClientSolve.ts 735 uses the last non-rough round of this game. demandClientPublish.ts settle saves the average before overlays, including a city edit's final. game/achievements.ts finalDay also waits for holds, updates and pending lines. |
| Zone missing in all periods shown | demandClientSolve.ts 725–726 publishes without that zone and records demandRecovered. A partial gap takes the refusal path. |
| Focus excluded only on small devices and fixed at one for refinement | demandAside.ts startFocus also checks addressLimited and uses the same bounded override for refineAside. focusTarget and demandClient.ts checkHold, cacheDone and viewHasFinal distinguish cache questions, held edits and the round-two release. |

## Review follow-up

1. Auto needs a measured whole copy for both splitting a guess and balancing the peak.
   demandPlan.ts 92, 418–419, 586 and 608 charge infinity otherwise. A picked count still has
   finite room (demandClientMemory.ts 134–141).
2. Unsplit is a comparison switch, never automatic (exactSum.ts 13–20). A single phone solver
   sharing aux separately skips Holding (demandClient.ts 255–259).
3. Dedicated aux expires spare full copies during and after loads, least recently needed first
   (demandClientPacks.ts 571–577 and 593–606, demandClientCores.ts 388–389).
4. The detail budget is per solving worker (demandLod.ts 30–53, game/memoryCheck.ts 58–69).
5. Even without previews, all five early periods together can fill a bare city's view
   (demandClientSolve.ts 687–707, demandClientPublish.ts 503–512 and 752). Mixing incomplete
   steps with a preview is separate (691–695).

The clock's first-state wait helps the map appear sooner. See demandClient.ts 262–276,
demandClientCores.ts 330, demandClientPacks.ts 903–914 and 1214, demandClientCache.ts 423–424.

## Cuts

Combined repeated pack, preview, barrier and restart explanations. Removed old timing examples and
measurement prose. Preserve the context for the estimates here. The old guide reported under 0.3%
of local errand, social, school and medical trips beyond 20 km. It gave illustrative coarse sampling
shifts of about 7% for lines and 20% for small stations (T-4117), a minute to compose China and
hundreds of MB extra for focus in a roughly 2 GB tab. These are observations, never thresholds.
No game run or benchmark. Character counts with LF and final newline included, 81,574 → 73,556.
