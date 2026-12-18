# T-7011 plan: zone loads and outlines stop waking the whole save on a pan

Written 12-18 by p7011 against master 59369537e. Start: notes/T-7011.md (the trace of Asia pan-z10-clock) and its
`artifacts/trainworld/scratch/t7011/trace-l3.json` (per-frame stacks). Paths under `trainworld/app/src/`. Nothing run but
those reads.

## Goals check
No goal made less true. Performance 1 (an edit's wait grows with the edit): nothing here runs per edit. Track rules: none
touched; rows added 0, removed 0.

## What the three owners are (from the trace and the code)
- **Zone boundary bump** (6 frames, 69-100 ms): `zonePlace.ts` `bumpLoaded`'s 250 ms timer. When boundaries arrive and the
  `networkStandIn` flag is set, it bumps `arrivals` and writes `zonesLoaded`. That wakes every network reader in the same
  task: `incomeByDay` (`incomeFor`, 17 ms), `netFigures` (18 ms), LinesTab (10 ms), and `demandClient`'s `onZonesIn`, which
  re-submits the whole network (`serviceFromSnapshot` + `keyOf`, 15-29 ms; its `queueMicrotask` keeps it in the same task).
  Every cache keyed on `zonesIn()` empties too (`stationZone`'s, `midZone`'s, moneyRules', clockWorked's), so each
  station is placed again (`resolvePlace` 11 ms, `zonesTouching` 14 ms). The bumps come about 320 ms apart, chained.
  **The fault:** `networkStandIn` is sticky. Any network place still waiting on a boundary sets it, and that includes a
  place near a failed boundary, or one whose fetch is queued behind pack downloads, as a pan's are. So every boundary batch
  the *view* asks for wakes the whole network, though no network place's answer changed. A place's answer can only change
  while it is unsettled: footprints are kept for good once fetched (cityReach.ts `store`; only failed ones are forgotten).
- **Outline arrival** (1 frame, 103 ms): `coarseOutlines.ts` `applyData` -> `notify` -> trackZones' listener, which clears
  `byEdge` and runs `followTrack`, so `zonesOfLines` tests every edge of the network again (45 ms). A realm that comes into
  view adds outlines of zones far from most of the track. An edge's zones depend only on the outlines of zones whose box
  meets the edge's box: `firstHolding` scans `zonesTouching` at each tested point, and the edge's box holds every tested point.
- **Mousedown** (1 frame, 163 ms, 57 ms of forced layout): Preact remounts Lines tab rows (60 ms incl.: `createElementNS`,
  `Chip`, `LazyTip`) and `GroupPill.tsx` `flushPills` forces a page layout (43 ms self). The trace does not say what the
  mousedown changes that remounts the rows. Not in this landing: see "Owners to file".

## Simplest model
**One invariant: a zone load, or an outline load, wakes only what its new data can change.**
- Boundaries: the network's places still waiting on a boundary are stored once, each with the answer it gave. A boundary
  batch places only those again. Network readers wake (`arrivals`, `zonesLoaded`, `onZonesIn`) only when one of those
  answers changed or settled. A settled place never changes, so it never needs placing again.
- Outlines: an edge keeps its zones across an outline load unless its box meets the box of a zone that load added.

Why nothing simpler works: a longer coalescing timer only spaces the same whole-save wake out, and slows settling. Slicing
the readers (T-6946's "one piece of whole-save work per task") does not fit here: `incomeByDay` is one computed signal, and
four readers would each still redo the whole save for an answer that did not change. A whole-network box test in the outline
listener (skip the redo when no added zone meets the network's box) misses the pan case: on Asia, the view's realms lie
inside the network's box.

## Changes (one landing)
1. **game/zonePlace.ts**
   - Replace the `networkStandIn` flag with a `waiting` map: the key, lon, lat and answer of each network place whose answer
     was a stand-in (`at >= 0`). `placeAt` adds the place where it now sets the flag (a network ask, `view` false).
   - New `settleWaiting()`: `landed++`; place each waiting entry again with `resolvePlace`, write it into `placed`, and drop
     it once settled; bump `arrivals` only if any entry's answer or settledness changed. It returns whether it did.
   - `bumpLoaded`'s timer: `settleWaiting()`, then the `boundaries` listeners (the view, every batch, as now), then the
     `heard` listeners only if it bumped.
   - `flushZonesIn` (T-6525, after `loadFootprints` in the demand client) becomes `settleWaiting()` with no listeners, as
     now. A station the demand client found missing that no reader had placed is in no cache, so nothing is stale.
   - The `placed` cap clearing (50,000) leaves `waiting` alone; settled answers placed again come out the same.
2. **map/coarseOutlines.ts**: `notify` passes the ids `applyData` added: `z.ids` when merged, null when replaced (the
   whole file) and for "unavailable". Listeners that take no argument stay as they are.
3. **game/trackZones.ts**
   - `zonesOfLines` also gives each line's box in degrees (`boxOf(p + i)`, already worked out); `EdgeZones` keeps it.
   - The outline listener: for null, clear `byEdge` as now. Otherwise drop from `byEdge` only the edges whose box meets an
     added zone's `zoneBox` (the added zones' union box first, then each zone's), and edges with a bad (NaN) box. Then
     `rivalsOf.clear()`, `hint = null` and `followTrack` as now; kept edges skip `zonesOfLines` by the existing shape test.
   - `missingRealms` is no longer cleared each run, so a realm a kept edge was worked out without is still asked for
     (`ensureRealmOutlines` already skips loaded realms). Today a failed realm is asked again only because every arrival
     redoes every edge.
   - DEV check (house pattern, `checkPatches()` as T-4150): after a partial redo, a whole `zonesOfLines` over every kept
     edge must give the same zones; otherwise `console.error("T-7011 check: ...")`.
- **Tests:** no new unit test. The zonePlace rule is structural (waiting holds every answer that can change), and a
  trackZones fixture needs the registry and outline files. The game run with `?patch=check` shows the trackZones check
  quiet. Arrivals bump less often, so if a cache keyed on `zonesIn()` was relying on the extra bumps, the game run's
  figures show it.

## Readers, from a search (owner first)
- `networkStandIn` (zonePlace.ts:12, owner): :30, :31, :99. Nothing outside the file.
- `arrivals` / `zonesIn()` (zonePlace.ts:11, :18): moneyRules.ts:99, :213, :337; pointsRules.ts:68; regionRules.ts:47,
  :207; clockWorked.ts:84, :145; zonePlace.ts:122 (`stationZone`), zones.ts:30.
- `onZonesIn` (zonePlace.ts:19): zones.ts:31 (`zonesLoaded`), clockWorked.ts:92, demandClient.ts:332.
- `zonesLoaded` (zones.ts:30): diagram/view.ts:953; achievements.ts:271, :347, :423; listScope.ts:57, :101; money.ts:119;
  regionMoney.ts:33, :55; transitModes.ts:61; map/stationLife.ts:134; ui/Cities.tsx:200; ui/DiagramButton.tsx:52;
  ui/LinesTab.tsx:500.
- `onBoundaries` (zonePlace.ts:14): map/zoneFocus.ts:68 (the view; still every batch).
- `flushZonesIn` (zonePlace.ts:59): demandClient.ts:606; demandClientCache.ts:406, :428.
- Network `placeAt` callers (they fill `waiting`): achievements.ts:514; regionMoney.ts:76, :108, :116, :121;
  regionRules.ts:141, :210; zonePlace.ts:125; map/tripView.ts:539; ui/locate.ts:166. View: map/zoneFocus.ts:37 (`view` true).
  The map/*.ts `placeAt(el, x, y)` calls are screenPlace.ts's, a different function.
- `onOutlinesUpdate` (coarseOutlines.ts:183) listeners: trackZones.ts:47, realms.ts:118, map/cityBoundaries.ts:272,
  diagram/view.ts:881, workers/clockClient.ts:485. `notify` callers: coarseOutlines.ts:179 (`applyData`), :247.
  `applyData` callers: :221 (a realm, merge), :243 (the whole file, replace).
- trackZones.ts (owner): `byEdge` :37, :48, :64, :78; `rivalsOf` :216, :49, :220, :225; `missingRealms` :33, :55, :76,
  :242; `zonesOfLines` :75 only. The `trackZones` signal is unchanged: realms.ts:192; demandClient.ts:307, :383, :519;
  demandClientPacks.ts:706, :1236.

## Deletes
- `networkStandIn` and its three uses.
- `flushZonesIn`'s unconditional `landed++; arrivals++` (it becomes the settle pass).
- The `missingRealms.clear()` at the top of `followTrack`.
- The listener's unconditional `byEdge.clear()` (kept only for a whole-file replace).

## What the player will see
Nothing new on screen. On a big save, panning hitches less while new zone boundaries and outlines load: figures, the Lines
tab and the zones track crosses are no longer redone for every batch. Figures are the same. Station zones settle at the same
moments as before. No text. A changelog item only once the bench shows a frame a player would feel.

## Not asked for
- Idea, not built: `placed`'s 50,000 cap may be below Asia's network places (stations, edge midpoints, 200 m bus pieces), so
  a pass may clear it mid-way and place everything again. Worth one count in a later trace; no change here.
- The `patientFetch` -> `demandViews` frame (83 ms, 13 ms of our JS) is demand publish apply, T-6963's line. Not planned.

## Edit time
No whole-save work is added per edit or preview. `placeAt` adds one map write, and only for a stand-in answer. A boundary
batch now places the waiting entries again (a few hundred at most) where today it re-places the whole network. `followTrack`
per network state is unchanged, apart from keeping a box per edge it already worked out. An outline load adds one box test
per kept edge, on an outline load only.

## Derived state
- `waiting`: the network places answered by a stand-in, written in `placeAt` and `settleWaiting` only. It holds every answer
  that can still change, because a settled answer reads only footprints, which are never dropped once fetched.
- `byEdge`: already derived. It is now kept across an outline load except where an added zone could change it, and the DEV
  check compares that with a whole run.

## Done command, check, stop rule
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`; one game run (App logic) on her
  Leeds save with `?patch=check`: load, pan until a new realm's outlines arrive (`outlines/<realm>.json` in the network log),
  run the clock a day. Must show no "T-7011 check" and no "T-4150 check" error, and the money panel's figures matching master's
  for the same save and day.
- Bench (the orchestrator's: a Sonnet builder, bspeed3 pattern, its own scratch folder): first-zoom, zoom-in-out,
  pan-z10-clock on Asia (`asianita-day633.save`) and Leeds, master then tree, in one `bench_hold.ps1 -Cores 4`.
- Stop rule, in that run on Asia: the `zonePlace.ts` timer and the `coarseOutlines.ts` promise frames are under 50 ms in the
  tree where master shows them over 50 ms, and every other owner's count and worst are no worse than master's (twice as bad
  goes to Anita at once). If bump frames remain, network places were really settling batch by batch: land with
  `finish --left` naming that owner, next a trace of which places settle.

## Owners to file
- **Lines tab rebuilt on a pan's mousedown** {L:edit-speed}. Context: T-7011's trace on her Asia save: a pan stroke's
  mousedown is one 163 ms frame. Preact remounts the Lines tab rows (60 ms), and `GroupPill` `flushPills` forces a page
  layout (43 ms). First find what the mousedown changes; a pill's centring could be kept per text and size rather than measured
  on every mount. Goal: no mousedown frame over 50 ms on her Asia save while master shows one.

## Production files
- `trainworld/app/src/game/zonePlace.ts#bumpLoaded#placeAt#flushZonesIn#settleWaiting`
- `trainworld/app/src/game/trackZones.ts#followTrack#zonesOfLines`
- `trainworld/app/src/map/coarseOutlines.ts#notify#applyData#onOutlinesUpdate`

## Estimate
About 45 min, builder Gemini Neon. Basis: Neon's T-6946 L1 (four parts, renderer) and T-7012 (pick grids) took 14 and 16
minutes from launch to review (launches.jsonl 12-18). T-6976's 114 lines took 12 min of Sonnet. This is about 70 lines over
three files, plus the Leeds game run (about 10 min) and margin for a rebase onto t6946 and t7012 (no shared files).

VERDICT: simplest
