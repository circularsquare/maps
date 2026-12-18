# T-6952 plan: a realm's outlines arriving re-place only what lies within reach of its zones

Written against master 2d59288dc by p6949 (read-only). Profile: notes/T-6946.md cause 4. Nothing here was run.

## Model and invariant
- **Invariant: an outline arrival changes `cityWithin` only for places within `ZONE_REACH_M` of a zone it brought; a
  place's cached answer is kept unless such an arrival came after it was worked out.** `cityWithin` asks the outline
  lookup only about `zonesTouching(place, ZONE_REACH_M)` (coarseOutlines.ts:349), else `centreWithin`, which outlines
  never change; so a zone that does not touch the place cannot change its answer.
- Today `setOutlineLookup` bumps `outlinesIn`, and every cache keyed on it drops everything: `railCountries` re-places
  every built node (`railKey`: `cityWithin`, `shiftAt`, footprints decoded again), 175-206 ms on the Asia save once per
  realm. Same fault in two cousins: `lineCountry`'s per-station and per-bus-stop caches (holidays.ts:58-70) and
  realms.ts `followStations` (clears its station-to-realm map at :262). All three get the same fix.
- cities.ts keeps one list of arrivals (the `outlinesIn` value each set, and the CITIES indices it brought, with the union
  of their boxes widened by `ZONE_REACH_M` from `widenedBy`, the boxes `zonesTouching` itself uses). One helper,
  `outlinesMoved(lon, lat, since)`: true if an arrival after `since` brought a zone whose widened box holds the place
  (union box first, then that arrival's zones). An arrival with no zone list (the worker's whole set, a whole-file
  load, or any box crossing the antimeridian) counts as everywhere, today's behaviour.
- Readers keep their cache entry's `outlines` value as now and recompute only when `outlinesMoved` says so. The whole
  pass in `railCountOf` stays but costs a map lookup and a box test per node (well under a millisecond for her nodes).
- Simpler, rejected: patching `railCountries` from the arrived realm's nodes needs a spatial node lookup, which is the
  same pass. `shiftAt` needs nothing (it goes by zone centres, not outlines). Track rules rows: 0 added, 0 removed.

## What the player will see
Panning into a new country no longer stalls for a fifth of a second. Holidays, line countries and realm shading are as
before. Not asked for: nothing.

## Readers (grep; one owner: cities.ts `setOutlineLookup` / `outlinesIn`)
- `setOutlineLookup`: coarseOutlines.ts:346 `placeBy`, called by `applyData` :178 (main thread, per realm or whole
  file) and `readOutlinesForPlaces` :371 (worker, clock.worker.ts:236, whole set each time).
- `outlinesIn` caches: holidays.ts:58-70 (`lineCountry`), :90-121 (`railCountries`, `railKey`), realms.ts:258-263
  (`followStations`). Signal only (left as is, cheap): zoneFocus.ts:75 (view, one place), LinesTab.tsx:174 (re-render,
  reads `lineCountry`, now cached).
- `cityWithin`'s own memo `within` (cities.ts:252) still clears on each arrival: it is per-ask, and after this fix only
  places actually re-asked recompute.

## Changes
- cities.ts: `setOutlineLookup(f, zones?)` records the arrival; new `outlinesMoved`. coarseOutlines.ts `applyData` passes
  the realm doc's zone ids (none for a whole-file replace); `placeBy` forwards them.
- holidays.ts `railKey`, `lineCountry`: recompute when moved, or when the node or station moved, as now.
- realms.ts `followStations`: drop only entries `outlinesMoved` names, instead of `at.clear()`.

## Deletes
- realms.ts `followStations`'s `at.clear()` on every outlines change.

## Production files
- trainworld/app/src/game/cities.ts#setOutlineLookup#outlinesMoved
- trainworld/app/src/map/coarseOutlines.ts#applyData#placeBy
- trainworld/app/src/game/holidays.ts#railKey#lineCountry
- trainworld/app/src/game/realms.ts#followStations

## Done command and tests
- `npm run check --prefix trainworld/app`; `?patch=check` keeps holidays.ts:105's T-4150 check silent (patched counts
  equal a whole count) after panning into two new realms with `node trainworld/checks/play.mjs` on NYC; the holiday icon
  and realm shading match before. Gates `--change fix`. No unit test (the T-4150 check already compares with a full pass).
- Timing (a Claude builder; `node <own scratch>/probe2.mjs` allowed for Claude only): a new scenario run first after load,
  `realms-z8`: center [-48, -15], zoom 8, oneway, 10 strokes, amp 600 (west across Brazil into Bolivia and Peru, realms
  not loaded yet), on artifacts/trainworld/perfbench/saves/asianita-day633.save after the trips card is gone, before and
  after in one run on its own Vite. Report frames over 50 ms, worst frame, LoAF entries naming `railCountries`/`railKey`.
  Stop rule: none of those in after, worst below before.

## Estimate and builder
About 35 min of code plus ~20 for timing. Astra (app only). No function shared with T-6949 or T-6951 (T-6951 edits
zonePlace.ts and zoneFocus.ts, neither touched here).

## Plan check, answered
1. VERDICT: simplest (one arrival log and one test, used by the three caches that cleared wholesale).
2. edit time ok (edits keep the `railCountries` diff patch; the arrival pass is a lookup per node, once per realm).
3. derived state: the arrival list in cities.ts, appended at each `setOutlineLookup`, never edited; caches check it.
4. visible: as asked.
5. limits: ok (stop rule compares with before in the same run; no number removed).
6. gaps: none; goal P1 still untrue as a whole (a pan stall, not an edit wait); held by other edit-speed tasks.
