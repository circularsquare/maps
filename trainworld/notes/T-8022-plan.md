# T-8022 plan: no function assumes "train" when the vehicle is left out

Written 12-27 from master f2d0732c8 by reading and searching. Nothing was run. App only: one landing, no track rule rows added or removed.

**Where it differs from the task's list:**
- `describeIssue` and `describeIssues` lose their vehicle argument. What the edit would have bought now carries it.
- `termLabel` (trip terms) isn't on the list but has the same fault, so it is included.

## Simplest model
**Invariant: a function that words a vehicle has no "train" default. The caller names the vehicle, or the typecheck fails.**

- **Capacity, crowding and speed:** the default goes and the argument is required.
- **Issues:** only the "not enough money" text uses the vehicle, and only when the edit buys vehicles. Today `buys: "trains"` and `vehicle` are two arguments that must agree. They become one: `buys` is a `Vehicle`, `"construction"` or left out. The roughly 30 callers about track and stations then have no vehicle to pass.
- **Trip terms:** 2 of about 25 terms name a vehicle. Left out, the word becomes "ride", which both texts already have for mixed trips.

Nothing simpler works. Only dropping the defaults in `issues.ts` would make every track and station refusal pass a vehicle that is never read.

## Changes
1. **`game/capacityKinds.ts`**
   - Drop the default in `capacityKind`, `spotName`, `fullTitle`, `fullParts`, `fullTip`.
   - `atStation` reads only `prep`, which is the same for every vehicle. It passes "train" itself, with a comment saying why.
2. **`game/issues.ts`**
   - `Buys` becomes `Vehicle | "construction"`.
   - `describeIssue` and `describeIssues` take kinds, `buys`, `station`, `spec`. Any `buys` other than "construction" words the purchase with that vehicle.
3. **`game/world.ts`**
   - `buysOf` turns the op's trait "trains" into its line's vehicle (`lineVehicle`). "construction" and none pass through.
   - `refusalText` and `sayShort` pass the one value. `editTraits.ts` keeps its trait.
4. **Callers that pass `undefined, undefined, true` or `false`:** one `undefined` goes. The typecheck finds any missed, since `true` would land on `spec`.
5. **`game/today.ts`**
   - In `crowdLevel`, `crowdIn` and `rowDot`, `vehicle` is required and moves before `flip`, since a required argument can't follow optional ones.
6. **`ui/LinesTab.tsx`**
   - `TrainsNow` takes `vehicle` in place of `bus`, `ferry` and `tram`; `LineRow` passes `vehicleOf(st)`. Today a bus line's crowding is asked for as "train".
   - The bus and boat hover keeps its own texts, chosen by `vehicle`.
7. **`ui/inspector/schedule.tsx`:** `LevelName` passes its vehicle in the new place.
8. **`map/capacityMarkers.ts`, `map/trackTagRows.ts`:** drop the default in `capacityTip`, `tphRow` and `trainSpeedFact`. The last is typed `Vehicle`, not string.
9. **`game/tripText.ts`, `ui/inspector/TripInspector.tsx`:** `termLabel` takes `Vehicle | "ride"`, "ride" when left out. `termLabelCap` requires it.
10. **`docs/localization.md`, "Texts worded by vehicle":** one sentence with the invariant.

## Readers (from a search of app/src; owner in brackets)
- **capacityKind [capacityKinds.ts]:** capacityKinds.ts:77, 81, 90, 99; capacityMarkers.ts:69; TroubleList.tsx:104, 117. All outside callers pass a vehicle.
- **atStation:** TroubleList.tsx:117, 118, 135; LineInspector.tsx:96.
- **spotName:** places.ts:13. **fullTitle, fullParts, fullTip:** LineInspector.tsx:145. All pass one.
- **describeIssue [issues.ts]:** issues.ts:231; buildingDraw.ts:389, 612.
- **describeIssues, argument list changes:** world.ts:252, 373; rebuild.ts:79; ferryDraw.ts:493, 521, 1113, 1123; stationFree.ts:136, 178; stationPort.ts:129; stationTool.ts:129, 195, 241, 915, 967.
- **describeIssues, unchanged:** issues.ts:152; blueprintPick.ts:320, 682; blueprintBox.ts:154, 482; buildingDraw.ts:532; edgeEdit.ts:234; nodeDrag.ts:241; toolDelete.ts:458; trackDraw.ts:176, 668; trackTagRows.ts:297; SavesPanel.tsx:638; TrackPicture.tsx:36; LineInspector.tsx:489; PlatformPicture.tsx:97.
- **Buys:** world.ts:14, 256.
- **crowdLevel [today.ts]:** LinesTab.tsx:116. **crowdIn:** today.ts:148, 187. **rowDot:** schedule.tsx:276; rowDot.test.ts:35.
- **capacityTip [capacityMarkers.ts]:** :166. **tphRow:** :71, 102; trackHover.ts:123.
- **trainSpeedFact [trackTagRows.ts]:** trackHover.ts:164, 351. `trackHover.ts` needs no edit.
- **termLabel [tripText.ts]:** MarketTrip.tsx:49-57, 71, 73, 130-136, 451; TripInspector.tsx:55, 70, 75, 85, 267, 518-522, 532. The two terms that name a vehicle already get one (MarketTrip:73; TripInspector:55, 70, 243).

**Left as they are, on purpose:**
- **A line the game doesn't know reads as train:** `lineVehicle` (world.ts:261, TroubleList.tsx:56), lineShapeState.ts:29, networkTips.ts:86, ComplexMap.tsx:195, LineInspector.tsx:599.
- **`tram ? "tram" : "train"` from track:** capacityMarkers.ts:102, 166; TroubleList.tsx:113; trackHover.ts:351 and others. The caller does name a vehicle. A cable car on its own track would need these changed, so that belongs to the task that adds such track.

## Deletes
- Every `vehicle = "train"` default: 5 in capacityKinds, 2 in issues, 3 in today, 2 in capacityMarkers, 1 in trackTagRows, 1 in tripText
- The `vehicle` argument of `describeIssue` and `describeIssues`, and the `"trains"` value of `Buys`
- The `bus`, `ferry` and `tram` props of `TrainsNow`

## What the player will see
Nothing changes. Every text that names a vehicle is already given one, or falls to the same word as before. No new strings, no changelog item.

## Not asked for (out of the build until Anita says yes)
- **Weekend trains for all lines, refused for money:** it says "Not enough money to buy trains", even if you only run trams, because the edit names no line. Use the existing "Not enough money. This costs ..." there? Settled by the orchestrator: yes, build it; the string exists already.
- **The tutorial's crowding hover on a bus or ferry line:** it says "More trains would run mostly empty". Word it for buses and boats too? I'd say yes, as its own small task, since 15 translations need the same words.
- **A trip's other routes:** the hover comparing one with the main route can say "waiting for a train with room" when that route has no such wait, whatever it runs. Say "ride" there?

## Edit time, derived state, goals
- **Edit time ok:** arguments only, with no new scan, cache or per-edit work.
- **Derived state:** none.
- **Goals:** none further away. No refusal is added or removed.

## Tests and done command
No new test: the typecheck enforces the rule. `rowDot.test.ts` passes a vehicle in its one call, with the same expected results. No fixture needed.

1. `npm run check --prefix trainworld/app`
2. `npm run test:ts --prefix trainworld/app src/game/rowDot.test.ts`
3. `node trainworld/checks/i18n.mjs --no-scan`: 0 faults, as T-7674 recorded on 12-27. If not 0, compare with master.
4. One game run on player-typical with `play.mjs`, on your own Vite:
   - Hover the crowding dot on a train line and a bus line, in the line panel and the Lines list.
   - Open the Issues list, and hover a capacity dot.
   - Try to place a station where it is refused.
   - Look for the right noun and no "worded for" console error. If one appears, compare with master.
5. Search `app/src` for `vehicle: Vehicle = "train"`, `vehicle = "train"` and `vehicle: string = "train"`: none left.
6. `node trainworld/checks/gates.mjs --change refactor`

**Stop rule:** if a caller has no vehicle to pass, don't write "train" there. Report the place.

## Production files
- `trainworld/app/src/game/capacityKinds.ts#capacityKind#atStation#spotName#fullTitle#fullParts#fullTip`
- `trainworld/app/src/game/issues.ts#Buys#describeIssue#describeIssues`
- `trainworld/app/src/game/world.ts#refusalText#buysOf#sayShort`
- `trainworld/app/src/game/rebuild.ts#fetchRebuildQuote`
- `trainworld/app/src/game/today.ts#crowdLevel#crowdIn#rowDot`
- `trainworld/app/src/game/rowDot.test.ts#*`
- `trainworld/app/src/game/tripText.ts#termLabel`
- `trainworld/app/src/map/capacityMarkers.ts#capacityTip#tphRow`
- `trainworld/app/src/map/trackTagRows.ts#trainSpeedFact`
- `trainworld/app/src/map/ferryDraw.ts#FerryDraw`
- `trainworld/app/src/map/stationFree.ts#freeGhost#freeClick`
- `trainworld/app/src/map/stationPort.ts#portClick`
- `trainworld/app/src/map/stationTool.ts#roadCheck#stationClick#guessFor#checkGhost`
- `trainworld/app/src/ui/LinesTab.tsx#TrainsNow#LineRow`
- `trainworld/app/src/ui/inspector/schedule.tsx#LevelName`
- `trainworld/app/src/ui/inspector/TripInspector.tsx#termLabelCap`
- `trainworld/docs/localization.md`

## Beside others

None of these is `clockClient.ts`, `clockMain.ts`, `clock.worker.ts` or `protocolEdits.ts`, and none is in the plans of T-8006, T-7302 or T-8016.

## Estimate
About 40 lines changed, **25-30 min**. T-7674 took 38 min from launch to landing for 85 lines in and 10 out. Builder: Sonnet, since this isn't track work and the choices are settled here.

VERDICT: simplest
