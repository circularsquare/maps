VERDICT: simplest
1. `cellLegs.ts` deletes its own asking/retry loop and reuses `CityBubbles` (`app/src/game/cityBubbles.ts:107-197`) with a per-zone asker set for `bubblesDone`, rather than keeping a second fetching path beside it or depending on bubbles being visible/unfiltered.
   rule: While placing a station, the tag sums the same local trips as the bubbles from every city zone its circle touches, and says "Calculating trips" while any of those zones has no trips yet; exceptions:
   - trips off or zone failed: **keep** (avoids showing "Calculating trips" forever when nothing is running; reported elsewhere)
   - cities beyond the 3 `nearbyZones` (`app/src/game/zones.ts:15`) or neighbors at/below `OVERVIEW_ZOOM` (`8.5`, `app/src/map/intercityView.ts:102`): **keep** (avoids downloading/holding unbounded packs)
   - view center over dead space (`viewedZone` null) with a touched city not in hand: **keep** (matches bubbles; dead space opens no zone)
   - refused spot (shows only refusal) and ports (no trip count): **keep** (existing design, `docs/ui-building.md:872`)
   - first-drawing count up to ~5% low without inter-city trips, unsaid: **keep** (matches bubbles so the count appears during loads)

2. edit time ok
   - No track/route edit or solver path is touched. Per-pointer-move work is a grid lookup (`zonesTouching`, `app/src/game/cities.ts:333`) plus `edgeGrid` `distanceTo` (`app/src/workers/cityReach.ts:180`) per nearby zone and a cell pass over held touched zones, cached by `nearKept` (`app/src/map/stationTool.ts:307-310`). Unreached nearby zones opened with bubbles off open bare in the aux worker (`app/src/workers/demandClientPacks.ts:506`) and never add solving-worker work.

3. derived state: per-zone summed `legs` arrays and revision counter in `app/src/map/cellLegs.ts`, plus per-zone bare-copy asker set in `app/src/game/cityBubbles.ts`
   - `cellLegs.ts` refreshes its held map in one `effect` over `gameDemandView`, `activeCity`, `viewedZone`, `nearbyZones`, `tool`, `demandAskTurn`, `numberedAt`, and `inactiveCities()`, dropping zones that leave and clearing all on `numberedAt` change. Recomputing synchronously on pointer move is impossible because `cityCells`/`cellModes` are async worker queries.
   - `cityBubbles.ts` tracks active askers per zone (updated before `firstModes`, removed on full draw or `stop()`) because `demandClientPacks.ts:1077` `bubbleCopyDone` is a single boolean flag.

4. visible: as asked
   - All strings are reused (`networkTips.calculating`, `commuterView.shareComing` in `app/src/i18n/context.json:661,1811`). Showing `"0 trips within 1km"` matches `docs/ui-building.md:865`, and adding `"Transit share still calculating"` to `attractionMarks.ts` plus loading bars on `nearbyZones` with bubbles off are consistency with existing bubble behavior (`docs/orchestrator.md:138`).

5. limits: ok
   - No fixed speed/memory stop rule (the 1.5 s wait in `cellLegs.test.ts` is the 200× mocked-clock unit test timeout like `app/src/game/cityBubbles.test.ts:20-22,150`), no penalty/refusal/limit removed, and no track rules changed.

6. gaps: three small fixes before launch
   - **`cityBubbles.ts` `bubblesDone` vs `cityBubbles.test.ts:198-204`**: in that test, `b` draws from `last` (never calling `firstModes`) and then draws `fresh`, awaiting `bubblesDone` (`await within(replaced, 1500)`). If `bubblesDone` only fires when removing `this` from a set added before `firstModes`, that test stalls 1.5 s. Fix: remove `this` from the zone's set and call `bubblesDone(this.zone)` whenever the set is empty (no *other* asker holds the bare copy).
   - **`cellLegs.ts` revision / `onLegsReady` staleness**: the plan bumps the revision for `nearKept`/`stationKey` only "when anything held changes", but `near()` also depends on `coming` (`demandComing`, `zoneFailures`, wanted zones, `zonesLoaded`). If a zone fails or trips are turned off without held legs changing, `nearKept`/`stationKey` stays stale and `"Calculating trips"` won't clear. Fix: bump the revision and notify `onLegsReady` when those inputs change too.
   - **Guards in `attractionMarks.ts` and `cellLegs.ts#near`**: in `app/src/map/attractionMarks.ts:280-281`, `!modes` is also true for rural attractions with no cell within 2 km after the zone loads, inactive cities, or trips off/failed — only show `"Transit share still calculating"` when `demandComing` is true and the attraction's zone is in `[activeCity, ...nearbyZones]` without a loaded `modesOf` entry. In `cellLegs.ts#near`, filter touched zones by `zoneShown(id)` as well as `isActive(id)` (matching `app/src/map/zoneFocus.ts:53`) so a hidden realm doesn't turn `"0 trips"` into `null`.
   - Verified clean: all readers of `askLegs` (`stationTool.ts:303`, `tools.ts:239`), `heldLegs` (`stationTool.ts:304`, `toolMarks.ts:126`, `tripView.ts:73`), `onLegsReady` (`tools.ts:238`), and `nearbyZones` (`airportMarks.ts`, `attractionMarks.ts`, `commuterView.ts`, `zoneLoading.ts`, `demandClient.ts`, `demandClientPacks.ts`, `demandLodState.ts`) match; `CORRIDOR_M = 500` (`app/src/map/busLayer.ts:67`) vs 600 m in `docs/ui-building.md:865,873` confirmed; `npm run test:ts`, `npm run check`, `play.mjs`, and `changelog.py` are all allowed by `trainworld/tools/worker_allowlist.py:211,280,496-507`; budget matches App logic (`trainworld/CLAUDE.md:118`); `cellLegs.test.ts` can cite `docs/ui-building.md "Placement help"` and `docs/demand-runtime.md "The first drawing"`; real save `player-typical` (`trainworld/checks/player-saves.json:2-7`) used.

## Goals

goals: none further away
- `T-7922` has no goal id in its `TASKS.md:223` head tag. None of the goals in `trainworld/GOALS.md` are made less true (`nearbyOpen()` in `app/src/workers/demandClientPacks.ts:315` still keeps nearby zones from opening during `inGameLoad()`, preserving Performance 2–3).

CHECK: PASS WITH FIXES

Fixes taken into the plan, 12-26
