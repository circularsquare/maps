# T-8117 plan: a cable car line's texts say cabins

**Call made mid-build, 12-28 19:52 (orchestrator, to t8117):** Review by Opus: right but for two points. FIX 1: trackHover.ts edgeVehicles (331-332) words a piece of train track shared by a tram line and a train line from the first line in the save's order, so the Profit hover can say 'Running trams' and the Speed hover 'Fastest tram' where master says trains. Keep the early answers for tram, cable and busway track; for the rest use master's rule: tram only when there is a line and every line on the piece is a tram line, by the stored mode, else train. FIX 2: faultText in routeFaults.ts has a default vehicle 'train', which docs/localization.md 217-218 forbids: make it required and pass 'train' in the six calls of routeFaults.test.ts. No expected sentence changes. Then the full checks: WASM build, typecheck, app tests, i18n check, gates, test --full, and one game run on a cable car line: its line panel, the buy more window, a station it stops at and a blueprint with cabins in it. Pictures in C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8117/ (one good one of the line panel for Anita). Write C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8117/strings-en.txt with every English string old -> new exactly as shown on screen for a cable car line, sorted by place, reused ones marked; no code names. Write notes/T-8117.md, one raw changelog item, and report Fate: done.

**Call made mid-build, 12-28 20:17 (orchestrator, to t8117):** The close check is right, and it is in your plan's goal: lineInspector.sub and lineInspector.brokenSub have no cabin case in any of the 15 other languages, so a cable car line's summary still says train there. Add the case with each language's word for a cable car (the transport, as transitModes.cable has it, not the cabin). These look like part of the 7 keys you called left over from T-7883 stage 4: do all 7 now in the 15 languages, sources too, through l10n.mjs merge, so nothing about cable cars is left untranslated. List the 7 keys in the report. Then run i18n.mjs --no-scan, gates and the typecheck; no new game run and no Rust tests are needed, since only language files change. End with Fate: done.

Written against master 2342972ea plus stage 4 of `notes/T-7883-bar-plan.md`. From reading the code: no tests, typecheck or game were run. Paths are under `trainworld/`, and `app/src/` is left off where clear.

**Two things in the task text differ from master**
- "A fifth noun can't just be added" is out of date. Since T-7674 (7eb46d2f7), `other` stands for exactly one kind, `checks/i18n.mjs` faults a text that leaves a kind unnamed, and the dev game logs an error when a text shows for a kind it doesn't word.
- A cable line does have Exact schedules and "Use exact stops" on master: the app hides them only for buses and ferries, and the sim refuses only those. So this plan words them (question 2).

## Decided 12-28 (New modes), overrides the rest

- Stage 4 (notes/T-7883-bar-plan.md section 7) leaves these out on cable car lines: the length row, Exact schedules, "Use exact stops"; the sim refuses the last two. So the ten exact texts drop out (point 9), and lineInspector.trainLength, .trainLengthLabel with the running cost line in that hover (point 7's TrainLength).
- schedule.limit needs no cabin case if only the 12 s gap can limit a cable line: stage 4 words that itself (schedule.limitCable). The builder confirms it by reading.
- Cable cars keep sharing the train's line shape (point 3 stands). "train" on tram lines in Exact schedules is a separate small task.

## From the check (notes/T-8117-check.md), part of the plan

- With the choices above 59 texts are left (57 changed, 2 new), and ExactStops.tsx, SchedulePanel.tsx, TrainTable.tsx and schedule.tsx drop out of the files; lineInspector.fits goes back to rail only.
- Blueprint.tsx: kind 19 also goes into NOT_TRACK and NOUN ("cabin"), or its row doesn't show in one view and its hover says "item".
- StationInspector.tsx: the length row says "1 car" on a cable station. Hide it where the platform length can't change (specOf(s).platform has one value).
- lineShape.ts exports ShapeMode = Exclude<Vehicle, "cabin">; game/ui.ts and game/modes.ts use it, and both join the production files, or the typecheck fails.
- No separate script for the renamed placeholders: l10n.mjs merge rewrites messages and sources for all keys in the one landing (batch needs --out).
- After T-8116 (endWhy.ts, StationUpgrades.tsx, en.json, context.json) and T-7883 stage 4.

## 1. Simplest model
**Invariant: every text that names what a line runs takes `{vehicle}` from `vehicleOf` or `stationVehicle`, and every such text a cable line can show names `cabin`.**
- Add `"cabin"` to `VEHICLES`. The check then lists the 39 texts worded for every kind.
- Don't add it to the `rail` group, as docs/localization.md now advises: that forces cabin words into 72 texts a cable never shows. Add a group `track` (train, tram, cabin) after `rail`, for the rail texts it can show. Naming only `tram` still means `rail`.
- Pass the `Vehicle` where the code now passes `tram ? "tram" : "train"`. There a cable silently reads as a train, and neither check sees it.
- Nine texts choose by another placeholder (`bus`, `kind`, `vehicles`). Rename it to `{vehicle}`, so the check covers them from now on.
- Why nothing simpler works: replacing the word when shown, or one shared noun put into each sentence, breaks case, gender, plurals and counters in most of the 15 languages, and docs/localization.md forbids joined sentence pieces.
- Track rule rows: 0 added, 0 removed.

**How many texts:** 122 choose by `{vehicle}` (39 for every kind, 82 train/tram, 1 bus/boat). A cable needs 39 + 10 of the 82 + 9 renamed + 10 Exact texts + 2 blueprint nouns = **70 changed and 2 new**, in 16 languages.

**Never shown for a cable (72 of the 82):** all of capacityKinds and capacityMarkers, routeFault, brokenNoTurn, endWhy.past, reversals, waits and holds, segLost, expandTip, tooShort. `t7883_cabins_go_round_at_both_ends` shows why: no capacity resources, and no reason at the ends. If one does show, the dev error names it.

## 2. What changes, by file and function
1. **game/vehicleKinds.ts:** `cabin`, and the `track` group.
2. **game/vehicle.ts:** `vehicleOf` answers cabin from the line's type and `stationVehicle` from the station's track kind. `MODE_WORDS` gets a cabin entry with no extra words, so a line named "Cable car 1" stays whole. `onRails` stays false for a cabin, which is right for both its readers (counted as cabins, not cars).
3. **game/lineShape.ts, lineShapeState.ts#lineMode:** a cable keeps sharing the train's bullet shape, so no new Settings row (question 3).
4. **Boolean to `Vehicle`:** the rows marked B in section 3.
5. **Renamed to `{vehicle}`:** tripText.rideTip, .rideTipPlanned, .rideTipLate; constructButton.tipBoth, .tipBuild, .tipNone; moneyText.running; trackHover.running, .noVehicles. One script renames the placeholder and its options in all languages.
6. **LineInspector.tsx#TrainType:** its label is worded even when its row is hidden. Word it only when the row shows, or the dev error fires for nothing.
7. **"1 car":** `TrainLength` and CrowdingPanel's summary use `vehiclesText` for a cabin. `TrainLength` leaves out the running cost line when both rates are 0.
8. **trackPrice.ts#lineUpkeepLines:** nothing for a cable. One line per cable and no wear make both sentences untrue.
9. **Exact texts:** ExactStops.tsx, SchedulePanel.tsx, TrainTable.tsx and schedule.tsx pass `{vehicle}`. The tram option repeats today's "train" words, so trams don't change (question 4).
10. **Sim, wasm/money.rs:** the cabin's `FLEET_ROWS` entry gets vehicle 5, and `blueprint_quote` a bill row for vehicle 5, kind 19 (looks free; confirm). Also the comment on `take_bought_vehicle`, `BOUGHT_VEHICLE` in clockMoney.ts, and the row's name, heading and noun in Blueprint.tsx.
11. **glossary.json:** "cabin", checked, one rendering per language. The check then fails a translation that uses another word.
12. **docs/localization.md:** a new kind joins a group only for texts it can show.

**Translators.** `l10n.mjs batch <lang> --keys <list>` gives each language the same 72 keys with the old translation, and `merge` writes and checks them: 15 batches. By hand: case, gender and plurals (ru, pl, ar, tr, de), counters (ja, zh, ko), and every whole-sentence case. The check faults a missing option, so all languages land together.

## 3. Readers
| Reader | Owner after |
|---|---|
| vehicle.ts:13, :17; LineInspector, BusInspector, schedule.tsx, trip.ts, tripText.ts, today.ts, issues.ts, places.ts, networkTips.ts:86, trackTagRows.ts:129 | `vehicleOf` / `stationVehicle` |
| world.ts:265, TroubleList.tsx:56 `lineVehicle` | `vehicleOf` |
| B: endWhy.ts:28 | `vehicleOf` |
| B: routeFaults.ts:56, :87, :97; callers LineInspector.tsx:926, :938, TroubleList.tsx:74, routeMarks.ts:66 | caller's `vehicleOf` |
| B: upgrades.ts:40; StationUpgrades.tsx:197, :213 | `stationVehicle`: tram if all are trams, cabin if all are cable, else train |
| B: reversalMarks.ts:52, :122; TroubleList.tsx:104 | `vehicleOf` |
| B: trackHover.ts:142-164, :257, :283-319, :347-351 | `edgeVehicles`, now a `Vehicle` from the track kind |
| B: LineInspector.tsx:566 (from :794), :932; BusInspector.tsx:549 | `vehicleOf` |
| Left alone, capacity spots a cable never has: TroubleList.tsx:113, capacityMarkers.ts:102 | as now |
| lineShape.ts:16, lineShapeState.ts:27, ui.ts:375, LineTitle.tsx:114 | `lineMode` |
| MoneyText.tsx:17-22 | `Vehicle`, `RUNNING_KIND` gone |
| clockMoney.ts:46, clockClient.ts:150 | `FLEET_ROWS[..].vehicle` |
| Blueprint.tsx:64, :79, :147, :363 | sim bill row kind |

## Deletes
- `RUNNING_KIND` (MoneyText.tsx), ConstructButton's own `Kind`, and the "trams"/"trains"/"boats"/"buses" strings in trackHover.ts.
- The boolean `tram` parameters of `faultText`, `detourText`, `doesAll` and `stretchTip`.

## 4. Proposed English (Anita reviews)
Only the cabin case is added; other kinds keep their words. Old is what a cable line shows today.

**Only the noun changes, train(s) -> cabin(s), capitals as now:** complexMap.riders, crowdingPanel.noService, issues.moneyTrains, networkTips.train, oneRider.tip, schedule.departedFull, .leavingFull, .limit, .many, .manyCap, .stepperLabel, .vehicles, .weekendLabel, stationInspector.leftBehind, .noTrain, stopOnly.oneWay, today.shortStretch, trackTagRows.fastest, trainInspector.finished, .follow, .title, .typical, trip.waitRoom, tripInspector.firstToCome, .fullWaitTip, .waitForRoom, tripText.rideTip, .rideTipPlanned, .rideTipLate, .termFirstToCome, .termWaitingForRoom, tripView.rideDetail, troubleList.fixCrowded, .full, .leftBehind, upgrades.waitingDoes, .waitingDoesAll, vehicle.noun, lineInspector.constructed, .repeatTrackTip, .trainLength, .trainLengthLabel, moneyText.running, trackHover.running, .noVehicles.

**The train's words kept** (a cable station has platforms): networkTips.nobody, .fullestFull, .fullestPct, schedule.leftBehind, lineInspector.fits.

| Text | Old -> new |
|---|---|
| clockClient.trainsBought | the train's sentence -> More cabins bought for {price}. |
| lineInspector.reach | Trains reach {speed} -> Cabins reach {speed} |
| lineInspector.why | The trains' top speed is {speed} -> The cabins' top speed is {speed}; Curves hold trains to {speed} here -> Curves hold cabins to {speed} here; Normal track holds trains to {speed} -> The cable holds cabins to {speed} |
| lineInspector.whyLimit | the train's sentence -> A speed limit on the cable holds cabins to {speed} here |
| lineInspector.whyRamp | the train's sentence -> A ramp limits cabins to {speed} here |
| constructButton.tipBoth | Track and stations {build}, trains {trains}. Trains run once it is constructed. -> Cable and stations {build}, cabins {trains}. Cabins run once it is constructed. |
| constructButton.tipBuild / .tipNone | -> Cable and stations {build}. Cabins run once it is constructed. / Cabins run once it is constructed. |
| exactStops.anyTip | Trains use any platform here -> Cabins use any platform here |
| schedulePanel.exactTip | Move, add and remove single trains -> Move, add and remove single cabins |
| schedulePanel.dailyTrains / .dailyTrainsTip | Daily trains / Trains each way per day -> Daily cabins / Cabins each way per day |
| schedulePanel.dailyFleet | No trains needed, # trains needed -> No cabins needed, # cabin needed, # cabins needed |
| schedulePanel.addTrain / .removeTrain | Add train / Remove train -> Add cabin / Remove cabin |
| schedulePanel.leaveExactAsk | Your moved, added and removed trains will be lost. -> Your moved, added and removed cabins will be lost. |
| schedulePanel.dropTrainChanges | Drop train changes -> Drop cabin changes |
| schedulePanel.waitEven | {wait} if the trains were evenly spaced -> {wait} if the cabins were evenly spaced |
| blueprint.baseCostPer / .factorName | per car / Cars -> per cabin / Cabins |
| new blueprint.kindCabins / .newCabins | Trains / # new cars -> Cabins / # new cabin, # new cabins |

## 5. What the player will see
On a cable car line, every panel, hover, alert and bill that said train or car says cabin, in all 16 languages. Two lines go because they are untrue for a cable: the running cost line in the length hover, and the lines on sharing upkeep by trains. Other kinds read as before.

## Not asked for (not built until she says yes)
1. A cabin's length can't change, so its row always reads "Cabin length, 1 cabin". Leave the row out on cable car lines?
2. Leave out Exact schedules and "Use exact stops" on cable car lines? A yes removes those 10 texts from this task.
3. Should cable cars get their own row under line shapes in Settings? Today they share the train's.
4. Exact schedules say "train" on tram lines too. Should those say tram?

For stage 4, not here: `upgradeCellState` still offers a Terminal at a cable station, which the sim refuses.

## 6 and 7. Edit time and derived state
Edit time: no change, only words and one loop entry in the bill. Derived state: none.

## 8. Production files
- trainworld/app/src/game/vehicleKinds.ts#*
- trainworld/app/src/game/vehicle.ts#vehicleOf#stationVehicle#MODE_WORDS
- trainworld/app/src/game/world.ts#lineVehicle
- trainworld/app/src/game/lineShape.ts#MODE_SHAPES
- trainworld/app/src/game/lineShapeState.ts#lineMode
- trainworld/app/src/game/ui.ts#DisplaySettings
- trainworld/app/src/game/modes.ts#*
- trainworld/app/src/ui/inspector/StationInspector.tsx#*
- trainworld/app/src/game/endWhy.ts#openEndText
- trainworld/app/src/game/routeFaults.ts#faultText#detourText#brokenLineText
- trainworld/app/src/game/routeFaults.test.ts#*
- trainworld/app/src/game/upgrades.ts#UPGRADE_TEXT
- trainworld/app/src/game/tripText.ts#rideTip
- trainworld/app/src/map/reversalMarks.ts#reversalsOf
- trainworld/app/src/map/routeMarks.ts#hoverAt
- trainworld/app/src/map/trackHover.ts#lineTip#busRows#profitRows#stretchMoneyRows#edgeVehicles#trackFacts
- trainworld/app/src/ui/MoneyText.tsx#*
- trainworld/app/src/ui/Blueprint.tsx#*
- trainworld/app/src/ui/trackPrice.ts#lineUpkeepLines
- trainworld/app/src/ui/TroubleList.tsx#*
- trainworld/app/src/ui/inspector/ConstructButton.tsx#*
- trainworld/app/src/ui/inspector/LineInspector.tsx#*
- trainworld/app/src/ui/inspector/BusInspector.tsx#*
- trainworld/app/src/ui/inspector/CrowdingPanel.tsx#*
- trainworld/app/src/ui/inspector/StationUpgrades.tsx#ComplexUpgrade
- trainworld/app/src/workers/clockMoney.ts#BOUGHT_VEHICLE
- trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS#blueprint_quote
- trainworld/sim/src/track/wasm/edits.rs#take_bought_vehicle
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t7883_cabins_go_round_at_both_ends
- trainworld/app/src/i18n/context.json, trainworld/app/src/i18n/glossary.json, trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/messages/ar.json, trainworld/app/src/i18n/messages/ca.json, trainworld/app/src/i18n/messages/de.json, trainworld/app/src/i18n/messages/es.json, trainworld/app/src/i18n/messages/fr.json, trainworld/app/src/i18n/messages/id.json, trainworld/app/src/i18n/messages/it.json, trainworld/app/src/i18n/messages/ja.json
- trainworld/app/src/i18n/messages/ko.json, trainworld/app/src/i18n/messages/pl.json, trainworld/app/src/i18n/messages/pt.json, trainworld/app/src/i18n/messages/ru.json, trainworld/app/src/i18n/messages/tr.json, trainworld/app/src/i18n/messages/zh-Hans.json, trainworld/app/src/i18n/messages/zh-TW.json
- trainworld/app/src/i18n/sources/ar.json, trainworld/app/src/i18n/sources/ca.json, trainworld/app/src/i18n/sources/de.json, trainworld/app/src/i18n/sources/es.json, trainworld/app/src/i18n/sources/fr.json, trainworld/app/src/i18n/sources/id.json, trainworld/app/src/i18n/sources/it.json, trainworld/app/src/i18n/sources/ja.json
- trainworld/app/src/i18n/sources/ko.json, trainworld/app/src/i18n/sources/pl.json, trainworld/app/src/i18n/sources/pt.json, trainworld/app/src/i18n/sources/ru.json, trainworld/app/src/i18n/sources/tr.json, trainworld/app/src/i18n/sources/zh-Hans.json, trainworld/app/src/i18n/sources/zh-TW.json
- trainworld/docs/localization.md

## 9. Done, tests, fixture
- **First, count:** add only `"cabin"` and run `node trainworld/checks/i18n.mjs --no-scan`. It must fault the 39 every-kind texts. **Stop** if it names others, beyond any stage 4 added.
- **Done:** that command with 0 faults, `node trainworld/checks/ts-test.mjs src/game/routeFaults.test.ts` and `python trainworld/tools/agent_cargo.py test fleet_tests`; the worker allowlist takes all three. `npm --prefix trainworld/app run check` (typecheck) is refused for a Gemini worker.
- **Sim:** extend `t7883_cabins_go_round_at_both_ends` (R115), no new test. It must show new cabins on their own bill row, not the cars' row, and vehicle 5 after a purchase.
- **App:** routeFaults.test.ts passes a vehicle and expects the same sentences as on master.
- **Game run:** one cable line drawn with stage 4's button, like that test's scene. Open the line, schedule (Exact too), crowding, train, station and complex panels, the Issues list, a trip, the blueprint, and the Speed and Profit hovers. It must show no "shown for a cabin" console error and no "train" or "car" about the line. If the line can't be made in 2 runs, stop and report. `smoke.mjs` is refused for workers.
- **9a:** no rule rows change. **9b:** no goal is further away. Stop if any other kind's words change. **9c:** differences from what she asked are at the top.
- **Not checked:** whether an odd stop order can really make a cable pass its track twice (repeatTrackTip is worded in case).

## 10. Estimate
**About 90 minutes** for one Sonnet builder, with the languages split among translator agents. Records: T-7998 114 min (same tables), T-8001 57, T-7984 38, T-7674 24. Past translation batches took 4 to 20 min each. If it must be split: first the renames and boolean-to-`Vehicle` with no text change, then cabin.

VERDICT: simplest
