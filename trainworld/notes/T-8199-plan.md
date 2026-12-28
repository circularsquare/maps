I couldn't save this: my tools here are read-only, so nothing is in `notes/`. It is ready to paste in as `trainworld/notes/T-8199-plan.md`. I ran nothing.

# T-8199 plan: a late train stays on the map when the hour changes

12-28. [R] = read in tree t8188, which lands first. [I] = inferred. Paths are under `trainworld/` unless they start with `trainworld/`.

## Context
- [R] The page draws from one list of trips per game hour. The sim fills it with every trip that leaves before the hour ends and whose `end` is after the hour starts (`sim/src/track/service.rs:1613`).
- [R] `end` is by the timetable. The page's train guard draws held trains later than that (`lag`, `app/src/map/trainGuard.ts`). A trip due to end at 07:58 but running 3 minutes late is missing from the 08:00 list, so its train vanishes at 08:00.
- [R] Its next trip is in the list and carries the same lag, so the train reappears only when that trip leaves, late. That is the 2 to 4 minutes seen.
- [R] Following the train and its panel also break, because both look the trip up in the list (`trainFollow.ts:21`, `TrainInspector.tsx:36`).

## Rule
**An hour's list holds every trip whose train can still be on the map in that hour, counting the latest a train can be drawn.** Exceptions: none.

**How late that is:** 20 minutes. After T-8188 a trip is drawn no later than its `end` plus its lag. The guard drops a train it would hold past `LAG_MAX = 1200` (`trainGuard.ts:59`; `capLag`, and the same test in `holdOnSingles`).

## Model
The sim's hour list starts 20 minutes before the hour. One window, no new data.

**Why the page doesn't keep its own trips instead:** it would have to copy the late rows out of the old hour (trips, ends, next trips, platforms, loads, stands). The loads point into the old hour's own table. The copy would be needed again each time this hour's list is resent, after an edit or new riders, when the line may have changed. That is a second list to keep in sync. The sim's list already holds trips that ended earlier in the hour, so rows for finished trips are nothing new to any reader.

## Change
1. `sim/src/track/params.rs`: `LATE_MAX_S = 1200.0`, the latest a train is drawn behind its timetable.
2. `service.rs`: `hour_window(epoch)` gives `(epoch - LATE_MAX_S, epoch + 3600)`. The three places that make an hour's list use it: `wasm/trip_memo.rs:94`, `trips_whole` (`wasm/service.rs:157`), `boarding_hour_whole` (`wasm/boarding.rs:96`). `Service::trips` and `line_trips` stay as they are.
3. `service/eras.rs:385`: a line's pattern from before an edit is kept `LATE_MAX_S` longer. Otherwise the list's first 20 minutes could be rebuilt from the new pattern, and a late train from before the edit would vanish.
4. The page's copy of the limit: move `LAG_MAX` to `map/profiles.ts` as `LATE_MAX_S`, used by `trainGuard.ts`. Add `TrackApi.late_max_s()`, and compare the two in `workers/clockPanic.ts` beside the `SLOTS` check (line 212).
5. `TrainInspector.tsx:115`: the "typical" train's riders averages every trip in the list. Skip those with `tripEnds[k] <= 0`, so the figure stays as it is now.

## Every reader of the list [R]
| Reader | Effect |
|---|---|
| Boarding hour (`boarding/hour.rs`) | Made from the same list, so the rows still line up. The extra trips get loads. Platforms, fares and money come from the account, not the list: unchanged |
| `clockDemand.ts` `sliceTrips`, `clockBays.ts`, `assignBays` | Already read the hour before too and drop repeats: unchanged |
| `rendererTrains.ts` `sync`, `trainStands` | Longer arrays, same layout |
| `trainGuard.ts` `remap` | Carries lag by profile and departure, so the late trip keeps its lag. An on-time finished trip starts with none and stays hidden |
| Shader, `trainCull.ts`, `pick.ts`, `networkTips.ts`, `cameraFollow.ts`, `trainFollow.ts` | The late trip is found again; finished ones fail `tripDrawn` |
| `stationLife.ts`, `trainSound.ts` | A finished trip doesn't move: silent |
| `overlay.ts:356` | Frames go on up to an hour more after a night's last train, which a late last train needs |
| `sim/src/bin/edit_fuzz.rs:522` | Compares two lists that both change |

## What a player sees
A late train carries on through the change of hour. It can still be clicked and followed, and its panel stays open. No new text.

## Edit time and derived state
- No new pass and no whole-save work. The extra rows are the trips that ended in the 20 minutes before the hour: at most about a third of an hour's departures per line, and a smaller share of the list the longer the trips [I].
- An edit still works out only the lines it moved. Joining all lines' rows grows by the same share. On the Asia save a send's trips and places took 8 to 12 ms and its boarding hour 15 to 36 ms (`notes/T-4456.md`).
- **Step 1, before the rest:** build changes 1 to 3 and run `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`, against master in the same run. If either verdict is worse than master, start the list 20 minutes early only for lines the guard can hold. Buses, boats and cable cars are never held (`lineCars` below 1). Count again, and stop and report if it is still worse.
- Derived state: none. The limit is one number in two languages, compared at start.

## Tests
- Extend `t7409_each_trip_names_its_next` (`service/handover_tests.rs`, already under "Trains on a running line"); no new track test. Every trip of hour 6 that ended in the 20 minutes before 07:00 is in hour 7's list. It fails on master.
- **Neighbor that must stay the same**, in that test: a trip that ended more than 20 minutes before 07:00 is not in the list.
- Two tests compare the hour's list with a plain one-hour window and need the new window as setup: `wasm/tests/blueprint_tests.rs:625` and `boarding/tests.rs:1991`. Expected results stay. Any other changed result: stop and report.
- One game run, the 6-platform scene in `notes/T-8188.md`, master and tree: from 1 minute before to 5 minutes after an hour change with a late train, count the seconds each train in service isn't drawn. Master: 2 to 4 minutes for the late one. Tree: 0. If no train is late at the change in 2 runs, stop and report the shape needed.
- Done: `agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`. Budget row: edit speed.

## Docs
- `docs/ui-map.md` "Never through the train ahead": the 20 minutes is also how far back an hour's list reaches.
- `docs/architecture.md` "Time on the GPU": the next hour's list includes trips that ended up to 20 minutes before it.
- `docs/track-and-service.md` "Trains on a running line": old patterns are dropped after an hour and 20 minutes plus the longest trip and two headways.
- Wiki: a search found no page that states this.

## Changelog
Area track, a fix: "fixed late trains disappearing when the hour changes"

## Size
Sonnet: the window, the files and the expected results are settled here. About 30 to 40 minutes, a guess, nearly all of it Rust tests, the WASM build, the two edit counts and the game run. Start after T-8188 lands; not beside another builder in `trainGuard.ts`.

## Production files
trainworld/sim/src/track/params.rs#LATE_MAX_S, trainworld/sim/src/track/service.rs#hour_window, trainworld/sim/src/track/service/eras.rs#prune_eras, trainworld/sim/src/track/wasm/trip_memo.rs#hour_with_versions, trainworld/sim/src/track/wasm/service.rs#*, trainworld/sim/src/track/wasm/boarding.rs#boarding_hour_whole, trainworld/app/src/map/profiles.ts#LATE_MAX_S, trainworld/app/src/map/trainGuard.ts#*, trainworld/app/src/workers/clockPanic.ts#*, trainworld/app/src/ui/inspector/TrainInspector.tsx#OnBoard

## Verdict
VERDICT: simplest
derived state: none
visible: as asked
goals: none further away (the task has no goal tag)
