# T-4242 plan: weekend riders follow weekend trains, behind a setting

Written 2027-01-01 against master 9ece37a6b. Design and older counts: `T-4242-design.md`, `T-4242-measured.md` (this plan replaces
the design's ten period slots). Anita decided on 01-01 that it is a setting; it is **off by default**. Paths are from `trainworld/`.
Third version, 01-01: the gaps of `T-4242-check.md` and `T-4242-check2.md` are worked in. Anita said yes to the setting and to the line for games that are too big.
No goal in GOALS.md becomes less true: with it off nothing changes, and Performance 2 is judged with it off.

## Pick
**The setting calculates the whole weekend again (option c), and nothing changes for players who leave it off.**
- Option b (only the cities a changed line touches) saves little where it matters. One line off in all five parts: in New York it still
  recalculates 82% of a full calculation, the same as c, since everything is one city, and on the big save 93% against 110%, since its busiest
  line crosses 9 zones and the trips between cities. Only the typical save gains: 11% against 61%.
- b also gives a half answer: a line at 50% on weekends would lose no riders, and a player who ticked this box expects it to.
- b for everyone with c behind the box would be two rules for one thing.

## Simplest model and invariant
- **A weekend day's figures come from one network: its own trains, crowded by its own riders.** With the setting off, or until the weekend
  is calculated, they are the weekday's times the day's factor, as now.
- **It runs for every line, also where weekend trains equal the weekday's.** Skipping those would make a crowded group jump the moment its first line
  went from 100% to 99%: on the big save weekend mornings gain 25% riders with the same trains, since today's rule keeps riders away from trains that
  are only full on weekdays.
- **The weekend is a second set of populations beside the weekday's**, sharing everything read from the packs, set on the same stations
  and lines with only trains an hour and hours of service replaced. Solved one period at a time after the whole weekday solve has ended,
  each period sent and forgotten, the set freed at the end or when a newer network comes.
- Results are in weekday units, so the page's existing day factors (`dayResult`) turn them into Saturday and Sunday. No `_day` query changes.
- Why nothing simpler works: solving on the weekday's populations would throw away the state that map questions and the next edit's local
  solve read; separate workers would hold every pack twice; scaling riders by the train ratio has no answer for a line with no weekday trains.
- Track-rule rows added or removed: none. It changes demand rule M48 only.

**The lies, said in the docs:** Saturday and Sunday share one calculation, crowded at the mean of their riders. Map questions (a station's
catchment, selections, the trip explorer, corridors) keep the weekday's routes on weekend days. Uneven departures (`gaps`) are the weekday's.
After a city edit, and after a game loads, weekends are the old rule until the quiet refresh 2 minutes later (a load shows the saved weekend figures
until its own trips are calculated).

## Measured (headless Node, this build's WASM, array bytes; `artifacts/trainworld/scratch/t4242b`)
One process holding every worker's share, so "workers" is the pool's total; in the browser three workers divide it, and the market and packs held
twice add to it (landing 3's `perf_bench` run is the check). One line = the busiest, off in all five parts on weekends.

| | typical | New York | big (full detail) | phone (typical, less detail) |
|---|---|---|---|---|
| Workers now: stays / peak | 264 / 278 MB | 272 / 323 MB | 555 / 920 MB with one period solved (72 MB more each) | 218 / 232 MB |
| Weekend set-up (c) | 37 MB | 35 MB | 143 MB | 20 MB |
| One weekend period | 6.5 MB | 12 MB | 62 MB | 5 MB |
| **Added while it runs (c)** | **43 MB** | **47 MB** | **206 MB** | **24 MB** |
| Added after it ends | 0 | 0 | 0 | 0 |
| If all five periods were kept | 68 MB | 94 MB | about 450 MB (worked out) | 43 MB |
| (b), one line, while it runs | 14 MB | 44 MB | 111 MB (less detail) | 9 MB |
| Page, five more results | 1.4 MB | 3.3 MB | 12 MB | 1.4 MB |
| Outing samples if not shared (landing 1) | 58 MB more | 17 MB for New York's zone alone | 79 MB more | |
| Work, (c), of a full calculation | 61% | 82% | 110% (morning only, less detail, all lines at 50%) | |
| Work, (b), one line | 11% | 82% | 93% (morning only, less detail) | |

WASM memory never shrinks, so the browser keeps what the peak grew it to. Every line having different weekends costs c the same as one line.

**On against off, weekend days (mean of Saturday and Sunday), same trains on weekdays.** All three saves run every line at 100% on weekends,
so the 100% row is what ticking the box does to them as they are.

| Weekend trains | typical: riders / fares | New York, morning and midday: riders / fares | typical: profit a day over the week, off -> on (100% = 1,595M) |
|---|---|---|---|
| 10% | -64% / -67% | -79% / -77% | +10% -> -13% |
| 50% | -12.8% / -13.9% | -19.3% / -18.6% | +5.6% -> +0.9% |
| 200% | +7.8% / +8.7% | +10.4% / +11.0% | -11% -> -8% |
| busiest line off | -18% / -25% | -0.3% / +0.1% (all five parts) | |
| **100%, as they are** | +0.6% / +0.8% | +0.1% / +0.2% | +0.3% |

- **Big save as it is (every line at 100%), 6:00 to 20:00, less detail: weekend riders +6.4%, fares +9.7%, profit about +4% over the week**
  (from its own ledger, 3,720M a day; evening and night not counted, which would bring the share down a little). By part of the day, riders and fares:
  morning +25% and +44%, midday 0% and -1%, afternoon +13% and +17%. Its weekday rush trains turn riders away, and today's rule keeps those riders
  away on weekends too, with a third of the crowd. At 50% weekend trains its mornings still have 11% fewer riders than today and 1.5% more fares.
- **The most a player gains by ticking it** is about 4% of profit, on a very crowded network, with nothing else changed. On the typical save it is 0.3% as
  it is, and 3% at double weekend trains, which still earns less than 100% does. The bigger gain is today's, with it off: cutting
  weekend trains to 10% costs no riders and adds 10% to profit.
- Profit uses the typical save's own ledger (fares 2,610M on a weekday, 1,910M on a weekend day, running cost 626M, upkeep 189M), running cost taken in
  proportion to trains and upkeep as fixed. The New York save has no ledger.

## What changed since the design
- Five periods everywhere, and the network and fares each pass as one struct (T-8034, T-8411): a second network is one call, no new arguments.
- `IntercityApi::beside` exists (T-1735), so the market already has the second set. The city and outing populations don't.
- Loads messages already carry a `tag`, so split workers can swap weekend loads without a new message kind.
- The demand cache stores the finished views of each day, so weekend figures are kept over a reload with no format change.
- Points are the forecast weekday's alone (T-3465), so leaderboards can't move. Station upkeep follows riders (T-7996), so it moves a little.
- Weekend longer trips are 1.40 and 1.30 times a weekday's (T-8341); touristy and holiday leans are in `dayResult`, unchanged.
- Nothing is written to the save, so there is no overlap with T-8720 beyond `en.json`.

## Landings (each its own task; 1 and 2 can run side by side)
**1. City and outing populations can be set beside (Rust, no figure moves).**
- `demand/everyday.rs`: the fields filled at opening and never changed after move into one shared struct (new `EverydayPack`, in an `Arc`).
  It is 58 MB on the typical save, more than the weekend itself. The ones that change with the network stay: `shown`, `engine`, `edge_pair`, `pairs`, `sz_part`, `per`, `at`.
- `demand/api.rs`: new `DemandApi::twin`, and `EverydayApi::twin(&DemandApi)`. The commutes' small per-zone arrays are copied.
- Not `beside` for the outings: that name already opens one from a pack.
- Test, in `everyday/tests.rs` from its own pack helpers: a twin set on other trains matches a freshly opened one to the bit, and the original's
  loads don't move. `demand/mem.rs` counts the twin's own bytes: under the set-up bytes of its original in the same run.

**2. The snapshot carries weekend trains (track Rust and clock worker; nothing turns it on).**
- `Service::demand_tph` takes the kind of day. New `Lattice::weekend`: the weekend pattern as a plain one, which `span::line_span` reads as it is.
- New `TrackApi::line_rest(id)`: empty where the line runs its weekday trains on weekends, else five rates and then the span in `line_span`'s own
  layout, cached by `span_key` beside `spans`.
- `buildSnapshot` always puts it on `SnapshotLine.rest`. **`serviceFromSnapshot(s, weekend = false)` takes the flag as a parameter**: false leaves `rest`
  out, so the network and its keys are today's to the byte; true passes it on with a mark that weekends are wanted. No caller passes true
  yet, and the setting doesn't exist yet, so this landing needs nothing from landing 1 or 3.
- **Lines whose way back has other stops (`backRun`)**: their span is the way out's stops, then the way back's. `buildSnapshot` cuts the weekend span
  with the same `slicePer` as the weekday's, the second part going on `backRun`. `packService` turns such a line into two one-way lines, so
  its weekend spans go through the same `oneWaySpan`, and both halves get the line's weekend rates.
- `packService` returns the weekend's rates and spans beside the network, in the order and lengths of its own `tph` and `span`; the `solve`
  message gets an optional `weekend` for them, never inside `DemandNetwork`: a period's key (`periodSigs`) then can't see them.
- Weekend trains do sit in the service's key. A weekend-only edit solves again with all five weekday periods kept, then the weekend.
- Tests: in `hours_tests.rs` with its `five_rows` helper, a period with trains only on weekends has a rate and a span there, and a line at 100% gives
  nothing. In `demandKept.test.ts`, which already builds services from snapshots: with the flag off the packed network is the same with and without
  `rest`; with it on, an ordinary line and a `backRun` line have weekend arrays as long as the weekday's.

**3. The weekend stage and the page's days (the setting exists, no control yet).**
- `ui.ts`: `DisplaySettings.weekendTrips`, false, and `weekendTrips()` beside `coarseDemand()`: the setting, and never on a `mobileDevice()` (which covers
  `tabLimited()`). The three callers of `serviceFromSnapshot` in the app pass it.
- New `demandWorkerRest.ts`: `solveRest(r)`. For each cluster: twins, `setUpPops` on the weekend network (the job's with the two arrays replaced, cut by
  the same `splitClusters`), then per period free flow, the crowding rounds and the hold, as `step` does, with each population's loads times its rail
  riders' mean weekend factor before they are added. Then `figures`, as a whole solve's. The twins are freed in a `finally`. It never writes `state`, `trail`, `held`, `cities` or `roundsHeld`, so map questions are answered meanwhile, and it counts no work units.
- **It doesn't run** without `job.weekend`, in the aux worker, for one zone's rough solve (`job.only`), or where a city edit ended at its
  local result (`r.endHere`).
- **Only the page ends the stage, and always in every solving worker at once.** A worker never leaves by itself: one that did would leave the workers waiting
  for its loads in `partners()` for ever, `done` never sent. Two things end it, read by one test `restStops(version)` in every loop and wait of the
  stage: a newer solve (`state.pending`), or the new message `endRest` with this version (`state.restEndGo`, which wakes the worker, and which a
  worker that hasn't reached the stage yet finds set). `partners()` gets its stop test as an argument, so the weekday's waits are as now.
  A worker that dies ends it too: the solve is sent again to all.
  - The one sender now is `relevel` (`demandLodState.ts`): a zone in the solve that opens again at another level waits while its worker is busy
    (`reopenLater`), minutes on a big save. It calls new `endRest()`, which posts to all solving workers and sets the solve's `weekend` to false, so
    parts still on their way are dropped and the weekend counts as owed again. `dispatch` doesn't ask for a weekend while a zone is opening again.
- **`done` is sent after the weekend, not before**: `run` calls `solveRest(r)` and then `finishJob(r)`, also when an edit stopped the stage. Chosen over a second
  `restDone` message because it needs no new state. Everything that reads `done` then means "this worker is idle": its memory includes the weekend's
  peak, so `overNeed` doesn't take that for waste and restart it; `solving()` and `quietIn()` hold `memCheck` back; and `solveDone`'s re-deal comes after
  `publishRest`. Edits don't wait for it: `flush` and `dispatch` never look at `done`.
  One thing would come late: views whose answer went out of date ask again at `done` (`staleDone`). So `publish` also calls `staleDone()` at the
  weekday's final when the solve has a weekend.
- New message kind `rest`: `result`'s payload for one period. Parts of split workers are added by the same `addParts`. One with a hole in its figures drops the
  weekend (the old rule stays) and never refuses the solve, whose weekday is already shown.
- `SolveGot.rest` holds five results. When all are in, `publishRest` makes the days again from the settled weekday and `rest`, and settles both.
- **`settled` keeps `rest`, and `refreshDays` passes it on**, so a holiday coming near doesn't put the weekend back to the old rule.
- `demandSums.ts`: new `dayResults(input, day)` is the one place that picks the weekend's or the weekday's result. Saturday and Sunday: `dayResult`
  of `rest`. The average: new `blendDays`, (5 weekday + Saturday + Sunday) / 7. Holidays away and rush days stay the weekday's.
- **Kept over a reload by `writeCache`** (not `cacheSolved`, which only ends a load's card). The weekday's final is written as now, so leaving the page
  during the stage loses nothing, and `publishRest` writes again. `writeFinal` skips a network it has already kept, so it gets `cachedRest`, read as
  `cachedModes` is: skip only if `cachedRest` or these days have no weekend. The load's own weekday final then can't overwrite kept weekend figures.
  `dropEarly` and `applyCache` set it to false, with `cachedModes`.
- **Left as it is: the weekend between a load's final and its quiet refresh.** For those 2 minutes and the stage, a Saturday or Sunday is fed and paid by the old rule,
  though the kept file had the right weekend for the same network. Keeping it takes more than a line or two: the file doesn't say whether its days had a weekend, so that is a new
  field; `publish` would take three days from the kept result and give them this solve's version, which `writeFinal` and every question check; and
  `refreshDays` would have no `rest` to make them from. Weekdays and leaderboards are not touched. If players notice, the cheap step is no 2-minute
  wait in `refreshSoon` when only the weekend is owed, which leaves only the stage.
- **Room: `weekendRoom()` in `demandClientMemory.ts`**, asked by `dispatch` each time; the message gets `weekend` only on true.
  - null until this page has solved the whole network once (`solvedHeld()`): before that the workers haven't grown yet, and any answer would be a guess. So a
    load never asks for the weekend itself; `refreshOwed()` also counts "wanted, not asked for, and there is room", and the quiet refresh does it.
  - false once `ranOut`, so a worker that ran out of memory in the stage is solved again without it, once, never in a loop.
  - else `memHeld()` (the workers **and the rest of the page**) plus a quarter of the solving workers' WASM against 0.85 of `memBudget()`, the line the
    Cores row turns red at, as one shared constant. Measured growth is 10-22%. The quarter is left out once the memory already holds a weekend;
    otherwise a game near the line would switch back and forth. That is one number, `restHad`: the version of the last solve whose weekend came in
    (`publishRest`), counted only if newer than `versionBeforeGame`, so another game in the same tab starts without it, and set to -1 by `spawn`, so a
    restarted or added worker does too.
  - Worked out, not measured: on a computer with 8 GB or more the limit is 6.8 GB. The typical and the big save fit, a 7,000-station one may not.
- Tests: `purposeRows.test.ts`: no `rest` gives today's views to the bit, and `rest` equal to the weekday gives today's Saturday and Sunday to the
  bit. `demandKept.test.ts`: an edit during the stage frees the twins and is solved as now; memory isn't checked before `done`; `refreshDays` keeps the
  weekend; the second write isn't skipped and a later weekday final doesn't replace it; after `ranOut` no weekend is asked for;
  a new game and a restarted worker each bring the quarter back. The whole file
  passes once with the setting on.
- Test for the hang, in two halves. `demandKept.test.ts`: with two solving workers, a zone opening again during the stage sends `endRest` to both, parts that come
  later are dropped, and the weekend is owed. `demandWorkerQuery.test.ts`, which runs worker code: a wait in `partners()` for loads that never come
  returns on `endRest`, and returns at once when `endRest` came first.
- Stop rule: with the setting off, `figure-net` and `edit-work.mjs --saves typical` equal master in the same run. If not, stop.

**4. The control, docs and wiki.**
- `SettingsTab.tsx`: new `WeekendCheck` under `CoarseDemandCheck` in Settings > Performance, a copy of that control. Not in the start menu, and **not there on a
  phone or tablet** (`mobileDevice()`).
- Under it a muted line when `weekendRoom()` is false, ticked or not. Nothing while it is null. Read again every 2 seconds, as the Cores row is.
- `demandClient.ts`: a change submits the last network again, as the border table's effect does. Turning it off needs no solve of weekday periods.
- Docs: M48, demand-runtime.md "Kinds of day", SPEC.md's weekend line, ui-panels.md Settings; wiki `weekends-and-holidays.md` "Trains" and `scheduling.md`.

## The setting
- **On this computer, not in the save** (`display`, like "Calculate intercity trips" and "Calculate trips in less detail", which also move
  money): what it costs is this device's memory and time. Off by default. Phones and tablets don't have it in this first version.
- Strings (new, for Anita to read once built):
  - `settingsTab.weekendTrips`: "Calculate weekend trips separately"
  - `settingsTab.weekendTripsTip`: "Weekend riders change with each line's weekend trains. Uses more memory"
  - `settingsTab.weekendTripsNoRoom`: "Not enough memory to calculate weekend trips in this game"
- Changelog, one item: "weekend riders can follow each line's weekend trains (off by default, in Settings > Performance)"

## What the player will see
Off: nothing changes, and no old save moves. On: after trips are calculated, the weekday shows first and weekend riders, fares and crowding
follow once the weekend is calculated. A line with fewer weekend trains loses weekend riders, one with more gains some, and one that only runs on
weekends gets riders. After a game loads, weekends catch up about 2 minutes later. Building isn't slowed: an edit stops the weekend calculation. Ticking the box also moves a
crowded game at once, with no timetable changed: weekend riders who stayed away from trains that are full only on weekdays come back (settled 01-01:
that is fine). 20 of 40 held
saves (6 games) have a line with different weekend trains.

## Edit time
With the setting off, an edit of weekend trains sends one more snapshot in the background, as an edit of weekday trains does (about 0.26 s of work on the big save, no solve; accepted 01-02), and no other edit gains anything. On: `line_rest` returns at once for lines without their own weekend and is cached for the rest;
the stage runs only after a whole solve and stops between two populations, where solves already stop. A new edit is sent without waiting for `done`.

## Derived state
`SolveGot.rest`, its copy in `settled`, and the twins. All belong to one solve: replaced with it, freed with it, never patched. `cachedRest` says what the
kept file holds and is set where `cachedHash` is. `restHad` and `restEndGo` are solve versions, so an older one never counts.

## Readers (grep of app/src, sim/src, checks, tools)
- `demand_tph`: wasm/schedule.rs:384 (owner of the export), hours_tests.rs:93, :111. Export read by clockDemand.ts:558, frontier.rs:284, edit_fuzz.rs:543, daily.rs:563.
- `line_span` export: clockDemand.ts:494; tests only otherwise. `span::line_span`: wasm/service.rs:63.
- `dayResult`: demandSums.ts:815 only. `dayViews`: demandSums.worker.ts:15, demandClientPublish.ts:251, marketWindow.test.ts:52, purposeRows.test.ts:28.
- `daysOf`: demandClientPublish.ts:293 (`refreshDays`), :371 (the final, no `rest` yet) and the new `publishRest`; `rest` is optional, and the estimates and local results
  at :334, :485, :524, :676, :722, :788, :796 and demandAside.ts:339, :343, :376 don't pass it.
- `settled`: demandClientPublish.ts:100, :104, :144, :287, demandClient.ts:311. `writeCache`: demandClientPublish.ts:410, :573 (local results only), demandKept.test.ts.
- `done`: demandClientSolve.ts:562. What it drives: `doneBy` (demandClientMemory.ts:430, demandClientPublish.ts:159), `solveDone`, `staleDone`, `respawn`, `memSoon`.
- `partners`: demandWorkerSolve.ts:109, :230 (both the weekday's) and the new stage. `relevel`: demandLodState.ts.
- `memHeld`: demandClientMemory.ts:412, :498. `ranOut`: demandAside.ts:130, :134, demandClientMemory.ts:192, :341. `refreshOwed`: demandClientPublish.ts, `solveDone`, `refreshSoon`, `refreshNow`.
- `serviceFromSnapshot`: demandClient.ts:624, demandClientCache.ts:427, :449 (these three pass the setting from landing 3); checks/figure-net.mjs:74,
  cityBubbles.test.ts:683, demandKept.test.ts:1138 keep the default.
- `packService`: demandClientSolve.ts (`dispatch` takes `weekend`, `roughSoon` and `endWork` don't), demandAside.ts, demandClientCache.ts, checks/figure-net.mjs.
- `demandByDay` weekend readers take whatever view is there: clockFeeds.ts:33 (the clock's riders), money.ts:147, :160, editNote.ts:192, points.ts:117 (weekday only).
- `settledDemand` (stars, goals, achievements) reads the average day, so with the setting on weekend trains count there, as less detail does.

## Deletes
Nothing old stays beside the new: the weekday rule is the fallback and is still what every holiday uses. The design note's ten slots are dropped.

## Production files
- trainworld/sim/src/demand/everyday.rs#EverydayApi#EverydayPack(new)#twin(new)#beside#mem_into
- trainworld/sim/src/demand/api.rs#DemandApi#twin(new)
- trainworld/sim/src/track/service/lattice.rs#demand_tph#weekend(new)
- trainworld/sim/src/track/wasm/schedule.rs#line_demand_tph
- trainworld/sim/src/track/wasm/service.rs#line_rest(new)
- trainworld/sim/src/track/wasm.rs#TrackApi
- trainworld/app/src/workers/clockDemand.ts#buildSnapshot
- trainworld/app/src/workers/protocolDemand.ts#SnapshotLine
- trainworld/app/src/workers/demandClientCores.ts#Service#serviceFromSnapshot
- trainworld/app/src/workers/demandPack.ts#packService
- trainworld/app/src/workers/demandCache.ts#canonical
- trainworld/app/src/workers/demandProtocol.ts#ToDemand#FromDemand
- trainworld/app/src/workers/demandWorkerRest.ts#*(new file)
- trainworld/app/src/workers/demandWorkerSolve.ts#run#partners
- trainworld/app/src/workers/demandWorkerState.ts#state#restStops(new)
- trainworld/app/src/workers/demand.worker.ts#endRest(new message)
- trainworld/app/src/workers/demandLodState.ts#relevel
- trainworld/app/src/workers/demandWorkerTools.ts#sumAll#jobTools
- trainworld/app/src/workers/solveGot.ts#SolveGot
- trainworld/app/src/workers/demandClientSolve.ts#dispatch#receive
- trainworld/app/src/workers/demandClientPublish.ts#daysOf#settle#refreshDays#publish#publishRest(new)#endRest(new)#refreshOwed#refreshNow
- trainworld/app/src/workers/demandClientCache.ts#writeFinal#applyCache#dropEarly#cachedRest(new)
- trainworld/app/src/workers/demandClientMemory.ts#weekendRoom(new)#restHad(new)#spawn
- trainworld/app/src/workers/demandSums.ts#DayInput#dayViews#dayResults(new)#blendDays(new)
- trainworld/app/src/workers/demandClient.ts#constructor
- trainworld/app/src/game/ui.ts#DisplaySettings#weekendTrips(new)
- trainworld/app/src/ui/SettingsTab.tsx#WeekendCheck(new)#SettingsTab#CoresRow

## Done command and checks
- Landings 1 and 2: `agent_cargo.py test --full`; 2 also the typecheck and `demandKept.test.ts` (`npm run test:ts`). New Rust tests cite `docs/demand-runtime.md` "Kinds of day" in
  their doc comment.
- 3 and 4: typecheck, the two test files, and one game run with `checks/play.mjs` on New York (`artifacts/trainworld/saves/T-007-real-nyc.save`). In 3 the run sets the
  setting itself, in 4 by the box: one busy line to 10% on weekends, its Saturday riders fall and its weekday riders don't. 4 adds a screenshot of Settings.
- 3 adds one memory run on the typical save, setting on against off, judged on worker memory. A builder can't start `perf_bench.mjs` by itself, only as
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run ..."`.
- The fixture is that save and `five_rows`; if the game run doesn't show it in 2 tries, stop and report.

## The four landings, to file
Minutes from landings of this kind (T-7916 376, T-3744 276, T-8034 265, T-8411 270, T-8341 225). The third is over the 150 a task should take: split,
its first half would show nothing that can be checked.

**1. City and outing populations can be solved on a second set of trains** (Opus, about 150 min; can start now)
- Context: First of T-4242's four landings, Rust only, no figure moves. What an opened zone reads from its pack moves into one shared struct, so a
  second set costs 37 MB on the typical save, not 95. Plan: notes/T-4242-plan.md, landing 1.
- Goal: A second set of a zone's populations gives the same riders as a freshly opened one and leaves the first untouched.

**2. Demand can be told each line's weekend trains** (Sonnet, about 110 min; can start now, beside 1)
- Context: Second of T-4242's four landings. The network sent to demand carries weekend trains and hours, also for lines whose way back has other stops. A
  parameter, off everywhere, decides whether they are read. Plan: notes/T-4242-plan.md, landing 2.
- Goal: Weekend trains an hour and hours of service reach the demand workers' message, and with the parameter off nothing sent changes.

**3. Weekend riders are calculated on weekend trains** (Opus, about 280 min; after 1 and 2)
- Context: Third of T-4242's four landings. A weekend stage after the weekday's, the page's Saturday, Sunday and average from it, kept over a reload,
  skipped where memory is short. The setting exists, off, with no control. Ends with a memory run under bench_hold. Plan: notes/T-4242-plan.md, landing 3.
- Goal: With the setting on, a line cut to 10% on weekends loses weekend riders and keeps its weekday ones; off, every figure is today's.

**4. Settings has "Calculate weekend trips separately"** (Sonnet, about 70 min; after 3)
- Context: Last of T-4242's four landings. The box in Settings > Performance, not on phones, a line under it when the game is too big, the docs, the wiki and one
  changelog item. Three new strings for Anita. Plan: notes/T-4242-plan.md, landing 4.
- Goal: Players can have weekend riders follow weekend trains, and are told when their game is too big for it.

VERDICT: simplest

## Decided 01-01 (orchestrator)
Landing 3 takes the cheaper step: when only the weekend is owed, the quiet refresh skips its 2-minute wait.
