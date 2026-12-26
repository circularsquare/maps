# T-7893 plan: a running train keeps its riders over midnight

**Rule, changed after the game run (the orchestrator's call, 2026-12-26). It replaces "the local day it left" wherever this plan says it.** A trip belongs to the kind of day whose timetable has its departure. The first night trains leave some minutes before midnight and already run the next day's timetable. The service says the day when it makes the trip (`Trip::day`), and the loads, `line_alight` and `trip_account` all ask `Boarding::trip_kind` with it. A platform's crowd is still that of the hour on the map.

Worth doing as one landing. The full fix is light, because it builds no second day's account. The extra tests in the panel, the hover and the map's trains go in the same change.

Written by reading only, against master 5fa9a4fad (T-7753 is in: 8b2fe4116). T-7864 (0ceb3fcca) has landed since: in the files below it changes only other lines of `clockQueries.ts` and `protocolEdits.ts`. The diagnosis (notes/T-7893-diagnosis.md) holds against the code, with one correction: `ensure_where` needs no change. The clock worker already works out every kind of day's account after an edit and then sends the hours again.

## 1. The model

**Invariant: a trip's loads, boardings and shares are those of the local day it left. A platform's crowd is that of the hour on the map.**

One function gives a trip's day: `Boarding::trip_kind`, which is `kind_at` at the trip's departure in the line's local time. The loads, the panel's boardings and shares, and `trip_account` all call it.

**How it fits T-7753.** That task gave loads, boardings and shares one day, the hour's. This task keeps them on one day and changes which: the day the train left. The hour's day stops being a rule for trains. For a train that doesn't cross midnight, or crosses between two days of the same kind, both give the same figures.

**Second invariant: a trip with a load of its own shows it, in the panel, on hover and on the map. Nothing else decides.** Today each of the three has its own extra test:
- the panel wants trains per hour now, and fitting figures for the demand day picked;
- the hover wants a demand view for that day;
- the map wants both of the panel's (`lineNumbers` in map/demandLayers.ts, read by the train shader through `u_fill`). At night it draws a train of a line without night service solid, and with no figures for the picked day it stripes it.

**The fault in the panel.** `OnBoard` also hides the riders when the line has no trains per hour in the period now (`trains <= 0`), so any line without night service shows "Calculating trips" after midnight every night. `tph`, `trains` and `loads` are read by nothing else there. The trip's own load already says whether there are figures.

Why nothing simpler works: looking a missed trip up in the day before, only when today's lookup fails, still shows the wrong day's load where both days have a train at that time.

Track-rule rows: 0 added, 0 removed.

## 2. When the other day's account is built, and the cost

- **Never by this change.** After an edit, `ensure_hours_some` makes the hours' kinds of day first, as now. `stepBoarding` (workers/clockDemand.ts) then goes on through the other kinds and sends both hours again after its last step. At an ordinary midnight the day before's account is already there.
- **Between those two moments** the other day's account can be out of date for the edited line. Use it only if its `base` (the service it was made for) equals that of the line's account for the hour's day, which has just been brought up to date. Otherwise the trip has no load yet, and its train is striped until the steps end. This happens only after an edit to that line, while the hour holds a train from a day of another kind.
- **Every hour sent**: one day comparison per trip, in the loop that already counts the trips. A kind of day is looked up there only for a trip that left on **another** local day than the one the hour starts on. That can be a later day: where a line's local time is off by a half hour, an hour starting at 23:30 holds trips that leave at 00:15.
- **Hours after such a midnight**: a line with those trains has its share of the hour worked out once more when the other day's account is made again. Other lines keep theirs.
- **Big save** (336 lines): no more accounts, and nothing extra on ordinary hours or edits beyond the comparison. Not measured.

## 3. Changes

Sim (`trainworld/sim/src/track/`):
- `boarding.rs`: new `trip_kind(line, departure, shift)`. `trip_account` and `line_alight` use it. `line_alight` takes the train's departure instead of the hour's start.
- `boarding/hour.rs#fill_trip_loads`: the day comes from `trip_kind` with the trip's `draw`, the time it is looked up by. Where that differs from the hour's kind of day, apply the `base` test above; if it fails, the trip has no load.
- `boarding/hour.rs#hour_blocks`: in the loop that counts trips, for each trip of another kind of day than the hour's, mix the number of that day's account (0 for none) into its line's key. `share_keys` takes those and adds them to its own. Without this, a kept hour would go on showing old loads after the account is made again.
- `wasm/boarding.rs#line_alight`: the argument's name and comment.

App (`trainworld/app/src/`):
- `workers/protocolEdits.ts`, `workers/clockQueries.ts`: `lineAlight` sends the train's departure.
- `ui/inspector/TrainInspector.tsx`:
  - `TrainInspector` keys `OnBoard` by the line and the local day of **the departure**. The lists then no longer go blank at midnight, and Random rider keeps its rider. Still read `tripHour`, so a paused panel is drawn again when the hour's loads arrive.
  - `OnBoard` asks with the departure. The guard becomes: no load of its own. `OneRider` alone still needs the demand view (its purposes), so only it waits for one. `tph`, `trains`, `loads` and the `figuresFit` test go. An edit that changes a line's stops is still covered: the account needs riders that fit the stops, so the trip has no load until then.
- `map/networkTips.ts#trainTip`: drop the early "no demand view" answer. The estimate mark reads the view only if there is one.
- `map/rendererShaders.ts#TRAIN_VS`: take the gauge from the trip's own load (`a_load.x`) and its stretch alone, without asking `v_fill` first. `a_load.x` is already -1 for a trip with no load. The `else` branch stays: `v_fill` then only says striped or solid for a train without a load. Correct the comment above it.
- `map/demandLayers.ts`: `hasTrains` goes from `LineNums`, `lineNumbers`, `sameFill` and `fillRow`. Without it, a train with no load yet on a line without night service is striped, as its panel says "Calculating trips".

The map part is light: one condition fewer in the shader, no new texture, attribute or upload, and nothing more per frame on the page.

Leave alone: `line_platforms`, `line_hour`, `pulses`, `today`, `past_day`, `line_periods` (they are about the hour or day now), `Service::trips`, `RunAccount::find`, `ensure_where`.

## 4. Readers

```
fill_trip_loads  boarding/hour.rs:293 (def); :289 hour_whole; :357 hour_blocks
trip_loads       boarding.rs:1128 (def); boarding/hour.rs:309
share_keys       boarding/hour.rs:120 (def); :338 hour_blocks
share_key        boarding/hour.rs:88 (def); :121 share_keys
line_alight      boarding.rs:897 (def); wasm/boarding.rs:66; workers/clockQueries.ts:69; workers/protocolEdits.ts:633;
                 ui/inspector/TrainInspector.tsx:95; tests boarding/tests.rs:378, :385
trip_account     boarding.rs:1465 (def); boarding/tests.rs only
a trip's load    game/boarding.ts:337, :342 trainStands; map/networkTips.ts:102; map/rendererTrains.ts:365;
(tripLoad, offs) map/stationLife.ts:255-256; ui/inspector/TrainInspector.tsx:94, :121; ui/inspector/TrainStops.tsx:53;
                 map/rendererShaders.ts:1713-1735 (a_load)
hasTrains        map/demandLayers.ts:71, :86, :140, :329 (the one in game/today.ts:230 is another function; leave it)
u_fill           map/rendererShaders.ts:1506, :1707; bound at map/rendererDraw.ts:1082
```
All readers of a trip's load already handle one with none.

`map/stationLife.ts` works out who gets off from the load and the platform's boardings. For a train from the day before, the platform is still today's, so the number of faces can be a little off at those stops until its trip ends. Accepted.

Docs: track-and-service.md:3081 says each hour's trains and platforms read their own day's riders. Change it to: a train reads the day it left, a platform the hour's. ui-map.md "No figures yet" (:898): a train is striped while its trip has no load.

## 5. Deletes

- `tph`, `trains`, `loads`, the `figuresFit` and `trains <= 0` tests, and the `figuresFit` import (ui/inspector/TrainInspector.tsx)
- `hasTrains` in `LineNums` (map/demandLayers.ts), the shader's `v_fill >= 0.0` test, and the hover's "no demand view" answer
- the hour's-day lookup for trips in `fill_trip_loads`, `line_alight` and the `OnBoard` key

## 6. What the player will see

- A train still running after midnight keeps its riders in its panel, on hover and in its colour on the map, where it said "Calculating trips" or showed the new day's figure.
- The same every night for a line with no night service. On the map its trains were solid from midnight; they keep their gauge.
- A train's riders show in all three places even while the day picked for the demand views has no figures for its line.

No string changes. Changelog, one raw item: `--area demand --fix` (the closest area: riders), "fixed trains still running after midnight not showing their riders".

Not asked for: none.

## 7. Edit time and derived state

Edit time: no more work per edit than section 2 says. Nothing per hover or preview.

Derived state: none new. The kept hours gain one more input in their key.

## 8. Production files

- `trainworld/sim/src/track/boarding.rs#trip_kind#trip_account#line_alight`
- `trainworld/sim/src/track/boarding/hour.rs#fill_trip_loads#hour_blocks#share_keys`
- `trainworld/sim/src/track/wasm/boarding.rs#line_alight`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/app/src/ui/inspector/TrainInspector.tsx#TrainInspector#OnBoard`
- `trainworld/app/src/map/networkTips.ts#trainTip`
- `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`
- `trainworld/app/src/map/demandLayers.ts#LineNums#lineNumbers#sameFill#buildLayers`
- `trainworld/sim/src/track/boarding/tests.rs#a_weekend_hour_reads_the_weekend_account#an_hours_loads_wait_only_for_its_kind_of_day#t6855_an_open_line_carries_riders_through_a_carry_on_end_only`
- `trainworld/sim/src/track/wasm/trip_memo.rs#kept_boarding_hours_are_the_whole_walks_through_edits`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-map.md`

## 9. Tests and done

`trip_kind` is new. Extend existing tests only:

1. `a_weekend_hour_reads_the_weekend_account`: give the line its own weekend (as `kinds_of_day_running_the_same_trains_hold_them_once` does) and read the hour from Friday into Saturday. At least one trip that left on Friday must be running; assert that, and set the headway so there is one. Each such trip has a load, equal to `trip_account`'s. Trips that left on Saturday have Saturday's. Then the same with the line's local time a half hour off, where the hour starts at 23:30 on Friday: its trips after midnight have Saturday's. **On master it fails**: no load, or Saturday's. If it doesn't fail there in 2 runs, stop and report the trips and both days' departures.
2. `an_hours_loads_wait_only_for_its_kind_of_day`: the same midnight hour after an edit. The hour's steps leave Friday's account as it was (same number), and Friday's trips have no load. After `ensure`, they have one. This is the test that no second account is built early.
3. `kept_boarding_hours_are_the_whole_walks_through_edits`: add a Friday-into-Saturday pair of hours with Saturday's own riders, and compare again after `boarding_step` has finished. Kept and whole must be equal to the bit. It fails if the key misses the day before's account.
4. `t6855_...`: its two `line_alight` calls keep their expected values, now read as departures before and after midnight.
5. One game run on the typical save, clock a few minutes before a line's local midnight, Friday into Saturday, on a line with no trains at night. Pick a train that will still be running. Read its riders and Next stops before and after midnight, then paused. No "Calculating trips", the riders don't jump at midnight, and the hover and the gauge on the map agree with the panel. Screenshot after it, train and panel together. Then add a stop to the line: its trains go striped and come back with a gauge, with no wrong gauge between. If no line there has such a train, say so and use one with night service.

Commands:
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
npm run check --prefix trainworld/app
node trainworld/checks/gates.mjs
```

Master's result: `gates.mjs` was not run for this plan; run it in the fresh tree before the first edit.

Rule rows: none. Goals: none made less true; no refusal added.

## 10. Size, builder, time

- Production lines: about 25 out, about 35 in. Tests: about 45 in.
- Builder: Opus. The change is small, but a wrong key would show old loads without any error.
- About 55 minutes (an estimate, not from a ledger time).
- Waits for nothing. Don't run it alongside T-7756, which changes the same riders' layout.
- **The app part alone** (the second invariant: panel, hover and map) would be about 15 lines in four files and would help every night. Land it first only if this task has to wait.

For a task of its own, not here: after this, `u_fill` only says striped or solid, which is one fact per line. The per-sample texture and the code that patches it could go. A player would see nothing; it saves code and some work after edits and trips.

VERDICT: simplest
