# T-7893 plan: a running train keeps its riders over midnight

Worth doing as one landing. The full fix is light, because it builds no second day's account. The panel's leftover guard goes in the same change.

Written by reading only, against master 5fa9a4fad (T-7753 is in: 8b2fe4116). The diagnosis (notes/T-7893-diagnosis.md) holds against the code, with one correction: `ensure_where` needs no change. The clock worker already works out every kind of day's account after an edit and then sends the hours again.

## 1. The model

**Invariant: a trip's loads, boardings and shares are those of the local day it left. A platform's crowd is that of the hour on the map.**

One function gives a trip's day: `Boarding::trip_kind`, which is `kind_at` at the trip's departure in the line's local time. The loads, the panel's boardings and shares, and `trip_account` all call it.

**How it fits T-7753.** That task gave loads, boardings and shares one day, the hour's. This task keeps them on one day and changes which: the day the train left. The hour's day stops being a rule for trains. For a train that doesn't cross midnight, or crosses between two days of the same kind, both give the same figures.

**A second fault, in the panel.** `OnBoard` also hides the riders when the line has no trains per hour in the period now (`trains <= 0`), so any line without night service shows "Calculating trips" after midnight every night. `tph`, `trains` and `loads` are read by nothing else there. The trip's own load already says whether there are figures.

Why nothing simpler works: looking a missed trip up in the day before, only when today's lookup fails, still shows the wrong day's load where both days have a train at that time.

Track-rule rows: 0 added, 0 removed.

## 2. When the other day's account is built, and the cost

- **Never by this change.** After an edit, `ensure_hours_some` makes the hours' kinds of day first, as now. `stepBoarding` (workers/clockDemand.ts) then goes on through the other kinds and sends both hours again after its last step. At an ordinary midnight the day before's account is already there.
- **Between those two moments** the day before's account can be out of date for the edited line. Use it only if its `base` (the service it was made for) equals that of the line's account for the hour's day, which has just been brought up to date. Otherwise the trip has no load yet, and its train is striped until the steps end. This happens only after an edit to that line, while a train from a day of another kind is still running.
- **Every hour sent**: one day comparison per trip, in the loop that already counts the trips. A kind of day is looked up there only for a trip that left on an earlier local day.
- **Hours after such a midnight**: a line with those trains has its share of the hour worked out once more when the day before's account is made again. Other lines keep theirs.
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
  - `OnBoard` asks with the departure. The guard becomes: no demand view, or no load of its own. That is the test the train's hover already uses (map/networkTips.ts). `tph`, `trains`, `loads` and the `figuresFit` test go. An edit that changes a line's stops is still covered: the account needs riders that fit the stops, so the trip has no load until then.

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
(tripLoad, offs) map/stationLife.ts:255-256; ui/inspector/TrainInspector.tsx:94, :121; ui/inspector/TrainStops.tsx:53
```
All readers of a trip's load already handle one with none, and need no change.

`map/stationLife.ts` works out who gets off from the load and the platform's boardings. For a train from the day before, the platform is still today's, so the number of faces can be a little off at those stops until its trip ends. Accepted.

Docs: track-and-service.md:3081 says each hour's trains and platforms read their own day's riders. Change it to: a train reads the day it left, a platform the hour's.

## 5. Deletes

- `tph`, `trains`, `loads`, the `figuresFit` and `trains <= 0` tests, and the `figuresFit` import (ui/inspector/TrainInspector.tsx)
- the hour's-day lookup for trips in `fill_trip_loads`, `line_alight` and the `OnBoard` key

## 6. What the player will see

- A train still running after midnight keeps its riders in its panel, on hover and in its colour on the map, where it said "Calculating trips" or showed the new day's figure.
- The same every night for a line with no night service, in the panel.
- The panel shows a train's riders even while the day picked for the demand views has no figures for its line.

No string changes. Changelog, one raw item: `--area other --fix`, "fixed trains still running after midnight showing Calculating trips in place of their riders".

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
- `trainworld/sim/src/track/boarding/tests.rs#a_weekend_hour_reads_the_weekend_account#an_hours_loads_wait_only_for_its_kind_of_day#t6855_an_open_line_carries_riders_through_a_carry_on_end_only`
- `trainworld/sim/src/track/wasm/trip_memo.rs#kept_boarding_hours_are_the_whole_walks_through_edits`
- `trainworld/docs/track-and-service.md`

## 9. Tests and done

`trip_kind` is new. Extend existing tests only:

1. `a_weekend_hour_reads_the_weekend_account`: give the line its own weekend (as `kinds_of_day_running_the_same_trains_hold_them_once` does) and read the hour from Friday into Saturday. At least one trip that left on Friday must be running; assert that, and set the headway so there is one. Each such trip has a load, equal to `trip_account`'s. Trips that left on Saturday have Saturday's. **On master it fails**: no load, or Saturday's. If it doesn't fail there in 2 runs, stop and report the trips and both days' departures.
2. `an_hours_loads_wait_only_for_its_kind_of_day`: the same midnight hour after an edit. The hour's steps leave Friday's account as it was (same number), and Friday's trips have no load. After `ensure`, they have one. This is the test that no second account is built early.
3. `kept_boarding_hours_are_the_whole_walks_through_edits`: add a Friday-into-Saturday pair of hours with Saturday's own riders, and compare again after `boarding_step` has finished. Kept and whole must be equal to the bit. It fails if the key misses the day before's account.
4. `t6855_...`: its two `line_alight` calls keep their expected values, now read as departures before and after midnight.
5. One game run on the typical save, clock a few minutes before a line's local midnight, Friday into Saturday, on a line with no trains at night. Pick a train that will still be running. Read its riders and Next stops before and after midnight, then paused. No "Calculating trips", and the riders don't jump at midnight. Screenshot after it. If no line there has such a train, say so and use one with night service.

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

- Production lines: about 15 out, about 30 in. Tests: about 40 in.
- Builder: Opus. The change is small, but a wrong key would show old loads without any error.
- About 45 minutes (an estimate, not from a ledger time).
- Waits for nothing. Don't run it alongside T-7756, which changes the same riders' layout.
- **The guard alone** (section 1's second fault) would be a few lines in one file and would help every night. Land it first only if this task has to wait.

VERDICT: simplest
