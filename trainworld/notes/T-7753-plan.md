# T-7753 plan: the sim sends who gets off at each stop

**Worth doing, but it is a small fix as much as a simplification: about 20 production lines fewer, and some figures move a little.** The task says the app's copy and the sim agree. The rule does; the riders put into it don't:
- A train's load comes from the riders of the day of **the hour on the map** (`fill_trip_loads` in boarding/hour.rs: `kind_at` at the hour's start in the line's local time).
- The panel takes its shares from `lineDemand`, which is the day picked for the demand views (`shownDay`). By default that is the **average day**.
- So on a Saturday the panel multiplies Saturday's load by the average day's share. With the sim's own shares, the riders getting off are the ones the train really lets off.

The orchestrator has accepted the changed "Next stops" figures (12-26): a display fix, no trip moves. Written by reading only, against master e1cc0e054.

## 1. The model

**Invariant: the share of a train's riders who get off at a stop is worked out in one place, `alight_shares` in boarding.rs, and the panel's loads, boardings and shares are all of one day.**

**The one day rule: the day of the hour on the map, `kind_at(hour's start + the line's shift)`.** The loads already use it, so the panel asks with the renderer's `tripsEpoch` (the start of the hour whose loads it draws), never with the train's departure. A train that left at 23:45 and still runs at 00:05 has the new day's loads, and so gets the new day's boardings and shares.

Where the sim has it when the app asks: the clock worker's `Boarding` holds each line's riders per kind of day (`riders`) and its service (`LineSvc`). `simulate_with` works the shares out from those two and drops them. They are not stored, and needn't be: one line's shares are one pass over its stops for 5 periods.

Options weighed:
- **Ask for one line's boardings and shares when a train panel is open** (chosen). It is a read like `linePeriods`, through the same hook.
- Send them with each hour of the account: every line's shares each game hour, for one open panel. Rejected.
- Keep them on `RunAccount`: memory for every line and kind of day. Rejected.
- Call the Rust from the page: the page loads the track code only when the track tool is first used (about 1 MB, `ghostLocal.ts`). Rejected.

The carry-on flags need no new message: `LineStats.runsOn` already comes from the sim. `runCarry`'s `fed` half existed only for the copied shares and goes with them.

Track-rule rows: 0 added, 0 removed.

## 2. Changes

Sim:
- `boarding.rs`: new `Boarding::line_alight(svc, l, epoch)`. It picks the day by the rule above and takes `line_carry` and `alight_shares` for both runs. It returns two blocks: that day's boardings, then the shares, each laid out as `LineRiders::slot` (period, then run 0's stops, then run 1's). Empty when the line has no riders for that day or its stop counts don't match its service (the test `ensure_where` makes).
- `wasm/boarding.rs`: export it as `line_alight(line, epoch)`.

App:
- `workers/protocolEdits.ts`, `workers/clockQueries.ts`: a `lineAlight` query with the line and the hour's start.
- `workers/clockClient.ts`: add it to `PANEL_READS` and `POLL_READS`, so it waits its turn behind edits as the other panel reads do.
- `ui/inspector/TrainInspector.tsx#OnBoard`: ask once with `useClockQuery`, and hand the answer to `TrainStops` and `OneRider`. Ask again on `accountVersion`. **Not on the world version**: the account arrives again after an edit anyway.
- `TrainInspector.tsx#TrainInspector`: give `OnBoard` a `key` of the line and the local day of the hour on the map (`tripsEpoch` plus the line's shift, in whole days). A new line or a new local day then drops the old answer and asks again, so no answer is used for another line or day. At the line's midnight the two lists are gone for one answer and Random rider picks again. Use an answer only if its length is 2 x 5 times the line's stops both ways.
- Until the first answer, `TrainStops` and `OneRider` are not drawn, as they aren't today before there are figures. The rest of the panel doesn't wait.
- `TrainStops.tsx`, `OneRider.tsx`: read what they are given. `alightShares` goes. `OneRider` takes its boardings from the answer, not from `dm.board`; `TrainStops` no longer needs `dm`.
- `game/riderSample.ts#pickStops`: `board` and `shares` take any list of numbers (the answer is a typed array). Its comment names the sim's shares in place of `alightShares`.
- `game/lineRuns.ts`: `runCarry` becomes `ridesOn(st, run)`: `runsOn` names a run for it, and on a one-way line neither run is run 1. The stop-count tests go: `runsOn` and the stop offsets come from the same service.
- `game/boarding.ts#trainStands`, `map/stationLife.ts`, `ui/inspector/TrainTable.tsx`, `TrainStops.tsx`: call `ridesOn`.

Leave `line_runs_on` in the sim alone: the demand network is packed from it.

## 3. Readers

```
alightShares  ui/inspector/TrainStops.tsx:31 (def), :88; ui/inspector/OneRider.tsx:21, :48
              (comments: game/riderSample.ts:29, TrainStops.tsx:4)
runCarry      game/lineRuns.ts:13 (def); game/boarding.ts:12, :315; map/stationLife.ts:20, :251
              ui/inspector/OneRider.tsx:7, :47; ui/inspector/TrainStops.tsx:7, :87; ui/inspector/TrainTable.tsx:15, :809
              (comment: game/boarding.ts:296; doc: docs/track-and-service.md:3174)
alight_shares sim boarding.rs:1512 (def), :1748 simulate_with
line_carry    sim boarding.rs:1586 (def), :1615 simulate_line_pass, :1655 simulate_line
runsOn        set at workers/stateRowsParts.ts:280 (panels) and workers/clockDemand.ts:540 (demand); neither changes
```
`pickStops` (game/riderSample.ts; only caller OneRider.tsx:53) reads boardings for one period and both runs, and shares for one run and period: pass it those slices.

Still of the day shown, on purpose: Random rider's purpose (`purposeWeights`) and its minutes (`riderTrip`). The sim has no riders by purpose, and the minutes come from the demand solve on show. Neither is combined with the loads or shares.

Docs: ui-inspectors.md "Next stops" already says "as the account lets them off", which becomes true. track-and-service.md:3174 names `runCarry`: rename it.

## 4. Deletes

- `alightShares` (ui/inspector/TrainStops.tsx), 32 lines with its comment
- `runCarry` (game/lineRuns.ts), 11 lines with its comment

## 5. What the player will see

In a train's panel, "Next stops" counts who gets off using the same day as the train's load. On a weekday the figures should move little; on a weekend more. The stops, times and layout stay the same. The first time a train is picked, Next stops and Random rider appear one worker answer after the rest of the panel.

No strings change. **Changelog: none.** Nothing on screen showed the old figures as wrong (each row adds up with either set of shares), so a player would not notice.

Not asked for: none.

## 6. Edit time and cost per panel

- **Per edit: no new work of its own.** With a train panel open, one read after the account arrives again, and one at the line's midnight. With none open, nothing.
- **Per hover: none.** The station faces, map stands and timetable read `runsOn`, already on the page.
- **Per panel on the big save** (336 lines): one line's riders, never all 336. A 50-stop line with both ways is 100 stops x 5 periods x 2 blocks: 1,000 numbers, 8 KB, and a few passes over them. It is not measured. `linePeriods`, asked by the panels today, walks every departure at every stop of the line, so this read is much smaller.

## 7. Derived state

None. The shares are worked out from the riders and service when asked. The page keeps the last answer until the next account arrives. If new riders have reached the sim and the account hasn't caught up, the panel can mix the two for that moment, as it can today.

## 8. Production files

- `trainworld/sim/src/track/boarding.rs#line_alight`
- `trainworld/sim/src/track/wasm/boarding.rs#line_alight`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/game/lineRuns.ts#runCarry#ridesOn`
- `trainworld/app/src/game/boarding.ts#trainStands`
- `trainworld/app/src/game/riderSample.ts#pickStops`
- `trainworld/app/src/map/stationLife.ts`
- `trainworld/app/src/ui/inspector/TrainInspector.tsx#TrainInspector#OnBoard`
- `trainworld/app/src/ui/inspector/TrainStops.tsx#alightShares#TrainStops`
- `trainworld/app/src/ui/inspector/OneRider.tsx#OneRider`
- `trainworld/app/src/ui/inspector/TrainTable.tsx`
- `trainworld/sim/src/track/boarding/tests.rs#t6855_an_open_line_carries_riders_through_a_carry_on_end_only`
- `trainworld/docs/track-and-service.md`

## 9. Tests and done

Order: Rust, then the WASM build, then the app. Both `line_alight` functions are new.

1. **Compare before deleting.** With `line_alight` built and the app's copy still there, a one-off script in the scratch folder opens **the typical save only**, straight into the WASM (vite-node: no browser, no demand solve). It gives every line made-up riders from a fixed seed (`set_riders`, one kind of day) and works out both answers for every line and run from those same numbers. Expected: equal to float rounding (the page's riders are 32-bit). A real difference: stop and report the line and stop. It also prints how many lines it had of each odd shape: a way back with another number of stops, a circle, a one-way loop, an open line carrying on past one end. Report any shape it had none of.
2. In the same script, `ridesOn` equals `runCarry(...).ridesOn` for every line and run that has trains.
3. No standing comparison afterwards, since there is one rule left. Extend `t6855_an_open_line_carries_riders_through_a_carry_on_end_only` (boarding/tests.rs) with two claims: `line_alight` gives 1 at the last stop of the run that turns back, and not a forced 1 where riders stay on; and with different riders on two kinds of day, an hour starting after local midnight answers with the new day's boardings.
4. `map/trainFollow.test.ts` passes unchanged. It covers `trainStands` on a two-way ring, a one-way ring and a line with ends.
5. One game run on the typical save: pick a running train, read Next stops, switch to a train of another line. Each row has a figure and the list never shows the first line's stops. Screenshot of the panel.

Commands:
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
npm run check --prefix trainworld/app
npm run test:ts --prefix trainworld/app src/map/trainFollow.test.ts
node trainworld/checks/gates.mjs
```

Rule rows: none. Goals: none made less true; no refusal added.

## 10. Size, builder, time

- Production lines: about 50 out, about 35 in. Test: about 10 in.
- Builder: Sonnet. The pattern to copy is `linePeriods` end to end, and the comparison is easy to judge.
- About 45 minutes (an estimate, not from a ledger time).
- Waits for nothing. T-7756 (one way to store a line's boardings) changes the riders' layout in the same places: build one after the other, either order. No tree now taking a task touches these functions; t5900, an older tree, touches many app files.

VERDICT: simplest
