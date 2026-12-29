# T-8314 — Stop times in Exact

## Simplest model

**Store one optional number of seconds on each `RunStop`.** The stop already belongs to a run and survives edits. No station lookup table, saved visit numbers, matching after reroutes or second timetable.

“A stop's standing time is the larger of the train type's dwell and the player's stop time. Passing waits are added on top, as now.” `trainworld/notes/T-8314-design.md:45`.

## Order with T-7791

- Land T-7791 first, then build against its merged schedule window. `trainworld/TASKS.md:419,430–432`, `trainworld/notes/T-8314-design.md:63`.
- Both use `trainworld/app/src/ui/inspector/SchedulePanel.tsx:334–345`, `trainworld/app/src/ui/inspector/TrainTable.tsx:889–893` and `trainworld/app/src/ui/inspector/MareyChart.tsx:90–108`.
- T-7791 must read actual arrival and departure times separately at each visit, including the destination period's profile. Leave room for unequal stops, repeated visits and a changed profile with unchanged departures. Never save a meeting or assume one dwell throughout the line. `trainworld/notes/T-7791-plan.md:27–35,41–46`.
- A longer stop can make or break a meeting. Refresh its suggestions and conflicts. Keep the player's departures. Opposing single-track waits remain drawing-only.
- I could not find `claude/t-7791` in this checkout. These are requirements on its planned implementation, which I could not verify.

## Stops and saves

- Add `stop_s: Option<u32>` to `RunStop`. Unset means normal. Entering the normal time clears it. Keep a larger saved choice through train-type changes, applying the new minimum. `trainworld/sim/src/track/runs.rs:66–80,213–230`.
- “It can be different in each direction.” “It is the same for every train on the line.” One value covers weekdays, weekends and all periods. `trainworld/notes/T-8314-design.md:24,31`.
- Edit the arriving stop through `Circuit::change_stop`. A shared end has one arrival. A one-way stop offers one field, both ways offer two, and two visits on one run have independent fields. `trainworld/sim/src/track/circuit.rs:165–177,309–320`.
- Carry the existing stop through a platform move, reroute, reorder or swap of ends. Fresh visits, including a newly added return stop, start unset. Check constructors which currently copy or replace stops. `trainworld/sim/src/track/runs.rs:183–189,647–669,704–731`, `trainworld/sim/src/track/ring.rs:146–151`.
- “If you take the stop off the line, its stop time goes too.” Removing and adding it again starts fresh. Waypoints and passed stations get nothing. `trainworld/notes/T-8314-design.md:26,61`.
- Keep reversals on their turnaround. A continuing end uses its arriving visit's minimum once. Preserve the existing distinction between a turnaround and a stop. `trainworld/sim/src/track/service.rs:722–731`.
- Add flag 64 and optional seconds after the existing fields of `LRS1`. Read absent flags as unset, reject invalid values and retain unknown-bit checks. `trainworld/sim/src/track/save/blocks/late.rs:240–299`.
- Add `trainworld/sim/save-levels/T-8314.level`, no new block or body version. Today BASE 59 plus 69 files gives 128, hence **129 if landed next**. Let the build count intervening changes. `trainworld/sim/src/track/save.rs:439–448`.
- Older saves retain today's times without migration. Older builds refuse the higher header level and leave the save intact. `trainworld/app/src/workers/saveFile.ts:409–416,673–683`.
- Copy starts with the existing empty Simple schedule, so clear choices on the copy alone. Leaving Exact clears all choices in the same confirmed undoable edit. Undo restores departures, choices and money together. `trainworld/sim/src/track/wasm/lines.rs:265–306`, `trainworld/sim/src/track/world/ops.rs:810–842,873–877`, `trainworld/notes/T-8314-design.md:27`.

## Running times, platforms and riders

- Carry the effective seconds through the existing served-visit expansion, before repeated visits are grouped. Keep each revisit's own seconds. Use them in free, held and varied profiles. `trainworld/sim/src/track/service/build.rs:102–123,301–319,385–423,452–458,870–877`.
- Sum actual scheduled stops for the inspector instead of multiplying their count by one dwell. Keep passing holds under delay. `trainworld/sim/src/track/service/build.rs:491`, `trainworld/sim/src/track/wasm.rs:718–730`.
- “A longer stop makes the trip longer.” A 30-second stop changed to four minutes adds 210 seconds before other waits change. Running between stations stays the same. `trainworld/notes/T-8314-design.md:5,25`, `trainworld/sim/src/track/service.rs:536–544`.
- Preserve departure counts and origin gaps. Recalculate period assignment, rates, round trips, downstream gaps, returning trains and empty runs. Show the larger weekday/weekend fleet and charge any purchase before leaving the panel. `trainworld/sim/src/track/service/lattice.rs:526–527,557–574`, `trainworld/docs/track-and-service.md:2495–2503`.
- Keep Simple's count and headway controls untouched. Exact's existing count edits retain their own spacing rules. `trainworld/docs/track-and-service.md:2483–2493`.
- Charge the actual arriving platform for the whole scheduled stand plus its existing margin, including revisits and continuing ends. `trainworld/sim/src/track/capacity.rs:461–504`, `trainworld/sim/src/track/service.rs:163–165`.
- **Proposed upper limit, on the edge.** Use the shortest actual gap to the following train on that platform across both day lists, including midnight, less the platform margin. Never shorten normal dwell. With no following train inside the day, include the next day's first one. `trainworld/notes/T-8314-design.md:58–60`.
- Preserve the passing allowance of at most the headway less `max(stand + 30 s, 60 s)`, also bounded by the faster train's limit. Check both calculations. `trainworld/sim/src/track/overtake.rs:531,565–570`, `trainworld/sim/src/track/timing.rs:1271–1281`.
- The unsettled case is a later departure edit that consumes that room. The design promises a minimum and fixed departures. It doesn't authorize silently shortening the stop, moving trains or refusing later count changes. Settle that conflict before shipping.
- Through riders already get the longer dwell from departure minus arrival. Boarding and alighting riders must not pay it twice. `trainworld/app/src/workers/clockDemand.ts:502–507`, `trainworld/sim/src/track/span/gaps.rs:95–102`.
- Continuing ends are an exception. Carry their two closing times separately through demand instead of today's single `onS`. `trainworld/app/src/workers/clockDemand.ts:542–560`, `trainworld/app/src/workers/demandPack.ts:177–178`.
- “Buses and ferries are out.” Trams already have Exact, so include them. Cable cars lack track occupancy and stay out. Require T-8203's stored `Network::mode` and its app value for every eligibility check, including writes and loads. `trainworld/notes/T-8203-plan.md:8,17–18`, `trainworld/sim/src/track/params.rs:889–896,980–987`, `trainworld/app/src/ui/inspector/SchedulePanel.tsx:420–421`.
- The design's `build.rs:660,775` are bus and ferry calculations. Leave both alone. `trainworld/sim/src/track/service/build.rs:651–665,763–778`.

## Window, drawing and cost

- Add a Stop time column beside the schedule's stop names in Exact. Show the current minimum, accept a duration, commit once on Enter or blur and cancel on Escape. Reuse the fleet figure. `trainworld/app/src/ui/inspector/SchedulePanel.tsx:271–296,334–345`.
- Draw the longer horizontal stand from the same profile the map uses. Refresh trips, passing previews and guard times. No second animation timer. `trainworld/app/src/ui/inspector/MareyChart.tsx:1–3,108–136`, `trainworld/app/src/map/trainGuard.ts:172–183,1207–1215`.
- A committed edit costs more than moving a departure because the line's free profile and platform use change. Rebuild that line and affected services only. No routing, network scan per keystroke or extra work for untouched lines. `trainworld/sim/src/track/world/settle.rs:336–350,389–407`.
- Include visit times in profile reuse comparisons. Moving equal seconds between stops can leave total duration unchanged. `trainworld/sim/src/track/service/build.rs:844–853`, `trainworld/sim/src/track/timing.rs:109–124,203,239`, `trainworld/sim/src/track/gap_pass.rs:545–564`.

## Player text

Follow `trainworld/docs/text-style.md:23–32,130–139`. Reuse duration formatting and ICU vehicle choices from `trainworld/app/src/i18n/messages/en.json:2236–2249`.

| Old | New |
|---|---|
| Simple / Exact | Reuse both |
| Daily trains / Daily trams and fleet count | Reuse both |
| — | Stop time |
| — | Trains need at least {time} here. |
| — | Trams need at least {time} here. |
| Your moved, added and removed trains will be lost. | Your moved, added and removed trains and your stop times will be lost. |
| Your moved, added and removed trams will be lost. | Your moved, added and removed trams and your stop times will be lost. |
| Drop train changes / Drop tram changes / Stay | Reuse all three |

Approved column and minimum message from `trainworld/notes/T-8314-design.md:35–39`. Show the upper bound on the input using the existing duration formatter.

## Production files
- `trainworld/sim/save-levels/T-8314.level`
- `trainworld/sim/src/track/runs.rs`
- `trainworld/sim/src/track/ring.rs`
- `trainworld/sim/src/track/save/blocks/late.rs`
- `trainworld/sim/src/track/save/migrate_runs.rs`
- `trainworld/sim/src/track/service.rs`
- `trainworld/sim/src/track/service/build.rs`
- `trainworld/sim/src/track/capacity.rs`
- `trainworld/sim/src/track/timing.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/lines.rs`
- `trainworld/sim/src/track/wasm/stopchip.rs`
- `trainworld/sim/src/track/wasm/schedule.rs`
- `trainworld/sim/src/track/world.rs`
- `trainworld/sim/src/track/world/ops.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/workers/editTraits.ts`
- `trainworld/app/src/workers/clockDemand.ts`
- `trainworld/app/src/workers/protocolDemand.ts`
- `trainworld/app/src/workers/demandClientCores.ts`
- `trainworld/app/src/workers/demandPack.ts`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx`
- `trainworld/app/src/ui/inspector/TrainTable.tsx`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`

## Landings and checks

Estimate 650–900 production lines. Land 1, invisible storage, save and undo. Land 2, invisible service, capacity, demand and drawing support. Land 3, editor, limits, text and documentation. Recheck the file list against merged T-7791.

Track rows in `trainworld/docs/track-rules.md:78,103–115,128–129,140,144–145,163,173` — R18, R49, R44, R24, R25, R67, R71, R28, R95, R35 and R102. Clarify R95's configurable minimum. Preserve R21, R100, R61 and R117. Attach new Rust tests to their rows.

- New tests `t8314_visit_survives_move_and_swap`, `t8314_repeat_and_one_way`, `t8314_old_save_copy_simple_undo`, `t8314_stored_modes`, `t8314_platform_and_next_train`, `t8314_through_rider_and_end`, `t8314_equal_total_different_stops`.
- Extend `exact_daily_fleet_counts_each_slot_trip` and `exact_daily_draws_no_more_than_it_bought`, `trainworld/sim/src/track/daily.rs:851–905`. Add app tests `stop time refreshes meeting` and `stop time commits once`.
- **Done when** the four-minute Kikuna example works, the following train clears, fleet and riders agree with the chart and map, reload and undo agree, untouched figures match, and a large-save comparison shows no new whole-network work. Run Rust, WASM, typecheck, focused app tests and the game check. Read-only review, none run.

**Changelog** — In Exact, set how long trains stand at each stop.

VERDICT: on the edge — the single stored visit time is sound. The upper limit after later timetable changes remains unresolved.
