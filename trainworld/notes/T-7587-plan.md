# T-7587: Exact timetables keep placed trains and don't jump

Read from the code; nothing was built or run. Replaces sections 3 and 4 and landing 2 of notes/T-7586-plan.md. The five fixes in
notes/T-7587-check.md are in.

**This changes a rule a player reasons about, so Anita is told (ack).** Today + and - on Daily trains space the whole day evenly.
After this they do so only on a day that was spaced by its count and not changed since. On any other day + adds one train each
way, - takes one out each way, and no other train moves.

**It raises the save level** (two bits per Exact line), so an older build refuses a save made after this landing.

## The three faults on master
| Fault | Cause |
|---|---|
| + or - drops every placed time, without asking | `set_line_daily_count` (wasm/schedule.rs) replaces both ways' lists with `DailySchedule::spaced` |
| The count leaves out the other way | the window reads `daily.run0.length` (SchedulePanel.tsx, `ExactControls`); the side panel reads run 0's count (stateRowsParts.ts, `periodsOf`) |
| The chart zooms after a drag | until the player zooms, TrainTable works the zoom out again after every edit, keeping the left edge, so the moved train goes off the right side |

artifacts/trainworld/scratch/exactmode/07_dragged.png shows the last two. Asking before + would come up on every press, and neither
answer gives the player one more train with the rest left alone. So + keeps the trains.

## Model
**Invariant 1: a day knows how it was made; nothing is guessed from its times.** Each kind of day keeps two facts beside its lists:
- `even`: its trains were spaced by the count. Set when a number is typed or + is pressed on an empty or even day. Ended by
  moving, adding or removing a train. Switching from Simple doesn't set it: the first + would flatten the rush hours.
- `steps`: the day as it was before each train + added, newest last. Any other timetable change to that day empties it.

| Action | Even or empty day | Any other day |
|---|---|---|
| + | spaced again with one more | one train added each way |
| - with `steps` | the day before the last + | the same |
| - without | spaced again with one fewer | one train taken out each way |
| a typed number | spaced with that many | trains added or taken out until each way has that many |

- **Adding, per way:** the middle, on the 15 s grid, of the widest gap between that way's first and last trains, the earliest if
  several tie. With no such gap of 30 s or more, the middle of the night gap (it is then over 11 hours, so there is always
  room). An empty way gets 8:00. A way at 1440 gets none.
- **Taking out, per way:** the train whose two neighbours are closest together, never the first or last. Of two trains, the later.
- Shift and Ctrl presses (5 and 20) repeat the step. Presses that change nothing (both ways at 1440) add no step.

**+ five times and then - five times gives back exactly the day before, on any day**, because - puts back what was kept. Working it
out again could not promise that even on an even day: the return trains' offset follows the trip time, which changes as riders do.

**Why known and not worked out from the times.** Known, both check findings go away: a day past midnight needs no test, and a changed day can't become
even by landing on the pattern. It also fixes a case the check missed: trains placed at 8:00 and 17:00 are the pattern for
two, so + would move them. Working it out needs a test for a shift around midnight and a rule tying it to what + added, and
still has that case. The cost is two spare bits in `LEX1`'s flags, a save-level file and the ten-save check at landing. Not saving
`even` would make + act differently after a reload. Dropping even spacing from + and - needs neither bit, but every + on an
ordinary day would leave one short gap, and typing would still drop placed trains.

**Invariant 2: the zoom is set once when the table opens on a line, then only by the player. Invariant 3: both panels read both
ways' counts and write them with one function.**

## Changes
**Sim**
- `daily.rs`: a new field `marks`, one per kind of day, holding `even` and `steps` (kept days behind `Rc`). New `set_count`, `step`,
  `add_one`, `drop_one`, `swap_ways`. `deps_on_mut` ends `even` and empties `steps` for its day; every chart edit and nudge
  already goes through it (schedule.rs three times, move_train.rs once), so none of them changes. `words` leaves `marks` out.
- `wasm/schedule.rs`: `set_line_daily_count` keeps its signature and calls `set_count`. New `step_line_daily_count` (line, by, weekend) calls
  `step`. Each is one undoable edit, and answers 0 with no edit when nothing changes. `set_daily_weekend_same` copies the
  weekday marks with the lists, and clears the weekend's when the list is dropped.
- `world/ops.rs` `apply_raw`: reversing a line swaps the ways through `swap_ways`, which empties `steps` and keeps `even`.
- `save/blocks/mid.rs`: flag bits 2 and 4 are weekdays and weekends `even`. `steps` is not saved. `sim/save-levels/T-7587.level` (no
  `blocks:` line). A save without the bits loads as not even; nothing is converted.

**App**
- `protocolEdits.ts`, `clockEdits.ts`, `editTraits.ts`: a new edit `stepDailyCount` (line, by, weekend), with `setDailyCount`'s traits.
- `SchedulePanel.tsx` `ExactControls`: + and - send `stepDailyCount`; a typed number sends `setDailyCount` unless every way already has it. It gets
  `oneWay` from `LineBody` (`st.oneWay`): a one-way loop counts run 0 alone. When the ways differ the box opens empty, and leaving it changes nothing.
- `stateRowsParts.ts` `periodsOf`, with the types in `protocolState.ts` and `types.ts`: `daily` holds both ways' counts per kind of day.
- `schedule.tsx`: a new `dailyCount` gives one number when the ways match or the loop is one-way, else both through `tList`
  ("11 and 10"), run 0 first. The side panel and the window use it.
- `TrainTable.tsx`: once the first trains are in and the width is known, the opening zoom is stored in `chosen` for this line.

**Docs:** track-and-service.md "Exact daily trains"; ui-panels.md "Schedule panel" (the count) and "Zoom".

## Readers
```
set_line_daily_count  clockEdits.ts:562; tests daily.rs:376,408,414,468,497, wasm/balloon_tests.rs:568,569
setDailyCount         SchedulePanel.tsx:278, clockEdits.ts:561, editTraits.ts:159, protocolEdits.ts:298
deps_on_mut           wasm/schedule.rs:629,659,695, move_train.rs:285
lists changed without deps_on_mut   wasm/schedule.rs:591,596,711, world/ops.rs:796-798, daily.rs normalize
DailySchedule { .. }  daily.rs:239,274 and its tests; save/blocks/mid.rs:1293; gap_pass_tests.rs:771; wasm/scope_tests.rs:534
whole-value compare   net/service.rs:751 (a changed mark only touches the line)
ClockLine.daily       stateRowsParts.ts:233-243,293,332; clockSnapshot.ts:591; schedule.tsx:362,366; types.ts:392; protocolState.ts:421
opening / chosen      TrainTable.tsx:512,518,522,626
```
Owners: the lists and marks, `DailySchedule`; the zoom, `chosen`; the wording of a count, `dailyCount`.

## Deletes
The code in `set_line_daily_count` that replaces both lists; the swap written out in `apply_raw`; the refit of the zoom after each edit; the
one-way count in `ClockLine.daily`.

## What the player will see
Once a day has a moved, added or removed train, or came from Simple, + adds one train each way in the widest gap and every other
train stays. - takes back what + added, press by press, then the trains closest to their neighbours. After any other change to
that day, or after reopening the game, - starts with the closest ones. A day set by its count stays evenly spaced, as now. To
space a changed day evenly, type 0 and then a number. Exact days in older saves count as changed, so there + adds single trains
until that is done. When the ways differ the count reads "11 and 10", in the window and the side panel. The chart keeps its zoom
through every edit, and when switching direction or weekdays and weekends, on Simple lines too.

## Text
Hover on "Daily trains": "Trains each way per day" (was "Exact count of trains each way per day, spaced evenly"). No new strings.
Changelog (area scheduling, `--fix`), raw, one item each: "On an Exact timetable, + and - keep the trains you moved or added"; "Daily
trains counts both directions"; "The schedule chart keeps its zoom when you move a train".

## Not asked for (none of it is built)
A "Space evenly" button beside the count, to save typing 0 first? A hover on "11 and 10" saying which number is which direction?
Ask before "Same as weekdays" drops a custom weekend list?

## Edit time, derived state, rules, goals
- Edit time: one line's own lists, 1440 trains at most, walked once per train added. A kept day is under 12 KB.
- Derived state: none. `even` and `steps` are what the player did, and end in one place, `deps_on_mut`, plus the edits named above.
- Track rule rows: none added or removed. No new refusal. No goal becomes less true.

## Tests and checks
Rust, in `daily.rs`, on its own `test_api` fixture:
- + five times then - five times gives the same lists: an even day of 40 (its return trains pass midnight), a day with a moved train, one
  switched from Simple, one with more trains one way, one ending with 14:00 taken out of three, an empty day;
- on a changed day every earlier time is still there after each +, also when it lands on the even pattern;
- trains placed at 8:00 and 17:00 stay after +; two trains 15 s apart still get a third;
- a drag, a reversal or "Same as weekdays" between + and - never brings back the older day;
- a save keeps `even` both ways, and a one-way loop keeps an empty run 1.

Existing expected results stay; test literals of `DailySchedule` get the default marks. Run `venv/Scripts/python.exe
trainworld/tools/agent_cargo.py test daily`, then with `balloon` and with `every_written_block`. Then `npm run check --prefix
trainworld/app`. The landing runs `held-saves.mjs --landing` (save level). No full suite: routes and capacity code don't change.

One game run (`checks/play.mjs`, the tree's WASM built first) on artifacts/trainworld/scratch/exactmode/exact.save, line Exact A, with the
clicks in `lib.js`, `s3.js`, `s5.js` there. Type 0, then 10; add a train at 8:40 one way and drag it an hour later. Pixels per hour (`__tt.hourPx`,
?debug) are the same before and after, the train is in view, and both panels show both counts. + five times and - five times gives
back the list from after the drag. Master's drag is 07_dragged.png. If the drag doesn't land in 2 runs, stop and report.

## Order
After T-7586 (same sim files) and easiest after t7505 (nine shared files, other places). t7617 shares only ops.rs, about 100 lines
away, so nothing waits for it. t7596, t7552, t7558, t7460 and t7623 share only text, docs or changelog files. The old tree t5900 also changes SchedulePanel.tsx.

## Production files
- trainworld/sim/src/track/daily.rs#DailySchedule#deps_on_mut#set_count#step#add_one#drop_one#swap_ways#spaced#from_lattice#tests (set_count, step, add_one, drop_one, swap_ways new)
- trainworld/sim/src/track/wasm/schedule.rs#set_line_daily_count#step_line_daily_count#set_daily_weekend_same (step_line_daily_count new)
- trainworld/sim/src/track/world/ops.rs#apply_raw
- trainworld/sim/src/track/save/blocks/mid.rs#write_lex1#read_lex1
- trainworld/sim/save-levels/T-7587.level (new)
- trainworld/sim/src/track/gap_pass_tests.rs#t7412_a_shifted_train_keeps_its_stand
- trainworld/sim/src/track/wasm/scope_tests.rs#DailySchedule
- trainworld/app/src/workers/protocolEdits.ts#EditOp
- trainworld/app/src/workers/clockEdits.ts#apply
- trainworld/app/src/workers/editTraits.ts#stepDailyCount (new)
- trainworld/app/src/workers/protocolState.ts#ClockLine
- trainworld/app/src/workers/stateRowsParts.ts#LineRead#periodsOf
- trainworld/app/src/game/types.ts#LineStats
- trainworld/app/src/ui/inspector/schedule.tsx#Schedule#dailyCount (dailyCount new)
- trainworld/app/src/ui/inspector/SchedulePanel.tsx#ExactControls#LineBody
- trainworld/app/src/ui/inspector/TrainTable.tsx#TrainTable
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md, trainworld/docs/ui-panels.md, trainworld/changelog/next.json

**Estimate:** 60-75 minutes for one agent, one landing. Builder: Gemini Neon, or Opus if the queue is short.

VERDICT: simplest
