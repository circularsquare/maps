# T-7587: Exact timetables keep placed trains and don't jump

Read from the code on master (12-24, after e1f95fac1) and the playtest pictures in artifacts/trainworld/scratch/exactmode.
Nothing was built or run. This replaces sections 3 and 4 and landing 2 of notes/T-7586-plan.md.

**This changes a rule a player reasons about, so Anita is told (ack).** Today + and - on Daily trains space the whole day
evenly. After this they do so only while the day is still evenly spaced. Once the player has moved, added or removed a
train, or switched from Simple, + adds one train each way, - takes one out each way, and no other train moves.

**It differs from the earlier plan:** no "Space evenly" button and no new hover.

## The three faults on master

| Fault | Cause | Proved by |
|---|---|---|
| + or - drops every placed time, without asking | `set_line_daily_count` (wasm/schedule.rs) replaces both ways' lists with `DailySchedule::spaced` | code |
| The count leaves out the other way | the window reads `daily.run0.length` (SchedulePanel.tsx, `ExactControls`); the side panel reads only run 0's count (stateRowsParts.ts, `periodsOf`) | code; 07_dragged.png shows 11 with 10 the other way |
| The chart zooms after a drag | until the player zooms, TrainTable works the zoom out again from the closest trains after every edit. Its left edge stays, so a closer zoom pushes the moved train off the right side | code; 07_dragged.png shows under two hours, 9:33 and 9:37 off screen |

The third isn't only a drag: adding, removing, nudging, + and -, and headway changes on a Simple line all do it.

## Fault 1: keep or ask? Keep

A player who placed trains and presses + once wants one more train and the rest left alone. Asking can't give them that:
"yes" loses their work and "no" does nothing. It is worst right after switching from Simple, where the list holds the rush
hours: one + today flattens them, and a question there would come up on the very first press.

## Model

**Invariant 1: changing the count moves no train the player could have placed.** An evenly spaced day has none, so it stays
evenly spaced. In any other day the count only adds and takes out trains.

- **Evenly spaced** is read from the list, not stored: run 0 is what `spaced` gives for its length, and run 1 is run 0
  shifted by one amount (or empty on a one-way loop). The amount is not compared with today's trip time, which changes as
  the line gets busier. An empty day counts as evenly spaced.
- **Adding, each way on its own:** in the middle of the widest gap between that way's first and last trains, on the 15 s
  grid the chart uses, the earliest gap if several tie. The night gap is used only when the way has one train. An empty way
  gets 8:00.
- **Taking out, each way on its own:** the last train the count added, if it is still there. Otherwise the one with the
  smallest gap between its neighbours, never the first or last while others remain.
- **Typing a number** does the same until each way has that many. Typing 0 and then a number gives an evenly spaced day.

**What the count added** is a short list inside `DailySchedule`, per kind of day and way. The undo history already keeps the
whole schedule, so undo and redo carry it with no extra code. It isn't saved or hashed; after a reload - uses the
neighbours rule. Without this list, + then - could take out a train the player placed next to another and keep the one +
just added, which is the fault again. No rule that reads only the times can always tell the two apart.

**Invariant 2: the zoom is set once when the table opens on a line, then only by the player.** It is one stored value instead of
one worked out again after every edit. Asking which edits may refit it (the earlier plan) needs a list to keep.

**Invariant 3: the answer holds both ways' counts, and both panels write them with one function.**

## Changes

**Sim**
- `daily.rs`: a new `DailySchedule::set_counts` holds the rule above; `is_even`, `add_one`, `drop_one` are its parts. A new
  field `added`. `words` leaves it out. `from_lattice` and `spaced` start it empty.
- `wasm/schedule.rs` `set_line_daily_count`: takes a count for each way instead of one, and calls `set_counts`. It stays one
  undoable edit, and answers "nothing changed" when no train can be added or taken. The first entry from Simple still gives
  an evenly spaced day.
- `save/blocks/mid.rs`: the loader fills the new field with its default. The save's bytes don't change.

**App**
- `protocolEdits.ts`, `clockEdits.ts`: `setDailyCount` sends `counts: [out, back]`.
- `SchedulePanel.tsx` `ExactControls`: + and - send each way's own count plus or minus the step, 0 to 1440. A typed number
  goes to both ways. "Nothing changed" compares both ways. When the ways differ, the box to type in opens empty, so
  clicking out of it changes nothing.
- `stateRowsParts.ts` `periodsOf`, with the types in `protocolState.ts` and `types.ts`: `daily` becomes both ways' counts for
  weekdays and for weekends.
- `schedule.tsx`: a new `dailyCount` writes them: one number when the ways match or the line is a one-way loop, else
  both through `tList` ("11 and 10"). Run 0 is first. The side panel and the window both use it.
- `TrainTable.tsx`: once the first trains are in and the width is known, the opening zoom is stored in `chosen` for this line.
  The fallback in `scale` is then only for the render before that.

**Docs**
- track-and-service.md, "Exact daily trains": what setting a count does.
- ui-panels.md, "Schedule panel": the side panel's count both ways; "Zoom": set when the table opens on a line, then only by
  the player.

## Readers

```
set_line_daily_count   app/src/workers/clockEdits.ts:562
                       sim daily.rs:376,408,414,468,497 and wasm/balloon_tests.rs:568,569 (tests)
setDailyCount          SchedulePanel.tsx:278, clockEdits.ts:561, editTraits.ts:159, protocolEdits.ts:298
DailySchedule { .. }   daily.rs:239,274 and tests 524,527,530,533,547,552; save/blocks/mid.rs:1293;
                       gap_pass_tests.rs:771 (test); wasm/scope_tests.rs:534 (test)
line_daily_deps        clockQueries.ts:76, stateRowsParts.ts:242, tests in daily.rs (its answer doesn't change)
lineDaily              SchedulePanel.tsx:412, TrainTable.tsx:550 (reads only whether the line is Exact)
ClockLine.daily        stateRowsParts.ts:233-243,293,332; clockSnapshot.ts:591 (passes it on); schedule.tsx:362,366;
                       types.ts:392; protocolState.ts:421
opening / chosen       TrainTable.tsx:512,518,522,626
```

Owners: the lists and what was added, `DailySchedule`; the zoom, `chosen`; the wording of a count, `dailyCount`.

## Deletes

- The code in `set_line_daily_count` that replaces both lists with even spacing.
- The refit of the zoom after each edit.
- The one-way count in `ClockLine.daily`.

## What the player will see

On an Exact line, pressing + adds one train each way in the widest gap of the day, and every other train stays where it is.
Pressing - takes back the last train + added. If there is none, it takes the train closest to its neighbours. A day that
is still evenly spaced stays evenly spaced, as now. To get back to an evenly spaced day, type 0 and then a number. When one
way has more trains than the other, the count reads "11 and 10", in the window and in the line's side panel. The chart keeps
its zoom through every edit, so a dragged train stays where it was dropped. It also keeps its zoom when switching direction
or between weekdays and weekends; today it can jump there too. + still buys trains when the day needs more.

## Text

| Where | Old | New |
|---|---|---|
| Hover on "Daily trains" | Exact count of trains each way per day, spaced evenly | Trains each way per day |

"11 and 10" is two numbers joined by the game's own list format, so it is no new string.

Changelog (area scheduling, all `--fix`), raw:
- On an Exact timetable, + and - keep the trains you moved or added
- Daily trains counts both directions
- The schedule chart keeps its zoom when you move a train

## Not asked for (none of it is built)

- A "Space evenly" button beside the count, for a player who wants to start over without typing 0 first?
- A hover on "11 and 10" saying which number is which direction?
- "Same as weekdays" drops a custom weekend list without asking, trains placed there included. Ask first, with the
  question that leaving Exact already asks ("Your moved, added and removed trains will be lost.")?

## Edit time, derived state, rules, goals

- Edit time: one line's own lists, at most 1440 trains, walked once per train added. No scan of other lines, no new preview work.
- Derived state: none. "Evenly spaced" is read when the count changes. Entries in `added` whose train has gone are skipped.
- Track rule rows: none added or removed. No new refusal: a + refused for money is as today. No goal becomes less true.
- Saves: nothing changes.

## Tests and checks

Rust, in `daily.rs`, on its own `test_api` fixture. They must show:
- an evenly spaced day stays evenly spaced through + and -;
- with one train moved, + adds one each way and every earlier time is still there, and - then gives back the same lists;
- the same after switching from Simple, for a line with different High, Medium and Low trains;
- with one more train one way, + and - keep that difference, and a typed number makes the ways equal;
- - never takes the first or last train while others remain, and one-way loops keep an empty run 1;
- undo then redo of + gives the same lists, and - after the redo still takes out the train + added.

Existing expected results stay. Calls to `set_line_daily_count` get their second count. In
`exact_daily_ignores_gap_pass_and_clears_simple_moves` the count of 1 no longer means 8:00, so its comment changes; its asserts don't.

Run: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test daily`, then the same with `balloon`. The routes and capacity
code don't change, so no full suite in the tree. Then `npm run check --prefix trainworld/app`.

One game run (`checks/play.mjs`, the tree's WASM built first) on artifacts/trainworld/scratch/exactmode/exact.save, line Exact A;
`lib.js`, `s3.js` and `s5.js` there have the clicks. Type 0, then 10. Add a train at 8:40 one way and drag it about an hour
later. The pixels per hour (`__tt.hourPx` with ?debug) must be the same before and after the drag, and the train must be in
view. The count must read both ways in the window and the side panel. Press + twice and - twice: the list must be the one
from after the drag. Master's result for the drag is 07_dragged.png. If the drag doesn't land in 2 runs, stop and report.
One screenshot, no benchmarks.

## Production files

- trainworld/sim/src/track/daily.rs#DailySchedule#set_counts#is_even#add_one#drop_one#spaced#from_lattice#tests (set_counts, is_even, add_one and drop_one are new)
- trainworld/sim/src/track/wasm/schedule.rs#set_line_daily_count
- trainworld/sim/src/track/save/blocks/mid.rs#DailySchedule
- trainworld/sim/src/track/wasm/balloon_tests.rs#set_line_daily_count
- trainworld/sim/src/track/gap_pass_tests.rs#t7412_a_shifted_train_keeps_its_stand
- trainworld/sim/src/track/wasm/scope_tests.rs#DailySchedule
- trainworld/app/src/workers/protocolEdits.ts#EditOp
- trainworld/app/src/workers/clockEdits.ts#apply
- trainworld/app/src/workers/protocolState.ts#ClockLine
- trainworld/app/src/workers/stateRowsParts.ts#LineRead#periodsOf
- trainworld/app/src/game/types.ts#LineStats
- trainworld/app/src/ui/inspector/schedule.tsx#Schedule#dailyCount (dailyCount is new)
- trainworld/app/src/ui/inspector/SchedulePanel.tsx#ExactControls
- trainworld/app/src/ui/inspector/TrainTable.tsx#TrainTable
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-panels.md
- trainworld/changelog/next.json

## Order

- **T-7586 first** (not started): it changes daily.rs, wasm/schedule.rs and track-and-service.md. The two must not run at once.
- **t7617: nothing waits for it.** It changes none of these files (in the save code it has late.rs, decode.rs and encode.rs, not mid.rs).
- **t7505** also changes protocolEdits.ts, protocolState.ts, stateRowsParts.ts, types.ts, schedule.tsx, en.json, context.json and
  track-and-service.md, all in other places. Easiest after it lands.
- **t7596 and t7552** also change en.json and context.json; **t7596 and t7558** ui-panels.md; **t7460** track-and-service.md; **t7460,
  t7596, t7623 and t7558** changelog/next.json. All small rebases.

**Estimate:** 45-60 minutes for one agent, one landing. The closest finished task in this window, T-7585, took 16 minutes and was
smaller. Builder: Gemini Neon, or Opus if the queue is short.

**Ack for Anita at landing:** on an Exact timetable, + and - now add or take out single trains once you have moved, added or
removed one, instead of spacing the whole day again. A day that is still evenly spaced stays evenly spaced.

VERDICT: simplest
