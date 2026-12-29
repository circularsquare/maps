# T-8201: a line with an end loop shows its real headway (track lead, 12-28; fifth version: the drawn text only)

**Call made mid-build, 12-28 19:35 (orchestrator, to t8201):** Review: right but for one point. FIX 1: on these lines the + and - hover still says 'Shift-click for 5 min, Ctrl-click for 20 min' (schedule.tsx jumpUnit, widgets.tsx, en.json widgets.jumpUnit), while the figure shown now moves by 2.5 and 10. Make the two numbers parameters of that one string, passed by the stepper and divided by the same headwaySets, so other lines still read 5 and 20 and the words stay as they are; check other languages' copies of the string take the parameters too. Steps, nextHeadway and world.ts stay unchanged. Add the shift and ctrl sizes to the doc bullet. Write notes/T-8201.md. Then the full checks: WASM build, typecheck, app tests, gates, test --full, and one game run on T-8200's fixture that compares every row's train count and headway before and after a switch between Trains and Headway, a step and a typed number: only the row you change may change. Before and after pictures of the panel in C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8201/, one of them with the new hover open. List every string old -> new. Then report Fate: done.

Anita, 12-28, on loop lines run both ways: "its obvious that its kinda just running the line twice. and it would be nice if we kinda hid that in 2 ways. first by making the headway halved [...]". Her other ask is T-8200 (`notes/T-8200-plan.md`), which lands first. [R] read. Nothing was run.

**The panel says the gap between the line's trains where they all run.** On a loop whose two sets share track in the same direction (the sim's `loop_meet`) that is half the gap within one set: 8 trains and a 60 minute lap read 7.5 min, not 15. Riders already get that wait.

**Why only the text:** versions 2 and 3 changed the stored headway in the sim (`T-8201-check1.md`, `T-8201-check.md`), version 4 converted inside `world.ts` (`T-8201-plan-check.md`). In each, a shown figure got back into sums that expect the figure per set, and changed trains. Here it can't: nothing but drawn text ever holds it, and the one way in is a typed number.

## The change
1. **One flag** `loopMeet` on `LineStats`, from `LineSvc::loop_meet.is_some()`, beside the line's other loop fields. Rings, buses, ferries and broken lines: false.
2. **One constant per line in the panel,** `sets` = 2 where `loopMeet`, else 1. It is used where a headway becomes text, and nowhere else [R, `ui/inspector/schedule.tsx`]:
   - a row's headway under Headway: `headwayText(h / sets)`;
   - a row's headway under Trains: `headway(tph * sets)`;
   - the typing box: its text is `headwayTyped(h / sets)`, and what is typed goes in times `sets`; "the same as before" compares the two texts;
   - `limitText`: the shortest headway the track takes, over `sets`;
   - `SchedulePanel`'s question when periods are joined.
   `h`, `tph`, `lim`, `auto`, the counts, the steps and every call into `world.ts` stay as they are. **`world.ts`, `newHeadway.ts`, `clockEdits.ts` and `LineInspector.tsx` don't change.**
3. The headway's hover, on these lines only. Draft: "On the loop, trains alternate direction". On the string list for her.

## What follows from it
- One click on + or - moves these lines by 30 s where others move by a minute. The longest reads 2 hours, not 4.
- Switching One way to Both ways on a line set by headway doubles its trains, as today, and now reads half the headway, which is true. One set by trains keeps both.
- The default for new lines is per set, as today: a new line of this shape with a 10 min default reads 5. "Set as default" on such a line stores its headway per set, so the default reads twice the row. Known and left: few lines, and it changes no trains.
- The bridge and the offset cell keep the figure per set.

## Test
A small unit test of the text and the typed number with `sets` 1 and 2 (`docs/ui-inspectors.md` "Schedule and trains"). One game run on T-8200's fixture: note the trains in every row; the figure equals the gap between departures at a shared stop in the station timetable; switch Trains to Headway and back, step one row and step it back, type the number that is shown: the trains in every row are as noted. If it doesn't reproduce in 2 runs, stop and report. Typecheck. Budget row: app logic (the flag needs the tree's WASM). Under an hour. **Stop and report** if anything besides drawn text needs `sets`.

## Production files
app/src/ui/inspector/schedule.tsx, app/src/ui/inspector/SchedulePanel.tsx, app/src/game/types.ts, app/src/workers/stateRows.ts, app/src/workers/clockSnapshot.ts, app/src/workers/protocolState.ts, sim/src/track/wasm/lines.rs, app/src/i18n/messages/en.json, app/src/i18n/context.json, docs/ui-inspectors.md, wiki/scheduling.md

VERDICT: simplest (five drawn texts and one typed number; no sum anywhere sees the new figure)
edit time: same
derived state: none (one flag sent with the line's row)
visible: as asked
goals: none less true
