# T-8461: Exact has a train count for each way

**Call made mid-build, 12-30 14:12 (orchestrator, to t8461):** Good. The Opus review runs now, beside you; meanwhile finish what doesn't need it: WASM (agent_cargo.py wasm, --min 2), typecheck, the filters the plan names, and one game run on Anita's Shenzhen copy (Line 1, 243 and 245): the panel at desktop and at phone width into artifacts/trainworld/review/t8461-desktop.png and t8461-phone.png; press + on one way and see that only that number and its departures change, then - brings the old state back; switch another line from Simple to Exact and read both numbers. The full Rust suite stays the landing's. The sideSwitch.ask mismatch is master's, leave it. Changelog text: shorter and lower case, two items: 'in Exact, you can set the number of trains for each direction separately' and 'switching to Exact starts with the same number of trains each way'. Commit nothing; the review's points, if any, come in a later note. The orchestrator session may change meanwhile.

**Call made mid-build, 12-30 14:14 (orchestrator, to t8461):** The Opus review (notes/T-8461-review.md, main checkout) passes everything but one fault, in daily.rs:158-161: each way's history restores the whole day's even flag, so 0 in both boxes, + on A, + on B, - on A leaves the day marked as not evenly spaced, and typing 10 then spaces trains unevenly. Fix: steps keeps only the list (Vec<u32>); a minus leaves even alone; a + turns even on only when every way is empty (spaces() covers an empty day). This replaces the plan's line about (bool, Vec<u32>). Approved change of an expected result: t7587's 'empty' case compares the departures, no longer the flag; say old and new in the report. Add that press order as a case and let step_both undo in either order. One rebuild after it, then the pictures.

**Call made mid-build, 12-30 14:16 (orchestrator, answering t8461's question 1):** Yes: agent_cargo.py wasm without --min. The Shenzhen copy is C:/Users/anita/Downloads/trainsworld-hong-kong-day-18.save, the one T-8454 and T-8458 used: read it, never write it. Yes: page.screenshot for exactly those two paths in artifacts/trainworld/review. Question: "agent_cargo.py wasm --min 2 returned unknown wasm option: --min. May I use agent_cargo.py wasm as listed in the landing commands after the review fix? Which exact path is the Shenzhen copy (Downloads/trainsworld-hong-kong-day-18.save?), and may I use play.mjs page.screenshot for the two requested review paths outside scratch?"

Written 2026-12-30, by reading tree t8454 and running master's sim in Node. No builds, no game opened. Line numbers are t8454's. Lands after T-8454 and T-8458 (all three change `SchedulePanel.tsx`).
Hers, 13:08: "ok we can just have two boxes, one each way. probably ismpler." And yes to equal counts when a line switches.

## Facts
- Switching can start unequal: `from_lattice` leaves out the departures the line's trains can't make, each way separately. 14 of 41 two-way lines in four saves started 1 to 3 apart. Her line did not: it switched at 243/243, and one-way Adds and Removes made 243/245. (TASKS.md says switching did it.)
- Levelling by taking from the longer way needed no extra train on any of the 18 days tested (`level.mjs`).
- One more tram on one way needed one more train on 14 of 16 levelled lines; one more on both ways, on the same number (`oneway.mjs`).

## Change
1. **Switch starts equal** (`from_lattice`). In its loop, once no departure is missed: if the line has two ways, both have trains and the counts differ, take one from the longer way and loop again, until nothing is missed and the counts match. Take the one whose neighbours are closest, never the first or last, and never one the player moved in Simple (its pattern second differs from its moved second) unless only those are left. Each kind of day on its own. Simple is not touched.
2. **- and + for one way.** `step_line_daily_count` and `set_line_daily_count` get `run`. Only `deps[run]` changes; the other way's times stay to the second.
   - Day still spaced by its count: that way is spaced anew, `sp.day(n)[run]`. `even` stays on the kind of day and now means each way is spaced by its own count. No save change.
   - Otherwise (every freshly switched line): + adds in that way's widest gap and - takes the train whose neighbours are closest, as today.
   - Typing a number does the same for that way: 0 to 1,440.
   - - first takes back that way's own last +. `Mark::steps` becomes one stack per way holding that way's list only; `spaces()` covers an emptied way, so the stored flag goes. An Add, Remove, drag or typed number clears both stacks, as today.
   - `run` over 1, or run 1 on a one-way line, is refused like `add_daily_train`'s.
3. **Two boxes** (`ExactControls`). Rows in the left column:
   - `Daily trams`, with `5 trams needed` at the right end of that row (one number for the line)
   - `to Yitian Rd`, then - 243 + at the right end; `to Chiwei`, then - 245 +
   - `Weekends`, Same / Custom
   The names come from `depDirection(w, l, st, run)`, so a two-way loop reads "via X" as its tabs do. The rows go in the tabs' order (TrainTable.tsx:496), which `lineDrawnReversed` (game/northUp.ts) already gives. A long name is cut with an ellipsis, the stepper never shrinks. The column is 330 px, and full width on a phone, so the same rows serve both.
   One-way line or one-way loop: one box beside `Daily trams`, as now. Each stepper's label for screen readers is the direction.
4. **Weekends.** The boxes show and change the kind of day in view, as the one box does. Custom starts as a copy of weekdays.
5. **Old unequal lists** stay as they are; nothing runs on load. The boxes show 243 and 245. The line panel's row (`dailyCount`, schedule.tsx:334) keeps "243 and 245", in the boxes' order.
6. **Falls away:** `schedulePanel.dailyEachWay`, the box that opens empty, `oneCount` in SchedulePanel. Add, Remove and dragging don't change.

## Wording
No new strings. Reused: "Daily trams", "to {station}", "via {station}", "5 trams needed", "Weekends", "Same", "Custom". Removed in every language: "243 trams per day one way, 245 the other way", and the hover "Trams each way per day" on "Daily trams" (the boxes say it, and it is wrong on a one-way line).

## Checks
- Rust: switching levels an unequal line, trains needed no higher, a moved train kept; + and - on way 1 leave way 0 identical, even and not; + on way 0, + on way 1, - on way 0 takes back way 0's; custom weekend leaves weekdays alone; one-way line refuses run 1; an unequal save loads unchanged. About 35 test calls take the new argument: use a both-ways test helper.
- App: `trainPicks.test.ts` and `buildSound.test.ts`. Screenshots: long station names at 330 px and at 375 px phone width, a loop, a one-way line, German.
- Docs: ui-windows.md "Schedule panel", track-and-service.md "Exact daily trains". Size: about 60 lines of Rust, 40 of app, plus tests. Risk: low. Money, crowding and riders read the lists as they do for Add today. Astra can build it.

## From the check (12-30)
- `even` turns true for a kind of day only when all its ways are empty, as today; one emptied way doesn't, or the next + on the other way would
  wipe trains placed by hand. `steps` keeps its `(bool, Vec<u32>)`, so - after + gives the old state back (`t7587_plus_keeps_placed_trains_and_minus_takes_it_back`).
- Evening out on the switch: with no departure between the first and the last, drop the last one the player hasn't moved; with none left to drop, stay unequal. The loop always ends.
- `trainPicks.test.ts` drops its line on `schedulePanel.dailyTrainsTip`; `balloon_tests.rs` and `edit_table_tests.rs` take the new `run` argument.
- New tests in `daily.rs` cite `docs/track-and-service.md` "Exact daily trains".

## Production files
- `trainworld/sim/src/track/daily.rs`
- `trainworld/sim/src/track/wasm/schedule.rs`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/workers/protocolEdits.ts#EditOp`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx`
- `trainworld/app/src/ui/inspector/schedule.tsx`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-windows.md`
- `trainworld/app/src/game/trainPicks.test.ts`
- `trainworld/sim/src/track/wasm/balloon_tests.rs`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs`

## For the builder
The tree starts from T-8458's tip, which holds T-8454 too (neither on master yet): read `SchedulePanel.tsx` and `schedule.rs` as they are in the tree. The computer
is full: write everything first, then one Rust compile (`--min 2`) and the filters named above. Pictures of the panel on Anita's Shenzhen copy (Line 1, 243 and
245) at desktop and phone width: `artifacts/trainworld/review/t8461-desktop.png`, `t8461-phone.png`. An Opus review follows.
