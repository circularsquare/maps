# T-8314 — Stop times in Exact

**Call made mid-build, 12-30 07:32 (orchestrator, to t8314):** T-8290 isn't landing: you needn't keep out of its lines any more.

**Call made mid-build, 12-30 07:50 (orchestrator, to t8314):** Good. An Opus review runs beside you; its points come as a message, so keep the code still where you can. Your part now: WASM of your tree, typecheck, app tests of the changed files, gates, the Rust tests of the changed modules (the landing runs --full), then one game run on a copy of a held save with an Exact line: set a longer stop time at one stop, see the departures, the train count and the timetable chart follow; a stop time on a stop the line calls at twice; undo and redo; save, reload, still there; switch to Simple and back (the question names stop times). Two pictures, light and dark, of the editor. If the save has long trips and packs are refused, set TW_PACKS to the freeze 20261230-041116. Then run edit-work.mjs on your tree, typical, and report.

**Call made mid-build, 12-30 07:53 (orchestrator, to t8314):** The Opus review is in: C:/Users/anita/projects/maps/trainworld/notes/T-8314-review.md. The model is right; mend these, each checked in the code first: 1. The box must read what it shows: 5min, 4min 30s and the units of all languages (DURATION_UNITS), beside 5m, 5:00 and 300. A bare number stays what it is today. Text it can't read: say so at the box in the place of the 'at least' message, with a string that exists if one fits, otherwise propose one in the style of docs/text-style.md. 2. An upper limit: 1 hour, one constant, checked in set_stop_time, Op::StopTime and the loader. Typed more: a message like the lower one ('Trains can stand here for at most {time}.' and the same for trams; propose better if you see it). A file with more is read as 1 hour. Say in the report what run_day costs at 1 hour on every stop of a long line with 288 departures. 3. keep_role: a new return stop must not inherit a time (clear stop_s for j == 0 on open lines). Test: A-B-C with 4 minutes at B, C taken off and put back. 4. The minor one: closing an open line into a loop keeps a visit's time whether or not its platform was picked by hand. Tests for 1 to 3 by extending yours. Then the checks and the game run I listed, with the box typed as a player would (5min, Enter).

**Call made mid-build, 12-30 08:17 (orchestrator, to t8314):** The mends are right, thank you. Three things are left; cause before change for each, by reading first: 1. exact_daily_fleet_counts_each_slot_trip (daily.rs:919): what did it get instead of 210 s more? Follow B's stop time from set_stop_time to the round trip. If a train at B already waits longer than 30 s in that scene (a hold, a platform wait, the 'before changed waits' in the plan), the longer stop rightly eats that wait and the scene is the wrong one for this number: say so and pick a stop with no wait. If not, a reader is missed: mend that. Never just change the expected number. 2. The blank timetable chart: is it blank on master too for the same line switched to Exact with 288 departures (your tree with no stop time set is a good stand-in)? If yes it isn't yours: say so with the picture and go on. If only with a stop time, find the reader. 3. Then the browser part left over: undo, redo, reload, the question when switching to Simple, two pictures of the editor, light and dark. One game run, a second only if a mend needs it. Then edit-work.mjs, typical. The landing runs the full Rust.

**Call made mid-build, 12-30 08:33 (orchestrator, to t8314):** Opus checked your mends (C:/Users/anita/projects/maps/trainworld/notes/T-8314-review-2.md): all right but one, and the 718 s hold is right too. Mend: runs.rs:747-752, turning a two-way loop line's other end gives lap 1 the time set on lap 0, since the search takes the first match in old.concat(). Search the old run 1 before run 0 for lap 1, and test it: different times on each lap at the same station, then turn_end; an unset stop stays unset. Also a test that Op::StopTime itself refuses over an hour. An agent is trying your tree's page right now for the browser part (scratch/looks132): don't rebuild the WASM or restart its page; do those after it is done, I write you. Then report.

**Call made mid-build, 12-30 08:37 (orchestrator, answering t8314's question 1):** Changed modules and check here, as you recommend; the landing runs --full on GitHub. If the browser look isn't through when you are done, report; I resume you with what it found. Question: "TW_WORKER_REVIEW_PENDING is still set and agent_cargo refuses test --full until review, while the resume footer requests it. Should I run the changed-module tests and check here and leave --full to landing as in your earlier message, or wait for a session cleared for --full? I recommend changed modules and check here. I will hold WASM and browser work until your all-clear."

**Call made mid-build, 12-30 08:59 (orchestrator, answering t8314's question 2):** Yes, the rotation: one shared function with reclose_laps, so a stop keeps its platform and its stop time whichever stop comes first. It must also hold for a line without stop times: the platforms of the existing turn_end and flip tests stay as they are, except where the old result was the wrong platform; list each such change old and new. Test: two turns in a row give back the line you started with (stops, platforms, times). Question: "The second turn test showed lap 0 B gets 90 instead of 240 too. Turning at B changes the first stop from A to B. autofill spends the old first B on the departure, then looks only at the old closing A for the closing B and falls through to lap 1. I propose rotating the old lap 0 to the new first stop before autofill for a second turn, with the same rotation as reclose_laps, so both copies belong to B. Alternative: patch the closing time after autofill, which leaves the platform wrong. May I use the rotation?"

**Call made mid-build, 12-30 08:59 (orchestrator, answering t8314's question 3):** Yes, that is the intended test: rotate A to B and back with the shared helper, compare both complete runs, and undo of the second turn_end gives the original runs. Question: "turn_offers accepts a closed line only while it is a balloon, and the second turn_end makes a barbell, so another turn_end cannot reverse it. For the round trip I propose rotating the originals A to B and back with the shared helper and comparing both complete runs, plus undo of the second turn_end restoring the original runs. Is that the intended test?"

**Call made mid-build, 12-30 09:42 (orchestrator, to t8314):** Well done on the shared rotation. All clear for WASM: the look agent works in another tree now and comes to yours after you. Do now, one at a time, each with its own claim: refreshed WASM, typecheck, held saves, typical edit-work, then the big one. Take no pictures. The blank chart is a separate task (T-8444). Then report Fate: done, with the edit-work verdicts.

**Call made mid-build, 12-30 09:46 (orchestrator, to t8314):** Third review (C:/Users/anita/projects/maps/trainworld/notes/T-8314-review-3.md): everything passes but one new fault, mend it before your closing checks go on (they have to be made on the mended code). runs.rs:808 clears the departure copy's stop time only when the old line was open. A two-way line turned at its far end only, A-B-M-K-M-B-A, B 4 min outbound and 90 s on the return; take A off, add A again: outbound B now gets 90 s. General rule: a departure copy never carries a time to another visit, so on a closed lap too the copy's time is cleared when a later visit in the new order takes the closing stop. Not every j == 0: an opened loop's slice (:803) starts at a real arrival. Add the case to the existing turn test. Also name in your report that turning a loop's other end now keeps each lap's own picked platforms, where master copied lap 0's.

**Call made mid-build, 12-30 09:56 (orchestrator, answering t8314's question 1):** Yes, mend it here, in the one shared helper: the caller says which stop is the new start (by node for turn_data, by serves for reclose_laps), no second helper. It also brings back the picked platform master loses there. Add one assertion to the existing turn test, no new test. Name it in the report. Question: "Review 3 mentions one additional loss on a stand-in station when turning the other end: t.stops[0] is a physical node while rotate_lap compares serves. Should I also mend that by matching node for turn_data and serves for reclose_laps with one shared rotation helper, or leave the stand-in case to a separate task? I recommend the small fix if you want it covered here."

**Call made mid-build, 12-30 09:57 (orchestrator, answering t8314's question 2):** Then leave the stand-in case out: it needs a patch after the fill for something rare (a loop's other end turned at a stand-in station), and master loses the platform there too. Take back what you wrote for it, name it in your report in one line, and go on with the mend of review 3 and the closing checks. Question: "Rotation by node alone cannot restore a stand-in: autofill at runs.rs:843 then matches by serves and node while t.stops is physical nodes. For second turns I propose after rotating by node, use the rotated station as the first and last visit of lap 0 after autofill where its node matches the new start. Or allow autofill to match by node on second turns only. I recommend the former to keep the change local to turn_data. Which do you prefer?"

**Call made mid-build, 12-30 10:10 (orchestrator, to t8314):** The look agent tried the stop time box: all works (fleet, two visits, undo, copy, Simple question, trams). Two small things while you are at the closing checks: a message under the first of two boxes stands against the second row: put it directly under its own box, with the space after it; and the button in the Simple question says 'Drop train changes' ('Drop tram changes') though it drops stop times too: make it 'Drop changes' for both, one string, and list it old -> new. No new game run for these.

**Call made mid-build, 12-30 10:14 (orchestrator, answering t8314's question 3):** Yes: both expectations to the new wording, both assertions kept, one plain key for the button. Question: "trainPicks.test.ts checks both old strings literally. May I update these two expectations to the approved new wording Your moved, added and removed [trains or trams] and your stop times will be lost. and Drop changes, keeping both assertions? I recommend yes, keeping the vehicle wording check on the question and using one plain new key for the button."

**Call made mid-build, 12-30 10:39 (orchestrator, answering t8314's question 4):** Good check. Leave the new pins alone; no pin of yours changes for this. But measure on today's code: edit-work against a master that has T-8370 and T-8204 would mix their work with yours. So start no edit-work now (stop one of your own if it is running), report 'Code written' with what passed and those two pins named, and stop. I rebase the tree and resume you for WASM, held saves (both must then pass) and the two edit-work runs. Question: "Held landing now has exactly two differences on L35 Line 31 in Helsinki days 99 and 121. Both references were repinned at 13:54 UTC for the new crossover route. This tree predates T-8370 and T-8204, and passed before the repin. Current master WASM passes both. I recommend leaving the new pins intact and the rebase to landing, then reporting done with the base difference disclosed after both edit-work runs. Or do you need a rebase from your side first?"

**Call made mid-build, 12-30 10:40 (orchestrator, to t8314):** The tree is on today's master (3a541f2b3), no conflicts. Now: agent_cargo.py check, WASM, typecheck, held-saves (all 12 must pass, the two Helsinki pins too; if one doesn't, stop and report it with what each side gives, no repin), then edit-work --saves typical, then --saves big, each with its own claim. No game run and no cargo while check-smoke-36668 is still in cores.py list: that one holds up a build Anita waits for. The full Rust suite on this commit runs in the cloud. Report with both verdicts; Fate: done.

**Call made mid-build, 12-30 10:42 (orchestrator, to t8314):** Review 4 passes the code (trainworld/notes/T-8314-review-4.md). One mend, no Rust: schedulePanel.dropTrainChanges is still in the 15 translations and their sources, which smoke refuses: node trainworld/checks/l10n.mjs drop schedulePanel.dropTrainChanges. And see that the message under the box has the red of the other field errors (its class 'bad' may have no rule there): use the class the other fields use. Then on with held saves and edit-work; WASM stays as it is.

**Call made mid-build, 12-30 10:57 (orchestrator, to t8314):** For your information: master between f0a7ff819 and a fix now on its way can't load app/vite.config.ts (import.meta.glob is not a function), so app tests, Vite and game pages fail in a tree that has it. Not your fault and not yours to fix. Do what doesn't need the app; if only app checks are left, report 'Code written' naming them, and I resume you after the fix.

## Simplest model

Store `stop_s: Option<u32>` once on the arriving `RunStop`. The stop already belongs to a direction and follows the player's edits. No station lookup, saved visit numbers, matching after reroutes or second timetable. `trainworld/sim/src/track/runs.rs:66–80,213–230`.

A train stands for the longer of its normal stop time and the player's time. Passing waits come on top. Untouched stops keep today's times. `trainworld/notes/T-8314-design.md:22–27,45`.

## Order and scope

- Land T-7791 first. Use its schedule window and separate arrival and departure times, including the destination period's profile. Recheck its merged files before briefing. `trainworld/TASKS.md:419,430–432`, `trainworld/notes/T-7791-plan.md:27–46`.
- Include trains and trams in Exact. Exclude buses, ferries, cable cars, waypoints, passed stations and reversals.
- With T-8203, read `Network::mode` and its app value. Until then, read `daily_of`, `line_holds_track` and the actual line type in Rust, `lineDaily`, `charted` and `holdsTrack(lineSt.type)` in the app. Apply the same eligibility on writes and loads. Never infer mode from size or speed. `trainworld/sim/src/track/net/edit.rs:165–178`, `trainworld/app/src/ui/inspector/SchedulePanel.tsx:417–423`, `trainworld/notes/T-8203-plan.md:17–18`.

## Stops, edits and saves

- One value per arriving visit covers every train, period, weekday and weekend. Two directions or two visits can have different times. A shared end has one arrival. Read `Circuit::arriving` and edit through `Circuit::change_stop`. `trainworld/sim/src/track/circuit.rs:165–177,309–320`.
- Entering the normal time clears the choice. Keep a saved choice through train-type changes and apply the current normal minimum.
- Carry the visit through platform moves, reroutes, reordering and swapping ends. New visits, including a new return stop, start unset. Removing and adding again starts fresh. Preserve the arriving choice when sharing ends. `trainworld/sim/src/track/runs.rs:183–189,647–669,704–731`, `trainworld/sim/src/track/ring.rs:146–151`, `trainworld/sim/src/track/circuit.rs:115–130`.
- Add `Op::StopTime { id, run, stop, stop_s }`. Validate the arriving visit, record its previous value as the inverse and classify it as a service edit. `op_lines` returns `Some(vec![*id])`. Never use `Op::Line` for this edit. `trainworld/sim/src/track/world.rs:104`, `trainworld/sim/src/track/world/ops.rs:22–29`, `trainworld/sim/src/track/world/history.rs:111–118`.
- Rebuild the edited line's free profile and platform use. Settle only that line and its platform-sharing group through the existing scope. Include changed visit stands in `timed` so `FirstCome` sees them. No rerouting or work per keystroke. `trainworld/sim/src/track/world/history.rs:1729`, `trainworld/sim/src/track/world/settle.rs:275–287,389–408`.
- Copy and paste into Simple clear all choices on the new line alone. Confirming Simple clears them with the daily schedule in one undoable edit. Undo and redo restore choices, departures and money together. `trainworld/sim/src/track/wasm/lines.rs:265–306`, `trainworld/sim/src/track/wasm/copy.rs:325`, `trainworld/sim/src/track/world/ops.rs:810–842,873–877`.
- Add flag 64 and optional seconds after the existing `LRS1` fields. Absent means unset. Reject malformed values and unknown bits. Read Exact status from `LEX1` before placing runs. Older saves and migrated stops start unset. `trainworld/sim/src/track/save/blocks/late.rs:240–299,388–394`, `trainworld/sim/src/track/save.rs:418–431`.
- Add `T-8314.level`. BASE 59 plus 69 files gives 128 today, hence 129 if landed next. Let the build count intervening changes. Older builds refuse the newer save intact. `trainworld/sim/src/track/save.rs:439–448`, `trainworld/app/src/workers/saveFile.ts:409–416,673–683`.

## Running times, platforms and riders

- Carry effective seconds through served visits before grouping repeats. Use each visit's time in free, held and varied profiles. Sum scheduled seconds for the inspector, keeping passing holds under delay. Leave bus and ferry calculations alone. `trainworld/sim/src/track/service/build.rs:385–458,491,660,775,870–877`, `trainworld/sim/src/track/wasm.rs:718–730`.
- Reversals keep their turnaround. A continuing end stands once for the longer of its present stand and the player's time. Use one shared calculation for the least time it must stand. A moved train or early departure cannot eat into the player's time. `trainworld/sim/src/track/service.rs:672,722–735,1399`, `trainworld/sim/src/track/timing.rs:571,652,727,877`, `trainworld/sim/src/track/gap_pass.rs:699`, `trainworld/sim/src/track/move_train.rs:139`.
- Charge the arriving platform for the whole stand and its usual margin, including revisits and continuing ends. If the timetable no longer fits, keep its Exact departures. The map's capacity gauge turns red and hovering shows `>100%`, trains per hour against capacity and any wait. `trainworld/sim/src/track/capacity.rs:461–504`, `trainworld/docs/track-and-service.md:1688,1744–1754`.
- Work out room for an extra passing wait from the actual stand. Keep the existing headway less `max(stand + 30 s, 60 s)` and the faster train's allowance. `trainworld/sim/src/track/overtake.rs:531,565–570`, `trainworld/sim/src/track/timing.rs:1271–1281`.
- Include visit times in profile and timing comparisons. Moving equal seconds between stops can leave the trip length unchanged. `trainworld/sim/src/track/service/build.rs:840–853`, `trainworld/sim/src/track/timing.rs:109–124,203–239`, `trainworld/sim/src/track/gap_pass.rs:545–564`.
- Keep origin departures and count rules. Recalculate period assignment, downstream gaps, returns, empty runs and fleet. Show the larger weekday/weekend fleet and charge purchases before leaving the panel. `trainworld/docs/track-and-service.md:2483–2503`.
- Through riders get the longer stop from departure minus arrival. Boarding and alighting riders pay it only where they ride through. Export both closing stands from the simulation and carry `onS` as a pair through demand, one per arriving run. `trainworld/sim/src/track/wasm/snapshot.rs:409`, `trainworld/app/src/workers/clockDemand.ts:502–507,542–560`, `trainworld/app/src/workers/demandPack.ts:177–178`.

## Window and player text

- Add **Stop time** beside each eligible visit in Exact. Show the effective time. Accept a duration, commit once on Enter or blur and cancel on Escape. Reuse duration formatting and the fleet figure. `trainworld/app/src/ui/inspector/SchedulePanel.tsx:262–296,334–345`.
- Refresh the chart, map, passing previews, meeting suggestions and conflicts from the new profiles. Keep opposing single-track waits drawing-only. `trainworld/app/src/ui/inspector/MareyChart.tsx:108–136,218–232`, `trainworld/app/src/map/trainGuard.ts:172–185`.
- Below normal → “Trains need at least {time} here.” / “Trams need at least {time} here.”
- Leaving Exact → “Your moved, added and removed trains and your stop times will be lost.” Use “trams” for trams. Keep “Drop train changes”, “Drop tram changes” and “Stay”. `trainworld/app/src/i18n/messages/en.json:2236–2249`.

## Rule with her yes (12-29, a-2026-12-29-49)

R95 old → new, `trainworld/docs/track-rules.md:145,191`, landing with `--rules-ok`.

“At an end where trains carry on without reversing, they wait the normal stop time and the platform counts them as stopping there.” → “At an end where trains carry on without reversing, they wait the normal stop time, or the longer one you set, and the platform counts them as stopping there.” (the orchestrator's wording: the old row with only the changed words added)

Keep R18, R49, R44, R24, R25, R67, R71, R28, R35 and R102. Preserve R21, R100, R61 and R117. `trainworld/docs/track-rules.md:78,103–115,128–129,140,144–145,163,173`.

## Production files
- `trainworld/sim/save-levels/T-8314.level`
- `trainworld/sim/src/track/runs.rs`
- `trainworld/sim/src/track/ring.rs`
- `trainworld/sim/src/track/circuit.rs`
- `trainworld/sim/src/track/save/blocks/late.rs`
- `trainworld/sim/src/track/save/migrate_runs.rs`
- `trainworld/sim/src/track/service.rs`
- `trainworld/sim/src/track/service/build.rs`
- `trainworld/sim/src/track/capacity.rs`
- `trainworld/sim/src/track/overtake.rs`
- `trainworld/sim/src/track/timing.rs`
- `trainworld/sim/src/track/gap_pass.rs`
- `trainworld/sim/src/track/move_train.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/lines.rs`
- `trainworld/sim/src/track/wasm/copy.rs`
- `trainworld/sim/src/track/wasm/stopchip.rs`
- `trainworld/sim/src/track/wasm/schedule.rs`
- `trainworld/sim/src/track/wasm/snapshot.rs`
- `trainworld/sim/src/track/world.rs`
- `trainworld/sim/src/track/world/ops.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/world/settle.rs`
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

## Landings and tests

Estimate 650–900 production lines. Land storage, saves and undo first, then service and riders, then the editor, text and docs. Recheck against merged T-7791, whose final implementation I could not verify.

- Three new Rust tests only. R71 `t8314_repeat_and_one_way` in `trainworld/sim/src/track/wasm/plats_tests.rs` (also fix the literal at :941). R95 `t8314_continuing_end_and_platform` and `t8314_two_closing_stands` in `trainworld/sim/src/track/wasm/balloon_tests.rs`. Fill the three available slots. `trainworld/checks/track-rules.mjs:104–109`.
- Extend `t6029_one_way_keeps_picked_platform` for moves, swaps, reroutes and removal (`trainworld/sim/src/track/runs_tests.rs:1351`), `t7883_what_a_cable_refuses` for mode checks (`trainworld/sim/src/track/wasm/edit_table_tests.rs:1280`) and `t7203_copy_and_construct_on_full_track_keep_the_first_lines_trains` for copying and pasting (`trainworld/sim/src/track/wasm/t1071_tests.rs:1060`).
- Extend `exact_daily_save_roundtrip_and_fleet` for old saves, Simple and undo, `exact_daily_ignores_timed_partner_and_stored_moves` for equal totals and sharing scope, `exact_daily_fleet_counts_each_slot_trip` and `exact_daily_draws_no_more_than_it_bought` for fleet, periods and overload. `trainworld/sim/src/track/daily.rs:554,851–905,922`.
- Extend `t6855_an_open_line_carries_riders_through_a_carry_on_end_only` for through riders (`trainworld/sim/src/track/boarding/tests.rs:417`).
- Add `stop time refreshes meeting` and `stop time commits once` in `trainworld/app/src/ui/inspector/stopTime.test.ts`. Above each put `// docs/track-and-service.md "Scheduling"` and document the feature under that heading at `trainworld/docs/track-and-service.md:2230,2478`.

## Commands and acceptance

Budget rows by landing are **Trip figures, sim** for capacity and **App logic** for the editor. Use **Edit speed** for the scoped-work comparison. No timed benchmark or worker figure diff. `trainworld/CLAUDE.md:114–128`. Commands from the tree root, using tree name `t8314`, per `trainworld/tools/worker_allowlist.py:294–295,497–499,585–602,852–853`.

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npx --prefix trainworld/app tsc --noEmit`
- `npm run test:ts --prefix trainworld/app src/ui/inspector/stopTime.test.ts`
- `node trainworld/checks/edit-work.mjs t8314 --saves typical` then `node trainworld/checks/edit-work.mjs t8314 --saves big` once each. Report the comparison with master and verify the stop edit separately leaves unrelated lines untouched.
- `node trainworld/checks/play.mjs do 'see.panel()'` and `node trainworld/checks/play.mjs do 'wait.final()'` in the worker's game. Use `four_track()` with Local A–B–C and Express A–C (`trainworld/docs/test-scenes.md:34`). If it doesn't reproduce in two runs, stop and report the shape needed.
- Master baseline from source, `trainworld/checks/t3556-play.mjs:141–143`, expects Simple counts `3 2 2` and headways in minutes. A previous Chromium pass is recorded at `trainworld/notes/T-3705.md:50`. Current master result unverified in this read-only review.
- Done when changing B from 30 seconds to four minutes adds 210 seconds before changed waits, the express can pass, overload shows normally, and fleet, riders, drawing, reload and undo agree. Untouched lines retain their figures.
- `venv/Scripts/python.exe trainworld/tools/changelog.py add "In Exact, set how long trains stand at each stop." --area scheduling --task T-8314 --by t8314` (`trainworld/docs/changelog-style.md:9–12`).

VERDICT: PASS — one stored time per arriving visit. R95 has her yes (12-29).
