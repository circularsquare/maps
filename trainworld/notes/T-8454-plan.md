# T-8454: Exact schedule changes work or say why

**Call made mid-build, 12-30 11:48 (orchestrator, to t8454):** Good work. An Opus review of your diff runs beside you; don't wait for it. Now the rest: module tests around schedule, daily, move_train and service; typecheck; buildSound.test.ts; checks/i18n.mjs; gates; the tree's WASM; then the game run on a copy of her save with the picture (artifacts/trainworld/review/t8454-exact.png, or scratch): on her tram line in Exact, a tram that left an hour ago moved twice, removed, one added by a click on the timetable and one on the chart, a refused one (same second) with its reason in the corner, and the hover over unequal counts. Say what the panel showed after each. Don't start T-8458 yet.

**Call made mid-build, 12-30 11:49 (orchestrator, to t8454):** You did right to stop: the full suite is not yours, and I don't lift that; it runs in the cloud on a pushed branch once your work is reviewed. Skip agent_cargo.py test --full wherever the brief names it. Run instead: agent_cargo.py test with one filter at a time for the modules you touched (schedule, daily, move_t, service), then typecheck, buildSound.test.ts, checks/i18n.mjs, gates, agent_cargo.py wasm, and the game run with its picture as I wrote before. The computer is full: wait for cores with checks/wait.mjs rather than stopping.

**Call made mid-build, 12-30 11:51 (orchestrator, to t8454):** The review is in: notes/T-8454-review.md on master (C:/Users/anita/projects/maps/trainworld/notes/T-8454-review.md). Mend all four before the game run. 1: the departures board inside the Exact window reads the stored timetable too (station_departures with the same one owner of the choice; the separate station window stays as it is). 2: Remove, and a second drag, use the landed second of a pending move, not the drawn one; one place decides which second a picked train has now, for +/-, drag and Remove alike. 3: a stepped time wraps inside the train's own local day, in trainMove.ts and TrainTable.tsx, so an own-weekends line looks in the right list. 4: + at 1,440 says dailyFull. Extend the test you have for 2 (move, then remove at once) and 3 (Friday 23:59, +1 twice, own weekends). In the game run add: +1 and Remove in quick succession, and the board beside the timetable after both.

**Call made mid-build, 12-30 12:38 (orchestrator, to t8454):** Good work, all four points are mended. The second review (C:/Users/anita/projects/maps/trainworld/notes/T-8454-review-2.md) found two faults and a minor one, all in the picked tram and the pending step. One rule covers them: the picked tram is found by its landed local second and its kind of day among the drawn trips, never by an exact game time, and a pending step lives only until its own answer, an undo, a redo or a refusal. (1) On a line with the same trains every day, 23:59 and +, or 0:00 and -, keeps the tram picked with its arrows and Remove. (2) + then Ctrl+Z before the redraw: the next + or Remove uses the time the tram has after the undo; no 'not in the timetable any more'. (3) A second tram moved while the first one's step is unanswered: keep both, one pending entry per tram, if that is no more code than the single one; otherwise refuse nothing silently and say in the report what happens. Then: trainMove.test.ts with a case for 1 and for 2, typecheck, gates, and one game run on her save copy with both, one picture review/t8454-midnight.png in artifacts/trainworld. No Rust change expected; if there is one, WASM and your filters again.

**Call made mid-build, 12-30 12:54 (orchestrator, to t8454):** Last one (C:/Users/anita/projects/maps/trainworld/notes/T-8454-review-3.md, one fault): + pressed twice quickly, with the table redrawing between the two answers, makes the arrows and Remove disappear for a moment, and a third click can pick another tram. The rule for the pick: look among the drawn trips for the newest landed time first, then the one before it, then m.at; a pick is dropped only when none of them is drawn after the last answer. Write it as one lookup, no extra flag. Add the redraw between two steps to trainMove.test.ts (answer 1, redraw, answer 2, redraw). Then that test, typecheck and gates; no game run, no Rust. Your tree is committed (831496f6f) and t8458 builds on it in its own tree, so keep the change in trainMove.ts and TrainTable.tsx small.

On tree t8314's code, which lands first (line numbers are its). Sim and app (Astra). T-8458 (its own plan) draws the reasons in the window; either order, both before the next update.
**What happens now** (her save, build c20035e68). An edit keeps the old pattern for departures before it (`service/eras.rs` `note_line_era`), and the table and chart read that. A tram that already left stays drawn at its old time: the first change is stored but not seen, the next looks for the old time and is refused. Trams ahead of now work. Replaying 40 of her clicks gave the game's 40 answers. Every Exact line has it since c31c15ff7 (Dec 1), the live 0.5.2.1 too (read, not run).
Scripts in `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8454/`: `prove.mjs [line]`, `replay.mjs`, `counts.mjs`, `equal.mjs`, `whole.mjs`. First reader: `notes/anita-exact-schedule-1230.md`.
**Rule:** the schedule window draws an Exact line's stored timetable, so every train drawn can be edited and every edit shows. A refused edit says why. Only a change makes the change sound.
## The fix
1. **Stored timetable.** In `service.rs`, `run_deps_with` and `line_window_as` take one enum for `plain` and `for_floor`: `Ran` (today's), `Plain`, `Floor`, `Stored`. `Stored`: no eras, no `shifts`, the line's calendar, each train's own timing variant. New `Service::line_trips_stored`. (`line_trips_plain` won't do: it drops the variants.)
2. **One owner.** `TrackApi::line_trips` (`wasm/service.rs`) reads `Stored` when `net.daily_of(line)` is set, else `Ran`. That covers the table, chart, other lines, group view and meeting marks (`TrainTable.tsx`, `MareyChart.tsx`) with no app change; `bridge.ts` (checks) follows. Map trains, riders and money call `Service` directly and don't change.
3. **Exact match.** One `DailySchedule::find(row, run, sec)` (binary search) replaces all three 2 s searches: `remove_daily_train`, `moved_daily`, the Exact branch of `move_op`. Safe: typed, stepped and dragged times are whole seconds, and 11,805 departures on 29 Exact lines in three saves were each exactly a stored one (`whole.mjs`).
4. **One way to move.** The Exact branch leaves `move_op`. `TrackApi::move_train` on an Exact line works out the day kind (`row_at(dep)` with own weekends, else weekdays) and the second, and calls `moved_daily`, now `Result<DailySchedule, Issue>`. `moved_daily_fleet` still answers empty on a refusal. `move_refusal` is empty on an Exact line, so the worker sends the issue.
5. **Reasons.** New `Issue::DailyTaken { line, sec }` (kind `DailyTaken:<local second>`), `DailyFull { line }`, `DailyGone { line }`. Add: full, then taken. Move: gone, then taken. Remove: gone. `LineSchedule` stays for what the app never sends, with the general text; short periods and t8314's stop times are among them, as their boxes refuse first. `trainMove.ts` `send` passes `quiet = !m.exact` to `edit(...)`, so a refused Exact step says its reason the usual way; Simple keeps its hover and knock. `issues.ts` takes the vehicle from `buys`: `editTraits.ts` `moveTrain` becomes `{ ...SERVICE, ...TRAINS }`, or a tram would be called a train. `exactTimeText`'s formatting moves to `game/format.ts` for both.
6. **No change, no sound.** Each `return 0` for "nothing changed" in the Exact setters and `move_train` becomes `self.noop()`; their cases in `clockEdits.ts` answer `noop: r === 0 && a.last_noop()`. `noop` goes on the `edited` message and `EditAnswer`, and `afterEditSound` returns on it. Simple's setters are left: their boxes hold a pending value.
7. **Count hover:** `ExactControls` passes `type.tip` to its Stepper when the counts differ. Equal: as now.
8. **Add tram, on the timetable too.** While the button is armed ("Click chart to place"), a click on the timetable's time area silently picks a train. It adds the tram at that time instead, by the formula `TrainTable.tsx` already has for the chart's scale; the button's text stays.
9. **Recording:** refused edits are in it, without the reason. `clockClient.ts:961` adds the first 3 `issues` to a refused `clock-answer`; `diag_report.mjs` prints `refused: <kinds>` under that edit.

**Strings** (each with "train" for trains, and a `context.json` note). Removed, in `en.json` and in every other language's messages and sources files (`checks/i18n.mjs` faults on leftovers): `issues.lineSchedule` "Trains per hour cannot be negative." New: `issues.scheduleChange` "That schedule change didn't work." `issues.dailyTaken` "A tram already leaves at {time}." `issues.dailyFull` "Can't add more than 1,440 trams each way per day." `issues.dailyGone` "That tram is not in the timetable any more." `schedulePanel.dailyEachWay` "243 trams per day one way, 241 the other way" (Anita's words, singular for 1). Changelog: one bug item.
**What can go wrong for a player**
- Past hours show the timetable, not what ran. A Simple line drawn beside it still shows what ran, so a meeting marked in past hours can be with a train that ran differently. Accepted. A new stop time shows on past hours too.
- Just switched from Simple: departures no train could make stop being drawn. Right.
- The map runs trains already on their way to the end as before, so it can differ from the window for one trip.
- Pressing + again before the redraw: `trainMove.ts` already sends the time as stepped, so the exact match holds.
- Unseen edits bought trams (needed went 2 to 5 in her last session). Nothing to convert: those timetables are valid, and the trams are now drawn and can be removed.
- The station timetable window still shows past hours as they ran. It has no edits. Left alone.

**Tests.** Rust, `wasm/move_tests.rs`: an Exact line at 12:19; on a train that left an hour ago +1 min twice and remove, then add one, drag it, remove it. Each answers 0, and after each `line_trips` over the day equals `line_daily_deps`, both ways; again with own weekends. (Today it fails at the second +1.) Trips on the map for trains already running are unchanged; each new issue once; a move to the same time is `last_noop`. `buildSound.test.ts`: a `noop` answer is silent. `agent_cargo.py test`, typecheck, `checks/i18n.mjs`, one game run on `Downloads/trainsworld-hong-kong-day-18.save` with a screenshot. The new tests cite `track-and-service.md` "Exact daily trains" and the schedule part of `ui-windows.md`. A test that relied on the 2 s is reported, not loosened. Track rules: no row touched.
## Production files
- `trainworld/sim/src/track/service.rs`
- `trainworld/sim/src/track/daily.rs`
- `trainworld/sim/src/track/move_train.rs`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/service.rs`
- `trainworld/sim/src/track/wasm/schedule.rs`
- `trainworld/sim/src/track/wasm/move_tests.rs`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/game/trainMove.ts`
- `trainworld/app/src/game/issues.ts`
- `trainworld/app/src/workers/editTraits.ts`
- `trainworld/app/src/game/format.ts`
- `trainworld/app/src/map/buildSound.ts`
- `trainworld/app/src/map/buildSound.test.ts`
- `trainworld/app/src/ui/inspector/TrainMove.tsx`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx`
- `trainworld/app/src/ui/inspector/TrainTable.tsx`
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
- `trainworld/tools/diag_report.mjs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-windows.md`
## Not in it: Anita decides
**Equal counts on entering Exact.** 14 of 41 two-way lines in three saves start unequal, by 1 to 3 (hers started 243/243).
- Where: the end of `DailySchedule::from_lattice`, each kind of day by itself, about 10 lines and a Rust test.
- Taking from the longer way: no extra train on any of the 14, 1 to 3 departures fewer. Adding to the shorter way: one more train on 4 of the 14.
- Lines already on Exact stay as they are. Typing a number already makes both ways equal, but the box is blank when they differ: filling it is a smaller step.

**Each way by itself.** The stored lists are already separate; + and - and a typed number change both.
- Needs: a direction on `step`, `set_count`, their two WASM calls and two edit messages, and two steppers with the direction's name.
- To decide: whether changing one way of an evenly spaced day respaces that way or ends even spacing. - also takes back the last +, so that memory would be kept per way.
