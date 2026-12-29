VERDICT: simplest

1. Simplest model: stores only the existing Exact departure time through `move_daily_train` ([schedule.rs]); meetings follow from the two trains' times and tracks with no saved pairs, station assignments, repair passes, or old-save fallback ([T-7791-plan.md], [T-7791-plan.md]).
   - rule: When you drag a train on the timetable chart in Exact mode, it snaps to the nearest 15-second departure that lets it meet an opposing train at a station with separate built tracks without creating another single-track conflict, while keeping free dragging outside the snap distance; exceptions: reversals withhold an uncertain snap without refusing the move — keep (avoids false snaps where reversal admission is complex, [T-7791-plan.md]).

2. edit time ok
   - Leaves departure writing, save format, capacity, demand, and fleet untouched ([T-7791-plan.md]). Any new simulation query is a read-only chart query (`POLL_READS`, [clockClient.ts]) run only when the timetable chart is open, grouped once per chart answer rather than per pointer move ([T-7791-plan.md]).

3. derived state: none
   - Reuses `TrainGuard`'s existing `singleOn` / `singleSpan` ([trainGuard.ts], [trainGuard.ts]), shares `TrainTable`'s local 15-second rounding ([TrainTable.tsx]), and queries the simulation rather than reconstructing station tracks or destination period profiles in the UI ([T-7791-plan.md]). Eligible ranges and conflicts are memoized per chart query answer in [MareyChart.tsx].

4. visible: as asked
   - Matches Anita's approved design ([timetables-with-passing-design.md]) and December 29 approval ([asks-log.jsonl], [asks-log.jsonl]).

5. limits: ok
   - No fixed speed/memory thresholds, no removed penalties or limits, and no new or rewritten track rule rows ([T-7791-plan.md]); preserves `a_line_alone_on_single_track_does_not_queue_against_itself` ([capacity/tests.rs]).

6. gaps: three small plan fixes needed before launch
   - **Track test count / docs headings:** `checks/track-rules.mjs` forbids adding unnamed `#[test]` functions under `sim/src/track/` ([track-rules.md]). State that any new Rust test for the simulation query or `single_loop()` either extends [daily.rs] or is named in `R61` ([track-rules.md], currently 3 of 5 tests). For new non-track tests (`mareyMeet` / [networkEval.test.ts]), name the docs headings their comments will cite (`docs/ui-inspectors.md` "The timetable chart", `docs/track-and-service.md` "Exact daily trains").
   - **Worker commands:** [T-7791-plan.md] describes checks in prose; spell out the allowlisted commands (`npm run typecheck`, `npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts` and the new `mareyMeet` test, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test ...`, `node trainworld/checks/play.mjs ...`, per [worker_allowlist.py]). These fit the App logic / sim budget rows ([CLAUDE.md]).
   - **Minor citation drift:** [T-7791-plan.md] cites `TASKS.md:381–384`, but T-7791 is at [TASKS.md] (`381–383` is T-8252). All other checked master citations, `single_loop()` ([test-scenes.md]), `scheduling` changelog area ([changelog-style.md]), and callers of `TrainGuard` / `onDragMove` match.

## Goals

- T-7791 has no goal tag in [TASKS.md].
- goals: none further away (no track/station rules or refusals, no save format changes, no capacity/demand/load-time changes; checked against [GOALS.md]).

CHECK: PASS WITH FIXES
