VERDICT: simplest

1. Simplest model:
   - `Service::hand_over` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1324-L1325)) already sets `trips[w].end = t.draw` whenever `trips[w].next = Some(t.draw)`, and no later code modifies `t.end` when `t.next.is_some()`.
   - Replacing the redundant fourth float in `TrackApi::trips` / `trips_whole` ([wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L138-L162)) with the next trip's profile index (or `NaN`) stores the pairing once at the source, removes the duplicated direction guesses across `followTrain`, `TrainGuard.nextOf`, `trainStands`, and `assignBays`, and keeps no old path or fallback.

2. edit time ok
   - No whole-world scan, skipped cache, or whole-save work per edit or preview.
   - `nextTrip` builds one `WeakMap` index per immutable trip buffer (like `tripsByLine` in [profiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/profiles.ts#L43-L60)), deleting `TrainGuard.nextIndex` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L717-L721)), `tripAt` ([boarding.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L308-L310)), and `byRun` ([terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L400-L401)).

3. derived state: none
   - The `WeakMap` index in `nextTrip` is keyed by the immutable `Float32Array` trip buffer and dies with it; nothing needs refreshing or dropping after edits.

4. visible: as asked
   - Every visible change fixes the reported loop-handover fault (followed train direction on two-way/one-way loops, late-train handover on two-way loops, standing-train boarding display at stop 0), and the unasked riders-emptying visual is deferred to a separate task.

5. limits: ok
   - No fixed speed or memory thresholds, no removed penalties, rules, refusals, or test limits, and 0 track rule rows added or rewritten.

6. gaps: one minor gate gap for the new TS test file
   - **Fix needed:** [trainFollow.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.test.ts) is a new file matching `pointerFile` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L189), so `gates.mjs` (`unpointedNewTests` at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L198-L205)) requires a top-of-file comment pointing to a docs heading (e.g. `// docs/track-and-service.md "Trains on a running line"`). The plan specifies this comment for `handover_tests.rs` (already exempt under `UNKEYED` at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L153)) but omits it for `trainFollow.test.ts`.
   - **Verified:**
     - All readers of `nexts`, `tripNexts`, `nextIndex`, `trainStands`, `assignBays`, `trips`, `trips_whole`, and `line_trips` match the plan's table; `t1071_tests.rs:45,57`, `blueprint_tests.rs:313-316`, `scope_tests.rs:63`, `trip_memo.rs:158`, `edit_fuzz.rs:515`, and `clockBays.ts` stay valid.
     - All Done commands (`agent_cargo.py test|wasm`, `npm run check`, `npm run test:ts`, `play.mjs`, `gates.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L306) and fit the App logic + Rust tests budget; `--area track --fix` is valid in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58).
     - `ring_fixture`, `balloon_fixture`, and `headway_line` exist in [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L174), [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L2078), and [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L2201); the edit steps in [t2981-oneway.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2981-oneway.mjs#L109-L136) exist, no existing game check is run, and the 2-run stop instruction is present.

## Goals

- T-7409 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L700)) has no goal tag in its head line.
- goals: none further away — checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L46); no new refusal, rollback, or edit slowdown is introduced.

CHECK: PASS WITH FIXES
