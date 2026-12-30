VERDICT: simplest

1. Simplest model: yes — two small edits at the single owners ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1018-L1020) `svc_any` and [ring.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ring.rs#L245-L257) `drop_stops`), no parallel model or repair pass.
   rule: a rail line with fewer than two stops has no service immediately, and removing its last stop clears its old route settings (`circuit` waypoints and `one_way`); exceptions: none (bus lines store no `line_stops`, [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L633)).

2. edit time ok
   `svc_any` adds one O(1) slice length check (`line_stops(l).len() < 2`), and `drop_stops` resets fields in O(1) only when the last stop is removed.

3. derived state: none
   `svc_any` reads stored `line_stops(l)` directly, matching `rail_line` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L531)) during the owed window instead of letting stale `LineSvc` leak through.

4. visible: as asked
   Matches Anita's 12-28 words; no new UI controls or strings.

5. limits: ok
   No fixed speed/memory numbers and no refusals or test limits loosened. R35 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L165)) has 21 words; adding `"a line with no stops left keeps no waypoints"` brings it to 30 words (exact max in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L10)). Join with `;` (not `. A`) so [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L109) keeps it as one sentence.

6. gaps: three small fixes in the plan before launch:
   - **`drop_stops` early return & cleanup** ([ring.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ring.rs#L246-L256)): the `ring(&self.circuit)` `None` branch (e.g. a loop emptied in one go) returns early on line 252 and does not clear `only`; apply the emptied-line reset to both branches, and also clear `only` and `xo_drops` (which a new line lacks, [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L97)).
   - **Ferry lines in `svc_any`** ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1018-L1020)): only bus lines have empty `line_stops` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L633)); ferry lines store ports in `line_stops` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L635)) and `build_ferry` already gives no service for `< 2` ports ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L768-L772)). Checking `!self.net.is_bus(l)` covers ferries whose port is deleted down to `< 2` while owed ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1491-L1495)) as well as cable cars (which are rail lines, `!is_bus && !is_ferry`).
   - **WASM build for the game run**: the Done line's game run needs `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` first; all listed commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L495) and fit the App logic / sim test budget.
   - **Checked and OK**:
     - *Undo & accidental empty*: `Op::Line` restores the full prior `LineData` via `Op::RestoreLine` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L825)), and keeps `moves` and `daily` when `data.is_some()` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L780-L843)), so one Undo restores the last stop, waypoints, `one_way`, trains, and timetable.
     - *Paid trains/cars*: owned vehicles stay in the shared `fleet` pool ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L27-L31)), and `line_trains`/`line_cars` stay on the line.
     - *Existing 1-stop saves*: `rail_line` already builds `LineSvc::default()` (`ok/running/built` all false, [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L531)), so all `svc_any` readers ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L402), [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L632), [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L652), [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L96), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L497), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1024)) produce the same result for `None`.
     - *Tests & changelog*: extends `t7210_broken_line_reads_no_service_while_owed` ([exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L1439), already named by R35, using `scenes::double_line()`), so unnamed track tests do not grow; changelog area `track` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)).

## Goals

Task `T-8388` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L510-L512)) names no goal id in its head tag.
goals: none further away (clearing waypoints only when all stops are removed matches Anita's 12-28 instruction and leaves Track 6 intact for lines with stops, with Undo restoring them).

CHECK: PASS WITH FIXES
