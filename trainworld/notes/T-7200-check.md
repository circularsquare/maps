VERDICT: simplest

1. Extending `line_rows` from 5 to 7 numbers with a shared `end_gap` helper in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L553-L565) is the simplest model: nothing new is stored or kept in sync, no old model is kept alongside a new one, and the waits arrive in the same snapshot as `roundTrip` and `delay` (already row-indexed by `lev` and auto-diffed in [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L919) and [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L117)). A separate query like `line_waits_in` would touch more worker protocol files, arrive asynchronously (making "Running" jump), and key by `period` rather than `row`; packing into `line_delays_in` is wrong because end waits sit outside `s.delay`.
rule: The round trip lists the time trains wait at each end for faster trains; exceptions: none

2. edit time ok
Computing `end_waits` is O(1) arithmetic on the slots `line_rows` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L415-L442)) already iterates, plus two `f64`s per row in the snapshot; no whole-world scan or skipped cache.

3. derived state: none
`end_waits` is computed on read from `Network::line_end_k` and `LineSvc::round_trip` via `end_gap`, and `RowFigs.endWaits` is unpacked fresh in `rowFigsOf` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L17-L22)).

4. visible: as asked
With step 6 (`AverageSpeed`) cut as instructed, the player sees only the new round-trip row and its end sub-rows, with "Running" reduced by the same amount, matching Anita's 12-19 yes in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L417-L419).

5. limits: ok
No fixed speed or memory stop rules, no penalties or test limits removed or loosened ([line_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/line_tests.rs#L251-L258) is a stride update 5 -> 7), and 0 track-rule rows added or rewritten.

6. gaps: two small fixes needed before launch:
   - **Fix 1 (`gates.mjs` / `track-rules.mjs` failure on the new Rust test):** `sim/src/track/wasm/tests/line_tests.rs` is **not** in `UNKEYED` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154) (only `tests/fleet_tests` and `tests/save_size_tests` are), so adding `t7200_line_rows_carry_each_ends_wait` there will fail `unnamedNewTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L172-L174)). Also, `"Round trips on the trains' own waits"` at [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1538) is bold text, not a markdown `#` heading. Move `t7200_line_rows_carry_each_ends_wait` to an `UNKEYED` file such as `sim/src/track/wasm/tests/fleet_tests.rs` (or `sim/src/track/timing/tests.rs`, where `t7202_headway_end_gaps_are_stored` and `t7192_end_k_survives_a_reload` already live).
   - **Fix 2 (trim dropped step 6 from plan metadata):** Drop `app/src/ui/inspector/schedule.tsx` from Production files and drop the `Average speed` edits from [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L427) and [stop-times.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/stop-times.md#L20).
   - **Brief checks verified:**
     - *Rows add up everywhere:* [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L205-L258) (`RoundTrip`) subtracts `ends[0] + ends[1]` from `running`, so all displayed rows sum to `total` and the two end sub-rows sum to the new row; [BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L631) gets `[0, 0]` and hides the row. Every other `line_rows` / `RowFigs` reader (`stateRowsParts.ts:243`, `stateRows.ts:919`, `clockSnapshot.ts:17`, `touched.rs:117`, `edit_fuzz.rs:542`, `line_tests.rs:251`, `old-save-survey.mjs:97`) is accounted for.
     - *Same period and day type:* `RoundTrip` reads `roundTripByLevel` and `endWaits` from the same `st0.rows` (`line_rows`) at the same `lev` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L546), [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L581)), multi-slot rows pick both waits from the slot with the shown `round_trip`, and both use the weekday figure matching `gaps_s` (`weekday_tph` in [net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L709-L712)).
     - *Master claims, commands, budget:* `scheduling` is a valid area in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58), all cited scripts/tests and `trainsworld-new-york-boblovespi-day-511.save` exist, the 2-run stop rule is present ([T-7200-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7200-plan.md#L160)), the budget matches **App logic** + Rust tests, and every command matches [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L382) (checked by reading the allowlist, since this read-only session cannot invoke python).

## Goals

T-7200 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L417).
goals: none further away

CHECK: PASS WITH FIXES
