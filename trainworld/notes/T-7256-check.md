VERDICT: simplest

1. Simplest model: removes the closed-loop exclusions in `one_way_stop_in`, `one_way_variants`, `line_one_stops` and `stopMarkers.ts` and unifies the one-run re-insertion index (`pos`) across open lines and loops; no second model, fallback or repair stage.
   - rule: Shift-clicking a station in the line tool makes it a one-way stop, sets it back to both ways, or adds it as a one-way stop on any open rail line or two-way loop; exceptions: one-way loops (keep — only one lap exists), a loop's first/closing stop stays both ways (keep — both laps start and close there), a loop lap keeps at least 3 rows (keep — `exact_closed` requires ≥ 3 rows so a lap cannot collapse to `[a, a]`), stations already one-way by track (keep — existing rule), and exact lines where Shift-click places a waypoint (keep — existing rule, already in `.tw-trees/t7781`).

2. edit time ok
   - All changes are in shift-click handlers (`one_way_stop_in`, `one_way_variants`), snapshot export (`line_one_stops`), and O(1) hover checks (`stopMarkers.ts`). Step 2 returns early on a loop's first stop instead of searching; step 3 skips candidates that would leave a lap under 3 rows; step 4 is a single backward scan over one run; `one_way_variants` expands interior loop slots identically to an open line of the same length.

3. derived state: `oneLap` in [stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/app/src/map/stopMarkers.ts#L414-L420) (copied from `!!st?.loop && st.oneWay` alongside `oneStops`/`oneRun`/`exact` in the `world.value` effect, used by `stationWords` because `targetOf` in [lineToolAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/app/src/map/lineToolAhead.ts#L19-L28) returns `null` for `oneWayStop`). Note that `TrackApi::line_loop` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L837-L843)) and `TrackApi::line_one_way` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L878-L880)) read `svc_geom(line)`, which is `None` when a line is broken, so `oneLap` is `false` on a broken one-way loop (hover would still offer a shift hint that returns 0).

4. visible: as asked
   - Matches Anita's 12-20 yes (`a-2026-12-20-25` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L460)) and reuses the three existing strings (`stopMarkers.shiftOneWay`, `stopMarkers.shiftBothWays`, `stopMarkers.shiftAddOneWay`).

5. limits: ok
   - No fixed speed or memory stop rules, no penalty/rule/test limit removed, no refusal loosened, and R49's rule text is unchanged (23 words, ≤ 30).

6. gaps:
   - **R49 test cap (`MAX_TESTS = 5`):** [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L110) already names 5 tests on R49 (`t6029_one_way_keeps_picked_platform`, `t6128_old_one_way_mark_on_an_end_keeps_it_in_both_runs`, `t7181_weik_one_way_marks_survive_play`, `t7496_shift_clicks_split_two_double_branches`, `t7496_shift_click_refuses_an_end_trains_cannot_pass`). Adding `t7256_shift_click_on_a_two_way_ring` to R49 will fail [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11) (`MAX_TESTS = 5`), and adding a second unnamed test for step 4 on an open line would raise the unnamed track-test count. Fix: combine both checks into one test and either extend an existing R49 test or merge two existing R49 tests (e.g. the two `t7496_*` tests in `wasm/perdir_tests.rs`) so R49 stays ≤ 5 and unnamed track tests do not increase.
   - **T-7781 alignment:** In [.tw-trees/t7781/trainworld/app/src/map/stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/app/src/map/stopMarkers.ts#L1288-L1304), T-7781 replaced `hoverText` with `stationWords(id, op)`, added `this.exact ||` to `shiftAdd` (line 1299), and added `if (op.op === "oneWayStop")` (line 1301). Step 7 must edit `stationWords` and keep `this.exact ||` in `shiftAdd`. In [.tw-trees/t7781/trainworld/sim/src/track/wasm/lines.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/lines.rs#L443-L449) and [lines.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/lines.rs#L1054-L1171), `line_one_stops` and `one_way_stop_in` are unchanged in logic (only line numbers shifted); `click_path.rs` and `lineTool.ts` do not conflict with the plan.
   - **Step 4 fallback:** When walking back from `i` in `runs[kept_r]` finds no stop served by `runs[other_r]` (e.g. an open line where `runs[0][0]` is a one-way end from `one_way_end` and `runs[0][1]` is also one-way), state the fallback index `runs[other_r].len()`.
   - **Command spelling:** `npm run typecheck` ([T-7256-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7256-plan.md#L57)) needs `--prefix trainworld/app` from repo root, and `python trainworld/tools/agent_cargo.py wasm` is needed before the game run.
   - **Readers & fixture verified:** All readers of `line_one_stops` (`wasm/touched.rs:124`, `app/src/workers/stateRowsParts.ts:705`, `sim/src/bin/edit_fuzz.rs:538`, and the two pinned loop tests `runs_tests.rs:423` and `wasm/mend_tests.rs:1786`), `one_way_variants` (`wasm/platforms.rs:887`), and `one_way_stop_in` (`wasm/lines.rs:455`) match the plan; `scenes::double_ring()` exists ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L497)); budget row matches `CLAUDE.md`.

## Goals

- No `{goal:...}` tag on T-7256 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L459).
- goals: none further away

CHECK: PASS WITH FIXES
