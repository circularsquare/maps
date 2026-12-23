VERDICT: simplest
Reuses `without_station`, `slot_cands`, `price_slots`, `commit_line_in`, and `RunStop::one` with no parallel model or old-save fallback; deletes the silent end-stop early return (`wasm/lines.rs:1100-1102` on master), folds the separate `one_cands`/`end_cands` searches (`wasm/lines.rs:1158-1165`), and folds the duplicate `stopMarkers.ts:1195-1199` tag cases. Step 5 is gated on the click-order test actually needing it ([T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L3), [T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L58)).

2. edit time ok
Only runs on a player shift-click of one stop (`one_way_stop_in`, [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1060)); hover does no search ([T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L74)). Inside `price_slots` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L891-L1008)), `HopBounds::scoped` and `bounded` pruning stay intact, and filtering non-passing candidates before updating `best` avoids over-pruning. Step 5 (if used) only flips shift-clicked stops on that single line when round-trip cost strictly drops.

3. derived state: none
Uses existing `RunStop::one` and `Runs` on `LineData`; the pass test is computed during `price_slots`, and `stopMarkers.ts` reads existing `this.line.stops`, `this.oneStops`, and `this.oneWay` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1187-L1190)).

4. visible: as asked
Shift-clicking an end stop makes it one way when track past it rejoins the line, shows the existing `"Shift click to stop one way only"` hover tag on eligible ends, and gives a plain refusal when track cannot pass or the line has only two stops. Plain clicks, other-branch stops, and gating step 5 match Anita's 12-22 settlement ([T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L3)).

5. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or refusal removed. Rewritten R49 ([T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L141)) is exactly 30 words (`\S+` count per [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L10-L12)), has one semicolon, zero `when`/`if`/`unless` conditions, and 5 named tests (two non-one-way tests leave R49, [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1782) and [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L1077), replaced by the two new `t7496_*` tests).

6. gaps: one missed caller of `choose_runs_in` and minor stale open-question lines
- **Callers:** `choose_runs_in` is also called by [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L490-L498) and [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1220). Either keep `choose_runs_in`'s signature unchanged (passing the filter only to `price_slots` via a filtered helper) or add `wasm/order_table.rs` to Production files. All other `Issue` match sites (`net.rs`, `wasm.rs:623`, `wasm/copy.rs:97`, `world/history.rs:504`, `app/src/game/issues.ts:88`) and `stopMarkers.ts` readers match the plan.
- **Master claims, commands, budget, and fixtures:** All cited files, tests, docs, changelog area (`track --fix`, [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)), and commands are verified and allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L42-L89) and the sim/app budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186-L188)). Note that `T-7352` is still `taking` on master ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L634)), matching the plan's launch gate ("start after t7352 lands"). The 2-run stop instruction is present ([T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L164)).
- **Tests and stale text:** For Anita's 12-22 requirement that a test show forced plain-click splits, `t3348_split_legs_stop_each_way_on_its_own_leg` ([perdir_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/perdir_tests.rs#L79)) already covers it (so R49 stays at 5). Clean up the stale "Open (question 1)" and "Questions for Anita (still open)" lines ([T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L89), [T-7496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7496-plan.md#L168-L174)) that were superseded by line 3.

## Goals
`T-7496` carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L688).

goals: none further away
Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L46): the two new refusals are on shift-clicking a line's end stop (not track drawing, T4, or station placement, T9); step 5 skips stops with picked platforms (T6); and no track rule row or exception is added (T8).

CHECK: PASS WITH FIXES
