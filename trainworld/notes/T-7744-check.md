VERDICT: simplest

**T-7724 confirmation:** The new condition in [T-7724-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7724-plan.md#L42-L44) closes the gap in [T-7724-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7724-check.md#L20-L24):
- Open-line `leg_heading` stops take [runs.rs:765-769](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L765-L769) (`own = [on_r0, !on_r0]`) without calling `own_ways`, so `own == [false, false]` cannot happen.
- A non-leg station serving one direction (`serves_way(s, true) != serves_way(s, false)`) where every piece at `s` has two mutually partnered opposite-way tracks guarantees `partner_entry(pin)` and `partner_entry(pout)` are both `Some` and `reverse_entry(pout)` arrives on the opposite track/side, so `own_ways` ([perdir.rs:139-148](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L139-L148)) cannot return `[false, false]` for either `!by_track` or `by_track` (both `serves_way` and `own_ways` use `built_only = true`, so unbuilt platforms and 4-track pieces fall to Way 3).
- [many.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7724/many.mjs#L1-L66) now lives in `artifacts/trainworld/scratch/t7724/`, covers `50:4991p` (`plan_click`), and asserts `same answers`; T-7727 B coordination is noted in [T-7724-plan.md:71-72](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7724-plan.md#L71-L72).

---

1. rule: pointing at a station or track with a loop line picked chooses the same quickest place without waiting; exceptions: none.
   - Sharing one per-trip helper between [`Pass::new`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L810-L824) and [`cycle_floor`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L265-L282) removes the duplicate setup and the loop `None` exceptions in `cycle_floor` and `order_floor`, with no old path kept beside it.
   - Replacing the two O(n²) scans in [`mirror_of`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1620-L1654) with local piece-keyed (`shared`) and node-pair-keyed (`pairs`) tables produces the exact same sorted, deduped `Vec<LapBan>`.

2. edit time ok
   - Open lines do no extra work. Loops add 2–4 `build_aims` calls per candidate place under `HopBounds::scoped` (reusing `SideTable`s across places, ~0.015 G each) and eliminate the O(n²) `mirror_of` scans and full-search detour slots. No whole-world scan in a loop, no skipped cache, no whole-save work.

3. derived state: none
   - Both `mirror_of` tables are local to the call; `HopBounds` is already scoped to one hover/edit.

4. visible: as asked
   - No new UI, strings, refusals, or route changes; only faster loop hovers.

5. limits: ok
   - Stop rule compares `edit-work.mjs <tree>` against master in the same run (`loop-waypoint` under half of master, no other step higher); no fixed speed/memory number. Zero track rule rows added, removed, or reworded; no penalty, refusal, or test limit loosened.

6. gaps:
   - **Step 6 test-only check misses `route_cycle_under` and `via_slot`:** [T-7744-plan.md:49](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7744-plan.md#L49) puts the `cycle_floor <= cost_s` check in `route_cycle_in` under `Bound::Check`. Two issues: (a) [`route_cycle_bounded`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1483-L1490) (called by `route_cycle_under`, `route_on_track`, and `via_slot`) calls `route_cycle_search`, not `route_cycle_in`; (b) [`via_slot`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L294-L296) switches `bound_mode()` to `Bound::On` and `Bound::Off` before running candidate searches, so a `Bound::Check`-only gate never fires on loop waypoint candidates. **Fix:** put the `#[cfg(test)]` assertion in `route_cycle_search` (inside `HopBounds::with` so it reuses the tables just built) and gate it on `bound_mode() != Bound::On` (matching [cycle.rs:1222](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1222) and [cycle.rs:1385](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1385)).
   - **Two small implementation guards to state in steps 3–4:** (a) [`made(d)`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L60-L62) returns `[&d.runs[0], &[]]` for a one-way loop, so `made(d).iter().all(...)` in [`stop_places.rs:38`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L38) would still be `false` on the empty slice; iterate only the active run(s) (`take(if line_runs_once(d) { 1 } else { 2 })`, keeping `&[]` checked when `!line_runs_once(d)` so an unpopulated run 1 still omits stops). (b) Gate `order_floor`'s single-lap one-way path on `stops_closed(order) && one_way` (matching [runs.rs:631](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L631)), since open lines with `d.one_way == true` still run both ways.
   - **Verified ok:**
     - **Summed lap floors are never above true price:** `route_cycle_search` ([cycle.rs:1568-1599](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1568-L1599)) sums `l0.cycle.cost_s + l1.cycle.cost_s` in the same `LoopKind` (or `l0` alone when `one_way`); `mirror_of` only bans steps, `l0.laid` crossovers are already free in `undirected_steps` ([aims.rs:238-262](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L238-L262)), `LapMode::Either` takes `min(circle, balloon)` (and `real_cost_s` dwell is only for picking between them, not added to `cost_s`), missing/unclosed lap 1 yields `None` in both `route_cycle_search` and `cycle_floor`, one-lap stops are omitted by `both_ways` (and [`Lends`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L55-L68) depends only on ends, so omitting interior stops never increases `turn`), and balloon end loops (`slot_orders` stem growth) keep their ends.
     - **Ties & refusals unchanged:** [`price_slots`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L976-L1009) breaks only when `floors[i] > limit + 0.001` (`search_limit()` is `INFINITY` when `past`), `beats_choice` breaks ties by original index `i`, and fallback/`left_out` retries are untouched.
     - **Readers, commands, tests:** Non-test readers match `git grep` (`answer_tests.rs:973-974,1101-1102` also tests `mirror_of`). All Done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L244-L340) and fit the Edit speed budget row ([CLAUDE.md:116](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L116)); `loop-waypoint` is added by T-7735 (T-7727 A), which lands before T-7744. [`t7618_a_bound_drops_no_winner`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L167) (D4), `scenes::double_ring` ([scenes.rs:496](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L496)), `end_loop` ([balloon_tests.rs:532](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/balloon_tests.rs#L532)), and D3's `t7326_*` tests all exist, as does [many.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7724/many.mjs).

## Goals

No goal id in the task's head tag (`{L:edit-speed}` in [TASKS.md:232](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L232)).
goals: none further away

CHECK: PASS WITH FIXES
