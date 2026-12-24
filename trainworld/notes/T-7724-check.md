VERDICT: simplest

1. rule: pointing at a station or its platform button picks the same quickest place on the line without waiting; exceptions: none.
   - Extending [`order_floor`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L286-L300) with the new station and its complex partner (passed via `serves` so `[partner, station]` covers stopping at either) reuses `cycle_floor` and `HopBounds` directly, with no new search or cache.
   - Moving lazy per-slot fill + floors out of [`best_runs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L31-L44) into one helper and deleting the eager `bases` / `fill` loop in [`plan_click`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1579-L1606) leaves a single owner (`wasm/stop_places.rs`) and no old path beside it.
   - Tie-breaking and refusals stay unchanged: [`price_slots`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L972-L1009) breaks only when `floors[i] > limit + 0.001` (`search_limit()` is `INFINITY` when `past`), and [`beats_choice`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L796-L829) breaks ties by original slot index `i`, not sorted order. Both `best_runs` and `plan_click` still fill all places on fallback.

2. edit time ok
   - Normal (two-way) stations do the same single `cycle_floor` call as master. One-direction stations do two `cycle_floor` calls per interior place under `HopBounds::scoped` (<1 G total on 50:4991 vs 353 G saved), and `plan_click` stops eagerly running `autofill_in` on all places. No whole-world scan inside a loop (`ComplexesOnce` is already shared).

3. derived state: none
   - The new helper holds only per-call `OnceCell<Runs>` slots (same lifetime as `places` in [`stop_places.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L33)); nothing persists across edits.

4. visible: as asked
   - No new UI, strings, refusals, or route changes; only the hover/platform-click latency drops.

5. limits: ok
   - Done rule compares `edit-work.mjs <tree>` against master in the same run (no fixed speed/memory number). Zero track rule rows added, removed, or reworded; no penalty, refusal, or test limit loosened.

6. gaps:
   - **Rule 1 floor can exceed true price when `autofill_in` produces `own == [false, false]`:** In [`runs.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L774-L794), for a non-leg `way_limited` station with a partner `P` (not in `d.stops`/complex), if `path0` passes through `st` on an unserved track/side (`fwd_ok = false`) and `back_ok = false` (possible on a `by_track` station or where `pin`/`pout` lacks a `partner_entry`, e.g. single-to-double or one-way track beside `st`, [`own_ways`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L139-L148)), `pick_alt` returns `Some(P)` for the unserved heading and `None` for the served heading ([`runs.rs:739`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L739)). Line 793 does not trigger, so `autofill_in` outputs `[Some(P), None]` or `[None, Some(P)]` (only one direction stops), whereas Rule 1 forces both directions to visit `{st, P}`. Fix: restrict Rule 1 to cases where `own == [false, false]` cannot happen (`leg_heading(st).is_some()`, or `!by_track(st)` with `one_side(st).is_some()` and partnered track on both ports), falling back to Rule 2 otherwise.
   - **Other soundness cases checked and ok:** loops (`stops_closed` -> `None`), `d.one_way` on open lines (still runs both ways in [`runs.rs:631`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L631)), missing/unconnected/one-way partner, existing player one-way stops (`both_ways(s)` omits them), `no_pick` (`one_way_stop` at [`lines.rs:1155`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1155)), new crossovers (`undirected_steps` already collapses tracks of a piece), and first/last stops (`ends.contains(&i)`).
   - **Landing count script ([`many.mjs`](file:///C:/Users/anita/AppData/Local/Temp/claude/s/706628693200/scratchpad/t7724/many.mjs#L1-L44)):** (a) lives only in a volatile `Temp` folder; copy it to a durable scratch path before launch; (b) only runs `a.click_path(l, n)` and does not cover `plan_click` (platform button), which the plan also claims and fixes; (c) does not compare the returned `click_path` result against master.
   - **T-7727 B coordination:** T-7735 (`net/aims.rs#build_aims`) is disjoint. If T-7724 lands before T-7727 B, [`plan_click`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1605) will call `choose_slots` via the new helper instead of `choose_runs`, so T-7727 B's `Slots` rewrite will need to update that helper/call too.
   - **Verified ok:** all readers in section 3 match `git grep` (`order_floor` only at [`stop_places.rs:39`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L39)); all worker Done commands are allowed by [`worker_allowlist.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L244-L306) and fit the Edit speed budget row in [`CLAUDE.md`](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L116); [`t7618_a_bound_drops_no_winner`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L167) is already in D4 of [`track-rules.md`](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L110); fixture [`t3348_one_track_pair_on_double_stops_both_ways`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/perdir_tests.rs#L201) and the 2-run stop rule are both present.

## Goals

No goal id in the task's head tag (`{L:edit-speed}` in [`TASKS.md:216`](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L216)).
goals: none further away

CHECK: PASS WITH FIXES
