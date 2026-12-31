1. Simplest model and rule

VERDICT: simplest

- First-check point **settled**: step 1 now uses `RunStop::pinned(station, 1 - side, place)` directly ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L61-L63)) and drops both `RunStop::pick` (`drop_list_of_one` at [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L271-L275)) and the other-platform fallback. `turned_round` unifies B and C in one check over `against_places` ([platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L126-L131)).
- rule: A new stop goes where the round trip is quickest, or with no route where it adds the least track facing the right way, and past the last stop trains turn at the clicked platform whichever arrow was clicked; exceptions: unjoined stops use straight-line metres (keep: no track to measure); stopped-line fallback only walks the 8 nearest straight-line gaps and ends up to `2 × straight + 2 km` (keep: bounds hover/click work); Landing 2 caps stopped-line searches at 3 (keep: matches T-8460, trading away a farther running zigzag).

2. Edit time

edit time ok (with note on Landing 1 stopped lines)

- First-check points **settled**:
  - Unbounded `least_hop_m` walks: now gated by `joined_any`, capped at <= 26 walks on any line length (8 nearest neighbour pairs + ends), each A*-bounded to `2 × straight + 2 km` (`HOP_EXTRA_M` at [detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/detour.rs#L9), [aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L352-L393)).
  - Simple `plan_click` double-search, unrouted `put_stop` re-search, `StopPlaces::fill` flag (separate from `cut_off`), `unpassed_one_way_places` (already returns empty on no stored path at [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L686-L694), skipped by name), and `cut_off_step` gating B: all addressed ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L106-L111)).
- **Walk bound on a line that winds more than `2 × straight + 2 km`:** `least_hop_m` returns `None`, so that hop degrades to straight metres + 1 wrong-way hop ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L88)). If the winding hop is past an end while an interior gap is within the bound, the fake wrong-way hop can pull the stop into the interior; if the true gap is outside the 8 nearest by straight-line delta, it picks the best of the 8 ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L91)). Acceptable for the no-route fallback only (running lines still price the full round trip).
- **Two landings / Landing 1 on a stopped line:** Landing 1 fixes Anita's case alone (click 1 runs via B; stopped-line clicks place via A; extending past turns back via C), and running lines do the same work. However, on an **already-stopped line**, Landing 1 adds up to 1 search (B, 46–147 ms) + up to 26 bounded `least_hop_m` walks on top of master's uncapped 21–104 searches ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L102), [#L137](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L137)), until Landing 2 cuts those searches to <= 3.

3. Derived state

derived state: none

- No new cache or derived table; `nearest_runs` computes bounded track metres per call and `StopPlaces` adds only a local `search` flag for stopped lines.

4. Visible changes

visible: as asked

- No new strings or UI controls; stop placement and extending past the last stop match Anita's 12-30 words.

5. Limits, refusals and rule word counts

limits: ok (rule wording to Anita before landing)

- First-check points **settled**:
  - Other-platform fallback dropped (R48, R67, Goal Track 6 preserved).
  - Both `(0, 0)` search-count assertions in [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L444) and [#L519](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L519) stay `(0, 0)`: both pass `place = 255` (`NO_PLACE`), so `turned_round` returns `None`, and `cut_off_step` gates B anyway.
  - Approved order change at [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L509) (`way = 1`) moves `P` to match the clicked westbound arrow.
- **`only_clicked_changed` ([exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L1539-L1548)):** Sound and tight. Passing `&Network` from `exact_edit` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L535)) and treating two stops as unchanged only when one is `turned_round` of the other restricts the allowance to the same platform on a strictly one-way track ([platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L126-L131)); it cannot hide a flip on a two-way platform or a switch to another platform.
- **D4 and R48 wording against [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L115-L126) limits and code truth:**
  - **D4** ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L201)): **29 words** (<= 30), 1 sentence, 1 `;`, 0 conditions (`when/if/unless`), player words. True after Landing 1; after Landing 2, a stopped line tries only the top 3 places rather than every place, so a farther running zigzag is not found (same trade as T-8460).
  - **R48** ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L203)): **25 words** (<= 30), 1 sentence, 1 `;`, 0 conditions, player words. True after both Landing 1 and Landing 2.

6. Gaps

gaps: R48 and D4 are already at the 5-test cap (`MAX_TESTS = 5`); `from == to` edge case in `least_hop_m`

- First-check points **settled**: `StopPlaces::cut_off` vs `Bound::Check`, `grow_stem`, Exact loop `lap_hops`, done commands (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `edit-work.mjs`, `gates.mjs` — all allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279), [#L295](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295), matching the Edit speed budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8460/trainworld/CLAUDE.md#L120)).
- **Fix 1 — Track test slots (`MAX_TESTS = 5`):** Both `R48` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L109)) and `D4` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L116)) already list **5 tests** (the max in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11), [#L117](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L117)), and `unnamedTrackTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L163-L173)) refuses any new unnamed `#[test]` under `sim/src/track/`. Section 5 ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L173-L183)) must name which existing listed test(s) on R48 (e.g. `t7864_a_click_changes_one_stop`) and D4 (e.g. `t5685_click_path_is_the_commit`) the 9 new cases extend (including row 7 if in `balloon_tests.rs`), or which existing tests to merge/delete to make room.
- **Fix 2 — Same-station hop in `nearest_runs`:** `least_hop_m` returns `None` when `from == to` ([aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L355)). When two stops of the same station are adjacent (e.g. `Fulin down` and `Fulin up` in clicks 4 and 25), note explicitly whether `from == to` counts as a wrong-way hop (good for blocking adjacent opposite-way interior stops) or 0 m at a turnaround end.

## Goals

- T-8498 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L398-L400).
- goals: none further away — Track 6 is preserved (other-platform fallback dropped) and Track 8's table row count does not rise (no new rows; D4 and R48 reworded within table limits and going to Anita before landing; note under Track 8's spirit that R48's added `; past the last stop, ...` clause adds a new behaviour clause to the existing row).

CHECK: PASS WITH FIXES
