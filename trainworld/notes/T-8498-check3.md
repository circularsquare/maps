1. Simplest model and rule

VERDICT: simplest

- Putting C in `settle_edit` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1038-L1045)) as one rule over `turned_round` (shared with B) is the simplest model: no second model, no post-edit repair pass, and no save conversion.
- rule: A new stop goes where the round trip is quickest (with no route, where it adds least track facing the right way), past the last stop trains turn at the clicked platform, and once the line goes on that platform becomes an ordinary stop facing its track's way; exceptions: unjoined stops use straight metres (keep); stopped-line fallback walks at most the 8 nearest gaps/ends up to `2 × straight + 2 km` (keep); Landing 3 caps stopped-line searches at 3 (keep); an old end on a dead-end spur where track leaves back the way trains came in keeps turning trains (keep: otherwise spur lines break).

2. Edit time

edit time ok (with Repair 4 `left_out` fix below)

- C adds **no search** on a normal line: on edits that do not move a turning picked end into the middle, `settle_edit` does two comparisons; when one moves, it does at most 2 bounded `least_hop_m` walks.
- Repair 1 (`settle_edit` before `quickest_runs` in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1276-L1277)) + Repair 4 (`stop_pick` returning `route.data` at [stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L467)) keep `pick_price` matching at [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L497), so `quickest_runs` does not re-price the clicked place.
- Repair 2 (`nearest_runs` at [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1175-L1193)) only runs when no route was found; Repair 3 (settling before `close_way`) only runs when closing a loop and avoids a wasted one-way route search.
- **Landing 1 alone:** does not make anything a player does today strictly worse than master (click 1 runs instead of breaking the line; extending past a turning end already produces the 2,550 s / 2,597 s line on master, only reached more often via B), and keeping Landings 1 and 2 in the same release avoids shipping that half-state to players.

3. Derived state

derived state: none

- `settle_edit` transforms the candidate `LineData` in place; no new cache or derived table is added.

4. Visible changes

visible: as asked

- Matches Anita's 12-30 words ("avoid having terminal stops in the middle of lines"); no new UI strings or controls.

5. Limits, refusals and rule word counts

limits: ok (split R48 wording between Landings 1 and 2)

- **Final R48** ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L255)): **30 words** (exact `MAX_WORDS = 30` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L10)), 1 sentence (1 `;`, no `.\s+[A-Z]`), 0 conditions (`when/if/unless`).
- **Truth against code per landing:**
  - **After Landing 1:** **false** if `"until the line goes on"` lands in Step 3 ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L178)), because C is not in Landing 1 yet. Land the 25-word R48 in Landing 1 and add `"until the line goes on"` in Landing 2 (matching `track-and-service.md` at [T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L260)).
  - **After Landings 2 and 3:** **true** (with the spur exception where track itself forces a reversal).
- **R67 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L132)):** holds. A picked platform stays picked on its track's own direction (`1 - side`) on both normal and Exact lines; only the other way on a normal line gets an automatic stop.

6. Gaps

gaps: four fixes needed in the widened Landing 2 / C section

- **Fix 1 — Repair 3 misses `turn_data` (`turn_end` / `turn_offers`):** All edits in the table ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L96-L111)) pass `settle_edit`, and none of the "no" edits (waypoints, `remove_station`, track/platform edits, `set_line_exact`, undo/redo/R113, save load) can move an old end into the middle — **except** `turn_data` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L108-L140)), which calls `close_way` at line 138 before `settle_edit`, and `turn_offers` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L166-L167)) routes the returned `LineData` directly without calling `settle_edit`. `turn_data` must also call `settle_edit(net, line, &mut d, true)` before `close_way` (`keep_kind = true` to preserve `d.loop_kind = kind`).
- **Fix 2 — Repair 4 mismatches `left_out` on retry:** If `stop_pick` returns settled `route.data` ([stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L467)), `put_stop` ([stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L570-L578)) records settled `Runs` in `left_out`, whereas `choose_slots` ([slot_price.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/slot_price.rs#L285)) and `StopPlaces::choose` ([stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L219)) test `left_out` against unsettled `places.line(i)` (and [slot_price.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/slot_price.rs#L289) deduplicates unsettled lines). Match `left_out` and the duplicate-slot check against settled runs (`Placed::ld`).
- **Fix 3 — Spur check direction on `runs[1]`:** In a normal through-line `A - B - C - E`, `runs[1]` (`E -> C -> B -> A`) carries `C`'s copied `side` (facing `E`), so the stop *after* `C` in `runs[1]` (`B`) leaves `C` towards `1 - side`. Specify checking that *both* neighbours of the old end leave on the same side (or checking `C -> next` on the arriving run and `prev -> C` on the departing run) so a through-station in `runs[1]` cannot be mistaken for a spur and kept as a bad stop.
- **Fix 4 — R67 test slots (`MAX_TESTS = 5`):** `R67` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L132)) already lists 5 tests; name which listed R67 test (e.g. `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it` in `wasm/plats_tests.rs`) cases 7a–7c extend so no unnamed `#[test]` is added.

## Goals

- T-8498 has no `{goal:...}` tag.
- goals: none further away — Goal Track 6 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L23)) is preserved because C keeps the player's picked platform pinned on the way its track runs (surviving even on a 4-track station), and Track 8 is preserved (no new rule row; R48 stays within 30 words / 1 sentence / 1 condition and goes to Anita before landing).

CHECK: PASS WITH FIXES
