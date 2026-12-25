# Crossovers and turns batch: families, best first

Read from the code on master, 2026-12-24. Nothing was run. All line counts are guesses.

## 1. way-record: removing a crossover "restores" track directions the game no longer changes

- Fixes: none of these 30. Found beside them. Older work: T-4798, T-5049, T-5148.
- Now: until 2026-12-04 (4aa011bad, T-5420) laying a turnback crossover made the track behind it two-way, and a
  `TurnbackRecord` kept the old directions. Rule R12 now forbids that and every new record is empty. But each load still
  runs `reconstruct_turnback_record` on every automatic crossover, which guesses a record from today's directions, and
  `drop_turnback_ops` applies it when the crossover goes.
- Rule: removing a crossover never touches a track's direction. `placed_turnbacks` becomes a plain set.
- Lives in: `wasm/crossovers.rs`, `wasm/turns.rs` `drop_turnback_ops`, one call in `wasm/saves.rs`.
- Out: the guess ~127, the restore ~75, the struct and `mid_slot_for` ~40, one test block ~18. In: ~5.
- Player notices: possibly a bug gone. A track the player made two-way beside an automatic crossover could turn one-way
  again when that crossover is removed after a reload. By reading only, not reproduced. Usually hidden, because setting a
  direction carries on past the crossover (`t7117_set_way_carries_past_a_crossover_end`, `t7176_*`).
- Breaks a naive merge: a save from before 12-04 whose track the game itself made two-way keeps it two-way when the
  crossover goes. Harmless to trains, but it is a change.
- Held today by: `wasm/tests/reach_tests.rs` block "1b" checks the guess itself. No test found for the restore after a load.
- Risk: low. Size: small. First step: a test that sets the two-way track, reloads, and removes the crossover.

## 2. one-spot: the search guesses where a crossover fits, then the layer works it out again

- Fixes: T-6934 (0fce14a23), T-7404 (the price of a turn past the platform), T-6705.
- Now: `net/propose.rs` decides from an estimate (`build_cands`, `far_cand`, `turn_room`, a looser copy of the layer's walk
  by its own comment). `wasm/turns.rs` then looks for the real spot. When they differ the crossover is refused and the
  whole route searched again, up to `LAY_ROUNDS`. `lay_far_end` adds a second way to propose one after the search.
- Rule: one function answers "the nearest spot for a crossover between these two tracks from here, and its length". The
  search prices that spot; the layer builds that spot. T-7401 already works this way for its own kind (`join_room`).
- Lives in: `net/xo_room.rs`, with `spot_on_piece`, `spot_past_split` and `spot_on_side` moved there from
  `wasm/crossovers.rs` (~330 lines moved, not saved).
- Out: `turn_walk_fits`, `turn_room`, `TurnRoom` ~100; estimates in `build_cands` and `far_cand` ~50; test-only asserts
  that hold the copies together ~25; maybe `name_short` and `any_room` ~40. In: ~120. Net 50 to 100 fewer.
- Not counted: `lay_far_end` (~50) and `far_end_turns` (~30). They go only if the search can also offer spots far from the
  platform without getting slow. The refusal loop stays: laying can still fail for other reasons.
- Player notices: the quoted time matches what gets built. Some crossovers may land in a slightly different place.
- Breaks a naive merge: two crossovers on one piece. Each has a spot alone, but together they must share it.
- Held today by: detour_tests `t5420_offer_with_two_crossovers_on_one_piece`. Also crossover_tests `t7006_*`, `t7401_*`, `t5462_terminal_overlapping_x_scissors`;
  turns_tests `t6313_a_line_turns_back_past_a_junction`,
  `t7404_a_turn_past_the_platform_costs_what_it_was_quoted`, `t7639_the_nearest_spot_on_each_side_decides`.
- Risk: medium to high. Exact spots cost more than estimates, so stop clicks on big saves (Seoul) could slow down.
- Size: large; needs a design first. The gain is fewer mismatches, more than fewer lines.
- In flight: T-7447's plan lets the layer pick a spot nearer a bare end that the search did not price, which widens the
  gap. T-7727 (waypoints build crossovers) is better after this than before.

## Looked at, not families

- **Preferences mixed into a route's seconds** (T-7404, T-6342): the search adds up to 1.5 s per stop to prefer some
  platforms, so `laid_rank` and `world/impact.rs` price the route again without them. Carrying two numbers would save the
  re-pricing but about no lines, and the small second size (`RUN_THROUGH_LAYING_S`) must stay: it stops the game building a
  crossover to satisfy a preference. A tidy at most.
- **Joining track ends** (T-6551, T-6111, T-7118): the passes at load serve old saves; a merge deletes about 35 lines.
  It breaks on saves below level 94 and on passing tracks laid in 0.5.0.2.
- **Search price against stored price** (T-7436, T-5695): already share the turn counting. Two walks remain, held equal by
  `assert_price` and `check_visits`.
- **The many repair passes at load**: their order is deliberate and old saves depend on it. T-7661 already removes 20 lines.
- **Unbuilt track** (T-7319, T-7352): already one view.
- **Loops storing their first stop twice** (T-6013): asked about in some 70 places, so probably a real family, but it
  needs a save format change and T-7661 and T-7669 are working there. Look again after them.

## Trees in flight

None changes a verdict. T-7447 (plan only so far) strengthens one-spot. T-7661 and T-7735 touch other parts; T-7691 has no
code yet.
