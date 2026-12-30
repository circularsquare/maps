# T-8422: a waypoint's place is priced by the stops' own search
By reading master 35faa0f7c, 12-30. Nothing was built or run. "I expect" marks what only a run can show. Goal Track 8: one rule fewer (R53). From merge 2 of `T-6334-merges.md`. Paths are under `trainworld/sim/src/track/`.
## Today: two searches for one question
A click gives a line one more stop or waypoint. The game tries it in each place of the line's list and keeps the place with the quickest round trip.
- **Stops:** `wasm/slot_price.rs#price_slots` (167 lines), asked through `choose_slots`. **Waypoints:** `wasm/vias.rs#price_vias` (165 lines), asked only by `via_slot`, for `put_via_in`.
- Both sort places by the least time each could take (its floor), stop when the next floor is over the best trip, and look on existing track before new crossovers.

| | `price_slots` | `price_vias` | After, for both |
|---|---|---|---|
| Crossovers on | existing trip and new crossovers compared by time, D1's price in it | any existing trip under twice the least time wins | as stops |
| Crossovers off | a place with an existing trip wins, but once a crossover trip is held, only up to 120 s slower (`DETOUR_TIME_S`) | an existing trip always wins | see step 4 |
| Limits | "twice the least time" per place; the search for new crossovers stops at the best trip | one for all places; crossovers searched with no limit | as stops |
| A place with no way at all | searched to its limit before the next place | all places first tried up to 60 s, then 600 s, over the least floor | as waypoints |
| Far off a long line | every place under the limit | 15 more places after a good trip (T-8217) | as waypoints |
| Trip without the way back | not checked | refused (`via_trip_ok`) | a waypoint only |
| Auto platforms | as the line has them | free when crossovers are proposed (`without_plats`) | a waypoint only |
| Second stop at a platform, end past the turn | refused (`on_track_ok`) | not asked, its stops don't change | a stop only |

## The one search left: `choose_slots`
1. **`price_slots` gets the two waypoint limits, for stops too.** The tries up to 60 s and 600 s over the least floor run when there are two places or more and that floor is over 0. A pass's pick stands only if nothing over its limit could tie or beat it (with crossovers off that includes an existing trip up to 120 s slower than a crossover one), else the next pass runs. So the passes can't change a pick. `MORE_PLACES` moves here with its comment; it can change a far stop's pick (see Proof), and stays off in `Bound::Check`, as today.
2. **`Slots` gets `waypoint: bool`**, for the three "only" rows of the table and nothing else. `via_trip_ok` stays in `vias.rs` and is called on the routed line.
3. **`via_slot` keeps** the hops and places, `joined_any`, `WrongWay` and `Unrouted`, and calls `choose_slots` where it called `price_vias`, inside `HopBounds::scoped` as now. `line` makes each place's line on first use (`with_via`, a `OnceCell` per place). `floors` are its own, with 0 for `no_partway`. It drops tried places from its list itself, as today, and passes `left_out: &[]`: that list compares stops alone, and all waypoint places have the same stops. `ViaPick` holds the routed line; `try_via` runs `end_at_turns` on it (the second half of `apply_runs`) and commits as now. Don't use `commit_line`: it may reorder the stops.
4. **Crossovers off is the one risk to the player.** A crossover trip can hide an existing one over 120 s slower. That place can't be built, so `try_places` should go on to the next one, as for a stop. If a waypoint that runs today ends up on a broken line, stop and tell the track lead; don't add a second order.
**Goes:** `price_vias`, `ViaFloorAsk` (use `SlotFloorAsk`'s shape), `ViaTripAsk`, `ViaCrossoverAsk`, `TIE_S`, `OnTrackTrip`. About 150 lines out, 45 in. **Stays:** `route_via_cand` (`crossovers.rs:855`, `try_via`, `take_via`), `had_back`.
**Callers of `choose_*`, all unchanged:** `lines.rs:1081`, `order_table.rs:503, 512`, `platforms.rs:1090, 1753`, `stop_places.rs:186, 217, 517, 528`. The first three price one line each, so the new limits don't touch them. New caller: `via_slot`, twice (its places, and the other run's for `WrongWay`).
## Ties, loading, drags, hovers
- **Before:** within 0.001 s the earlier place in the list wins: way out first, and within a run the hop a dragged waypoint came from. **Stops** first prefer a place past the last stop, then the smaller `stop_spread`, then the earlier place.
- **After: the same for waypoints, if `beats_choice` skips `stop_spread` where both places have the same stops.** Without that, a detour on the way back would beat an equal one on the way out, since `stop_spread` reads the way out only. (For a stop this only decides which side of a waypoint it goes on an exact tie.) `prefer` stays in the list's order. A waypoint can still land elsewhere than today on a new click, where the table's rows differ.
- **One preference goes:** on a loop that runs once around today, `price_vias` prefers any place that gives it a second lap, at any cost. After, the quicker trip wins. I expect no test needs it; if one does, report it.
- **Loading changes nothing.** Nothing in `save/`, `world/`, `saves.rs` or `mend.rs` names either search, or `commit_line`, `commit_order`, `put_stop` or `quickest_runs`, which lead to it (grep); `via_slot` is reached only from `add_line_via` and `put_via`. Undo and redo put back stored lists. The order in a hop is `passing_order`'s, untouched.
- **A drag asks once, on release** (`put_via` with `out`). Only a free click has a look ahead (`via_path`; `lineToolAhead.ts:22` skips drags and rows). One hover prices every place, over several slices: each place stays one `hover.step`, and `stop_memo.via` still hands the pick to the click. The step's key becomes a whole line, not a place, as for stops.
## Tests (run `test --full` first and list every changed result, old and new, before touching one)
- **Another call, same answer:** `t8217_unbuilt_spur_keeps_searching_after_a_shunt` calls `price_vias`; it moves out of `vias.rs` and calls `choose_slots`. `t8217_exact_loop_checks_late_waypoints_on_both_laps` keeps its answer.
- **Could get another place, crossovers on:** `t7727_a_waypoint_takes_a_place_it_can_build`, `t7618_a_waypoint_click_builds_what_its_hover_showed`. I know of none that must. A new result is right only if its round trip, crossover price included, is quicker than the old one.
- **R53's five tests need rows, and D4, R25 and R36 are full (5 each), so they join four tests already named there:** `t7735_*` and `t8217_unbuilt_*` into D4's `t7618_a_bound_drops_no_winner`; `t7727_*` into D4's `t7618_a_click_takes_a_place_it_can_build`; `a_waypoint_on_double_track_*` into R25's `t6488_a_click_on_the_return_track_is_the_returns` (same scene); `t7618_a_waypoint_click_*` into R36's `t6910_via_path_is_the_click`. Every scene and assert stays.
## Docs
- **R53 out**, code names to D4 (`via_slot`) and R25 (`passing_order`). "Goes next in that hop" is D4's "right after"; "in the order trains pass them" is R25's "passes it in order". That the way out wins ties stays in `track-and-service.md`.
- **D4 old:** "Clicking a station adds it where the round trip is quickest; adding one after a station or waypoint puts it right after that station or waypoint." **New (29 words):** "Clicking a station or track adds a stop or waypoint where the round trip is quickest; adding one after a station or waypoint puts it right after that one." Needs Anita's yes (`--rules-ok`).
- `docs/track-and-service.md`, Waypoints: lines 2036 to 2046 say the searches differ ("a stop still weighs the first two by cost, where a waypoint takes existing track first"). Rewrite as one search. Changelog: none.
## Proof
`edit-work.mjs` typical, then big: `busy-waypoint`, `long-waypoint`, `loop-waypoint` (each hover and click) and the stop clicks, tree against master. Most at risk: waypoints with crossovers on, which now price crossovers beside existing trips. If those steps grow, propose crossovers only in the last pass, measure again and report both. Then T-8217's far cases (`artifacts/trainworld/scratch/t8217/count.mjs`, `compare.patch`) and three far stops on lines 35, 89 and 226 of the big save, 15-place limit off and on: trips within 1%. If a stop's isn't, the limit is for `waypoint` only.
**Meets:** T-8366 changes only `line_vias` in `wasm/vias.rs`, and R25's code and test columns: whoever lands second rebases. T-8183 part 2 (tree t8183b, read today) has none of these Rust files, only `track-and-service.md`. T-8370 (tree t8370c) has one line in `stop_places.rs`, which this leaves alone. Stops and waypoints: this is both.
## Production files
- trainworld/sim/src/track/wasm/slot_price.rs
- trainworld/sim/src/track/wasm/vias.rs
