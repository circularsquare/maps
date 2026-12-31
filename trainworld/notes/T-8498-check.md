1. Simplest model and rule

VERDICT: simplest

- The overall model (replace straight-line distance in `nearest_runs` with track distance + wrong-way hops, flip arrival side at a new end when unrouted, and cap stopped-line searches) replaces the old fallback in place with no second model or post-edit repair.
- However, step 1's mechanism (`RunStop::pick` storing a 1-platform `lit` list, [T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L58)) does not exist on master: `RunStop::pick` calls `light` -> `drop_list_of_one`, which immediately clears `lit` to `0` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L265-L275)), and `settle_auto` clears it again via `put` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1118)). Simply flipping the arrival side to `1 - side` while keeping the clicked `place` (`RunStop::pinned(station, 1 - side, place_opt)`) already produces `Stand::pinned = Some((1 - side, 1 << p))` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L331)), which `stand_on` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L212-L226)) and `crossing_in` / `into_cands` ([propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L454-L460)) already route without needing `lit` or waiting for T-8371.
- rule: A new stop goes where the round trip is quickest, or where none is found, where it adds the least track facing the right way, and past the last stop it becomes the new last stop whichever arrow was clicked; exceptions: unjoined stops use straight-line metres (keep: no track exists to measure); stopped lines only search the least-track place, one tie, and the flipped end (keep: bounds edit time on large stopped lines, matching T-8460, at the cost of not finding a farther zigzag that would run).

2. Edit time

edit time risk: unbounded `least_hop_m` walks on stopped lines, double-searching in Simple `plan_click`, unrouted `commit_order_body` re-search, and unguarded `unpassed_one_way_places`

- **Unbounded track-metre walks ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L72-L73), [#L95](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L95)):** `least_hop_m` ([aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L352-L393)) takes a `limit: f64`, which the plan never bounds or counts on the worst save. On a stopped line with a track gap between existing stops (or a 53-stop / 200 km line on `player-big`), both the multi-target walk from the new station (if any stop is in another component) and "one short walk per hop" across a broken hop will flood the entire connected rail component on every hover unless each walk has a tight distance bound and per-hop `joined` gate.
- **Cap of 3 searches broken on Simple platform clicks and unrouted platform commits:** In Simple mode, `plan_click` calls `stop_pick` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1690), up to 3 searches) and on `Err(all)` calls `best_or_nearest` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1709), up to 3 more searches). Then `platform_stop_in` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L555)) passes the unrouted fallback (`more == false`) through `put_stop` -> `commit_order_body` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1467-L1497)), which runs `route_on_track`, `run_line_turnbacks_kind`, and `plan_crossovers_for_edit_inner` again instead of short-circuiting to `commit_unrouted` (unlike `add_stop_with` at [stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L641) and T-8460's `ViaSlot::Unrouted` at [vias.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8460/trainworld/sim/src/track/wasm/vias.rs#L79)).
- **Stopped-line `unpassed_one_way_places`:** Both `add_stop_with` ([stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L616)) and `plan_click` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1678)) build `HopTable` and run up to 2 `try_place` trials before `stop_pick`, even when `net.line_broken[id]` is true.
- **`cut_off` rare slow path:** Trying the flipped end stop in `nearest_cut_off` without first checking `cut_off_step` on the flipped stop turns 0-search cut-off hovers (including unjoined ends) into a full route + crossover search.

3. Derived state

derived state: none

- No new cache or derived table is added; `nearest_runs` computes track metres locally per call and `StopMemo.pick` is existing.

4. Visible changes

visible: as asked

- No new strings or UI controls; only stop placement and extending past the last stop change, matching Anita's 12-30 words. Under T-8497 ([T-8497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8497-plan.md#L11), [#L34](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8497-plan.md#L34)), Exact last stops keep turn-back signs while Simple last stops without a Terminal show normal dots (and Simple doesn't offer platform buttons on unvisited stations anyway, [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1421)), so T-8497 landing first is compatible.

5. Limits, refusals and rule word counts

limits: step 1 fallback violates R48/R67/Track 6; `stop_edit_tests.rs:444` search-count loosening missed

- No fixed speed or memory numbers.
- Step 1's fallback ("If it can't route, use the platform on the arriving side", [T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L94)) silently replaces the player's clicked platform with a different one, violating R48/R67.
- Loosening `(settled, proposals) == (0, 0)` to `<= 1` affects not only `click_out_of_reach` ([stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L519)) but also the `mid` `plan_click` assertion at [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L444) (which the plan missed).
- Word counts for the two proposed `track-rules.md` rows: 21 words and 18 words (both `<= 30`, one sentence, at most one condition), though adding two rows impacts Goal Track 8 (below).

6. Gaps

gaps: step 1 `RunStop::pick` broken on master; step 5 `StopPlaces::cut_off` breaks `Bound::Check`; missing test/edge-case coverage and `track-rules.md` test mapping

- **Callers verified:** All 4 `nearest_runs` callers (`stop_places.rs:443`, `:519`, `:530`, `lines.rs:1129`) and all `least_hop_m` callers (`net/detour.rs:96`, `wasm/gap_tests.rs`) match the plan. `edit-work.mjs` is allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L295) and matches the **Edit speed** budget row; `track-and-service.md` lines 1998 and 2041–2046 and `ui-building.md` "Platforms at a line's end" (:1398) match master.
- **`StopPlaces::cut_off` misuse ([T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L98)):** Setting `cut_off = true` on a stopped line to make `StopPlaces::fill` skip searching will trip `Bound::Check`'s `assert_eq!(runs, searched)` at [stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L130-L134) whenever a stopped line is not actually cut off and `PathHint::Search` differs from `PathHint::NoRoute`.
- **Expected orders in `stop_edit_tests.rs`:** At [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L509) (`way = 1`, eastbound bypass, clicked westbound `side = 1`), the new measure moves `P` from `["A P B", "B A"]` to `["A B", "B P A"]` (matching the westbound arrow the player clicked — better for players; `way = 2` stays `["A P B", "B A"]`, and unjoined `:454` stays `["A B", "B P A"]`). At `:444` (`mid = true`, `P` on a dead-end branch), `P` becomes an end and `side = 1` triggers the flipped-end search, breaking `(settled, proposals) == (0, 0)` unless `cut_off_step` gates the flipped stop too.
- **Hover vs click:** `platform_reach_at` dry-runs `platform_stop` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1520)), so platform hover and click agree on Exact and stopped lines. On a normal line's station click/hover (`add_stop_with`), `OneWayPlace::Mid` still returns early on dry hover ([stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L620)) if `unpassed_one_way_places` is not skipped on stopped lines.
- **End loops (`grow_stem`) & Exact loops (`lap_hops`):** On a balloon, `grow_stem` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1744)) puts the new stem end at `run[0]` and `run[last]` of a closed lap — the plan does not specify that the "other arrival side" end check must recognize a balloon's stem end. On a stopped Exact 2-lap loop, `StopPlaces::all()` ([stop_places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_places.rs#L139-L143)) only returns `max(out, back)` diagonal pairs rather than independent per-lap placements.
- **Track tests mapping:** Plan adds new tests in `exact_tests.rs` without naming which `track-rules.md` row(s) will list them (required by [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L1) so unnamed track tests do not rise), and does not list the worker's exact done commands (`agent_cargo.py test`, `wasm`, `edit-work.mjs`, `gates.mjs`).

## Goals

- T-8498 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L398-L400).
- goal Track 8 further away: [T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L135-L137) adds two new rule rows to `docs/track-rules.md`, while [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L25) caps the table at 120 rules and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L258) (`T-6334`) counts 123 currently / 118 after planned reductions. Anita must be asked at planning before adding rule rows, or the behaviour folded into D4/existing rules without raising the count.
- goal Track 6 further away (if step 1's fallback is used): [T-8498-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8498-plan.md#L94) ("use the platform on the arriving side") would silently replace the platform the player clicked ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L23)). Drop that fallback and use `1 - side` on the clicked platform directly.

CHECK: FAIL
