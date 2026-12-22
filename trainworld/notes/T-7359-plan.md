# T-7359 plan: planned lines agree on unbuilt-track reliance (`past`)

**Call made mid-build, 12-21 18:40 and 19:12 (orchestrator, to t7359):** two plan changes from the code review (artifacts/trainworld/review/, t7359 code-written), both approved. (1) A shunt's last move out is skipped only where `shunt_out_ok` holds, as `train_steps` does. (2) `StubTurns::past` stores what each stub walk passed (the unbuilt station's node, or none for a crossover), and a stored station counts only where the trip runs through it; it replaces the walk behind and ahead, at 4 more lines overall. The shunt exit rule has no test of its own: its layout could not be drawn in three tries, the rule copies the router's own, and the search's assert runs across the whole Rust suite (tests only, not held saves).

Revised 12-21 after three plan reads (`notes/T-7359-read-saves.md`, `notes/T-7359-read-readers.md`) and plan check (`notes/T-7359-check.md`, PASS WITH FIXES). **Tally for T-7323: 3 of 3 read findings held up (0 rejected); 7 of 7 plan-check fixes held up (0 rejected).**
Nothing was built, run, or measured; all findings are read from master's code. Paths are under `trainworld/sim/src/track/` unless prefixed with `trainworld/`.

**At the top**
- **Approach differs from TASKS.md's guess:** TASKS.md suggested storing the search's `past` boolean on the line. That does not work: `past` depends on `(stored path, current network, View)` — it flips without re-routing whenever a station is placed on a turnback (`relay_station_ops` -> `rests_on_unbuilt`), whenever track/stations are constructed, or when queried in another `View` (`Planned`, `Quickest`, `AsBuilt`) or on an old save. Storing it on `LineData` would add stale derived state and still require `cycle_past`/`paths_past`. Instead, this plan fixes `StubTurns::past` and puts `paths_past`, `cycle_past`, and `waited_ends` behind one shared walker.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. Only R33's check column adds the 1 new test (R33 has 4 named tests today; `checks/track-rules.mjs` allows 5).
- **Goals (`trainworld/GOALS.md`):** none further away. No new refusal, rollback, or undone edit; save format is unchanged.
- **Landing order with T-7339:** independent; whichever lands second adjusts 2 lines. If T-7359 lands first, T-7339 keeps the unconditional `cycle_past` assertion (dropping T-7339-plan's workaround) and leaves T-7359's `waited_ends` intact; if T-7339 lands first, T-7359 removes T-7339's guard and exercises `View::Waiting` too.

## 1. Simplest model and invariant
**Why the two places disagree today:**
1. `StubTurns::past` (`stubturn.rs`) is documented as *"Subset of `moves` offered only by a walk that passed an unbuilt station or unbuilt crossover on built track."* In `stub_part`, `st.past` drops pairs in `unmarked` (other stub walks) but never drops pairs already offered by the normal node tables (`move_ok` / `turn_ok`). In `train_steps` (`net/steps.rs`), `Move` and `Turn` have `past = waits_on(view, q)` (`false` in `View::Planned`), so `Pass::search` takes the normal `Move`/`Turn` with `past = false`, while `paths_past` sees `stub_move_past(w[0], w[1]) == true` and falsely marks the route `past = true`. That is why 6 existing tests failed T-7334's `cycle_past` assertion under `View::Planned` and forced the `if c.view.built_only` guard in `route_cycle_search`.
2. When a route takes a `Shunt` (reversing before any unbuilt station cut), `train_steps` uses `StepKind::Shunt` + `StepKind::ShuntOut` (`past = false` in `Planned` unless a shunt leg crosses an unbuilt cut) and skips `StepKind::Stub` on `shunt_out_ok`. Both `paths_past` and `waited_ends` test `stub_move_past` on every interior pair without skipping shunt spans `(k - m - 1)..=(k + m - 1)`, omit boundary join pairs, and pass `[stops, stops]` instead of each run's own stop nodes (so `shunt_at` rejects a run-1 shunt ending at a run-0-only one-way stop).

**Invariant:** `StubTurns::past` holds only stub-only moves (never a pair accepted by `move_ok` or `turn_ok`), and **one** walker (`Network::for_each_past_step`) defines every `past` step of `[run0, run1]` — using each run's own stop nodes, `e = shunt_m(run_stops[0])` for both runs (matching `route_cycle_search`), `is_loop = stops_closed(run_stops[0])`, skipping shunt spans for `stub_move_past`, checking shunt cuts via `shunt_spans`, and checking boundary join pairs (each lap onto itself for loops, cross-run for open lines). When `stations_only` is true and a `stub_move_past` pair's own node isn't an unbuilt station (possible when a stub walk crosses a two-way middle piece holding unbuilt station `U`), the walker checks the contiguous `stub_from` stretch around that pair for `U`. `paths_past`, `cycle_past`, and `waited_ends` all read this one walker. Thus `prop.cycle.past == net.cycle_past(c, &prop.cycle.runs)` holds for every `View` on master, and `rests_on_unbuilt` and `waited_ends` always agree.

**Why nothing simpler works:**
- Storing `past` on `LineData` goes stale on edits, cannot answer `View`-dependent callers or `rests_on_unbuilt`, and leaves `waited_ends` reading false positives.
- Fixing `paths_past` and `waited_ends` separately keeps two hand-synced copies of the shunt-span, join-pair, and two-way-stretch rules.

## 2. Places that change
- **`stubturn.rs` `stub_part`:** when retaining `st.past`, also drop any `(p, q)` where `self.move_ok(p, q) || self.turn_ok(p, q)`. (`update_stub_turns` runs after node tables compile over `reached_edges`, verified by `compile_stub_turns`.)
- **`net/cycle.rs` `line_run_stops` (new), `for_each_past_step` (new), `paths_past`, `cycle_past`, `route_cycle_search`:**
  - `line_run_stops(l)`: returns `[Vec<u32>; 2]` matching `run_stop_nodes` (run 0's nodes; run 1 empty if `line_runs_once(l)`, run 0 reversed for a loop with empty run 1, else run 1's nodes) so all callers pass each run's own stops.
  - `for_each_past_step(run_stops: [&[u32]; 2], paths: [&[PathEntry]; 2], stations_only: bool, visitor)`: computes `e = self.shunt_m(run_stops[0])` and `is_loop = stops_closed(run_stops[0])` once inside the walker; stops early when `visitor` returns `true`.
    - Per run `r`: compute `shunt_spans(e, run_stops[r], paths[r])` only when `paths[r]` has a reversal (`turns_back`) and either a `stub_move_past` pair or an unbuilt cut. Yield non-shunt interior `stub_move_past` pairs (`i` outside `(k - m - 1)..=(k + m - 1)` for every span `(k, m)`), and yield each shunt cut `h` in `path[k - m..k - 1]` with `at_cut(h)` and unbuilt station at `path_nodes(h).1`.
    - Boundary join pairs: when `is_loop`, `(r0.last(), r0[0])` and (if non-empty) `(r1.last(), r1[0])`; when `!is_loop` and both non-empty, `(r0.last(), r1[0])` and `(r1.last(), r0[0])`.
    - When `stations_only` is true on a `stub_move_past` pair `(p, q)`: yield `path_nodes(p).1` if it is an unbuilt station; otherwise walk the contiguous `stub_from` stretch containing that pair in `paths[r]` (same walk as `stub_stop`) and yield any unbuilt station node on it (covers a two-way middle piece holding `U`).
  - `paths_past(run_stops: [&[u32]; 2], paths: [&[PathEntry]; 2], stations_only: bool)`: calls `for_each_past_step`, returning `true` on the first event.
  - `cycle_past`: calls `paths_past(c.runs, [&runs[0], &runs[1]], false)`.
  - `route_cycle_search`: remove the `if c.view.built_only` guard and its T-7319 comment so `assert_eq!(prop.cycle.past, self.cycle_past(c, &prop.cycle.runs), ...)` runs for every `View` under `#[cfg(test)]`.
- **`wasm/turns.rs` `rests_on_unbuilt`, `waited_ends`:** both fetch `[r0, r1] = net.line_run_stops(l)`. `rests_on_unbuilt` calls `net.paths_past([&r0, &r1], self.stored_paths(l), true)`. `waited_ends` replaces its duplicated loops with `net.for_each_past_step([&r0, &r1], self.stored_paths(l), true, ...)`, filtering the yielded unbuilt station by `only_stations` and mapping stub events via `stub_stop` (both ends on a boundary join) and shunt-cut events via the existing backward stop scan from `k - m`.
- **`world/impact.rs` `Frozen::capture`:** pass `line_run_stops(l)` to `paths_past`.
- **`wasm/turns_tests.rs` `t7359_planned_cycle_past_agrees_with_search` (new)** (child of `turns`, so it can call `waited_ends` directly) and **`docs/track-rules.md`** (add `wasm/turns_tests.rs` `t7359_planned_cycle_past_agrees_with_search` to R33's check column).

## 3. Readers, from a search (master)
- **`paths_past`** (owner: `net/cycle.rs` `for_each_past_step` -> `paths_past`):
  - `net/cycle.rs:1515` (def), `:1557` (`cycle_past`)
  - `wasm/turns.rs:823` (`rests_on_unbuilt`), `:859-902` (`waited_ends`, folded onto `for_each_past_step`)
  - `world/impact.rs:53` (`Frozen::capture`)
- **`waits_for` / `waits_for_stations` (via `waited_ends`)**:
  - `wasm/crossovers.rs:1281`, `:1407`; `wasm/edits.rs:727`; `wasm/links.rs:357`, `:916`; `wasm/turns.rs:261`, `:908`, `:917`
- **`cycle_past` & `cycle_rank`** (owner: `net/cycle.rs` `cycle_past`):
  - `net/cycle.rs:1390` (`route_cycle_search` test assert), `:1488` (`search_one` capped fallback), `:1556` (def), `:1577-1578` (`cycle_rank`)
  - `runs.rs:1093`, `:1097` (`resplit_routed`, also called on load by `world/load.rs:353`)
  - `wasm/order_table.rs:515` (`quickest_runs`)
  - `wasm/route_search.rs:128`, `:144` (`turn_offers`)
  - `world/impact.rs:329` (`rederive_ops`)
  - `wasm/tram_tests.rs:1581`, `:1583` (`t7334_blueprint_platform_not_taken_over_built_platform`)
- **Second place — `Pass::search` / `train_steps` / `stub_move_past`** (owner: `stubturn.rs` `StubTurns::past` via `stub_part`):
  - `stubturn.rs:520` (`stub_move_past`), `:570` (`stub_steps` -> `net/steps.rs:78` `train_steps`, `wasm/order_table.rs:88`, `:199`)
  - `net/cycle.rs:893` (`Pass::next`), `:1519` (`paths_past`)
  - `wasm/turns.rs:878` (`waited_ends`, now via `for_each_past_step`)

## Deletes
- The `if c.view.built_only` guard (and its T-7319 comment) in `net/cycle.rs` `route_cycle_search`.
- Normal node-table moves (`move_ok` / `turn_ok`) from `StubTurns::past`.
- The duplicated `stub_move_past` / `shunt_spans` loops in `wasm/turns.rs` `waited_ends`.
- No old model, fallback, or save migration exists; save format is unchanged.

## Saved blueprint lines on first load
Constructed lines load in `View::Quickest` (`world/load.rs`), where `cycle_past` is always `false`, so no constructed line changes on load. For saved **blueprint** open simple rail lines (`!line_constructed(l)`), `settle_lines` runs `resplit_routed` in `View::Planned` on every load (`world/load.rs`):
- A saved blueprint line previously falsely flagged `past = true` now has `base_rank.past = false` and keeps its quicker saved route instead of being replaced by a slower resplit.
- A saved blueprint line that genuinely relied on a boundary-join `stub_move_past` turn or a run-1 shunt across an unbuilt cut at a run-0-only one-way stop now has `base_rank.past = true`; if `resplit` finds a non-past candidate, `settle_lines` replaces its saved runs and route on that first load (subsequent save/load changes nothing further). No running trains or money are affected because the line is unbuilt.

## What the player will see
Planned lines no longer accept a slower detour offer or slower reroute by mistake when their ordinary track shares a turn or move with a stub walk past an unbuilt station, or when they reverse in a shunt before an unbuilt station. Constructing an unbuilt station also agrees with whether a running line's turn actually rests on it (`waited_ends` -> `waits_for_stations` -> `wasm/links.rs`), so Construct builds and charges only the waiting crossovers that line truly needs. No new controls, text, or UI changes.
Changelog (track, `--fix`, `--note "fixes unreleased T-7319"`): "Planned lines no longer take a slower detour or reroute when their route shares track with a turn past an unbuilt station".

## Not asked for
None that waits on Anita: the `waited_ends` -> Construct fix changes which waiting crossovers Construct builds/charges for a running line in the shunt/boundary edge cases, which T-7339's goal already asks for.

## 4. Edit time and derived state
- **Edit time ok.** `stub_part` checks `move_ok`/`turn_ok` only on non-empty `st.past` (O(degree) per pair). `for_each_past_step` computes `shunt_spans` only when a run has both a reversal and a `stub_move_past` pair or unbuilt cut, walks the stub stretch only when `stations_only` hits a non-station `stub_move_past` pair, and short-circuits on the first event for `paths_past`/`cycle_past`. No whole-world scan or skipped cache.
- **Derived state: none new.** `StubTurns` is compiled incrementally in `update_stub_turns` and verified against a fresh compile by `compile_stub_turns`.

## Production files
- trainworld/sim/src/track/stubturn.rs#stub_part
- trainworld/sim/src/track/net/cycle.rs#line_run_stops#for_each_past_step#paths_past#cycle_past#route_cycle_search (`line_run_stops` and `for_each_past_step` are new)
- trainworld/sim/src/track/wasm/turns.rs#rests_on_unbuilt#waited_ends
- trainworld/sim/src/track/world/impact.rs#Frozen::capture
- trainworld/sim/src/track/wasm/turns_tests.rs#t7359_planned_cycle_past_agrees_with_search (new)
- trainworld/docs/track-rules.md

## 5. Done command, tests, fixture, budget, estimate
- **Done commands** (budget row: "Trip figures, sim" + `held-saves.mjs` because load calls `resplit_routed`; all allowed for Gemini Neon):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track`
  - `node trainworld/checks/gates.mjs --change fix`
- **Tests:**
  1. Removing the `built_only` guard in `route_cycle_search` immediately exercises all 6 existing `View::Planned` tests that failed in T-7334 (`t5249_remove_platform_with_stopping_lines`, `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`, `t6073_ring_clicked_in_order_keeps_its_order`, `t6283_click_order_does_not_change_the_round_trip`, `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`, `waypoint_row_insertion`) across the full ~1,246-test suite.
  2. `t7359_planned_cycle_past_agrees_with_search` in `wasm/turns_tests.rs` (copying `platform_corridor(true)` from `wasm/plats_tests.rs` for two-way track and the 2-track crossover shunt shape from `t7319_oneway_double_shunt_and_far_turn_run` in `wasm/tram_tests.rs`; if a shape doesn't reproduce in 2 runs, stop and report the shape needed):
     - **Case A (normal move/turn in `StubTurns::past`):** ordinary move/turn is absent from `StubTurns::past`, `cycle_past` in `View::Planned` is `false` (matching `route_cycle().past`), and a slower detour/reroute does not beat it.
     - **Case B (shunt before an unbuilt station + `waited_ends` agreement):** shunt reverses before an unbuilt station while a stub walk past it marks the entry/exit pair in `StubTurns::past`; `route_cycle().past == false`, `cycle_past == false`, `rests_on_unbuilt == false`, and `waited_ends` is empty.
     - **Case C (two-way loop with a real closing `past` join pair):** both laps close onto themselves and the closing join pair is genuinely `stub_move_past`, so `route_cycle().past == true` and `cycle_past == true`.
     - **Case D (one-way stop on run 0, shunt on run 1 ending at that stop):** `cycle_past`, `rests_on_unbuilt`, `waited_ends`, and `Frozen::capture` use run 1's own stops so the shunt is skipped and not flagged `past`.
     - **Case E (two-way middle piece holding unbuilt station `U` inside a one-way stub walk):** even though the pair at `U` is dropped from `StubTurns::past`, `rests_on_unbuilt` is `true` and `waited_ends` reports the turning stop for `U`.
- **Stop rule:** any failure in `agent_cargo.py test --full` (including `compile_stub_turns` or the unconditional `cycle_past` assertion) or any route change in `held-saves.mjs` stops the run.
- **Estimate:** ~110–140 lines across 5 Rust files + `--full` suite + WASM + `held-saves.mjs` (comparable to T-7334/T-7354 in `notes/landings.jsonl`): **60–75 minutes**. Builder: **Gemini Neon**.

VERDICT: simplest
