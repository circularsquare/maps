# T-7359 plan: planned lines agree on unbuilt-track reliance (`past`)

Written 12-21 by a read-only planner against master. Nothing was built, run, or measured; all findings are read from master's code. Paths in the text are under `trainworld/sim/src/track/` unless prefixed with `trainworld/`.

**At the top**
- **Approach differs from TASKS.md's guess:** TASKS.md suggested storing the search's `past` boolean on the line. That does not work: `past` is a property of `(stored path, current network, View)` — it flips without re-routing whenever a station is placed on a turnback (`relay_station_ops` -> `rests_on_unbuilt`), whenever track/stations are constructed, or when queried in a different `View` (`Planned`, `Quickest`, `AsBuilt`, T-7339's `Waiting`) or on an old save. Storing it on `LineData` would add stale derived state and still require `cycle_past`/`paths_past`. Instead, this plan fixes the two exact causes of disagreement between `StubTurns::past` / `paths_past` and `Pass::search`.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. Only R33's check column adds the 1 new test (R33 has 4 named tests today; `checks/track-rules.mjs` allows 5).
- **Goals (`trainworld/GOALS.md`):** none further away. No new refusal, rollback, or undone edit; saves are unchanged.

## 1. Simplest model and invariant
**Why the two places disagree today:**
1. `StubTurns::past` (`stubturn.rs`) is documented as *"Subset of `moves` offered only by a walk that passed an unbuilt station or unbuilt crossover on built track."* In `stub_part`, `st.past` drops pairs in `unmarked` (other stub walks) but never drops pairs already offered by the normal node tables (`move_ok` / `turn_ok`). In `train_steps` (`net/steps.rs`), `Move` and `Turn` have `past = waits_on(view, q)` (`false` in `View::Planned`), so `Pass::search` takes the normal `Move`/`Turn` with `past = false`, while `paths_past` sees `stub_move_past(w[0], w[1]) == true` and falsely marks the stored route `past = true`. That is why 6 existing tests failed T-7334's `cycle_past` assertion under `View::Planned` and forced the `if c.view.built_only` guard in `route_cycle_search`.
2. When a route takes a `Shunt` (reversing before any unbuilt station cut), `train_steps` uses `StepKind::Shunt` + `StepKind::ShuntOut` (`past = false` in `Planned` unless a shunt leg crosses an unbuilt station cut) and skips `StepKind::Stub` on `shunt_out_ok`. In `paths_past`, `path.windows(2)` still tests `stub_move_past` on every pair inside and at the entry/exit of the shunt span, so a shunt whose entry/exit pair also belongs to a `passed` stub walk is falsely marked `past = true`. In addition, `cycle_past` passes `c.runs[0]` for both runs instead of each run's own stops `c.runs[r]`, and `paths_past` does not check the run-to-run / closing join pair.

**Invariant:** `StubTurns::past` holds only stub-only moves (never a pair accepted by `move_ok` or `turn_ok`), and `paths_past` evaluates `stub_move_past` only on non-shunt steps (with each run's own stops for `shunt_spans`, plus the run-to-run / closing join pair). As a result, `prop.cycle.past == net.cycle_past(c, &prop.cycle.runs)` holds for **every** `View` (`Planned`, `Quickest`, `AsBuilt`, and T-7339's `Waiting`).

**Why nothing simpler works:**
- Storing `past` on `LineData` goes stale on station placement, construction, and crossover edits, cannot answer `View`-dependent callers (`turn_offers`, `resplit_routed`, `search_one`'s capped fallback, `rests_on_unbuilt`), and leaves `waited_ends` reading false positives from `StubTurns::past`.
- Filtering `move_ok`/`turn_ok` only inside `paths_past` would leave `StubTurns::past` polluted for `waited_ends` (`wasm/turns.rs`) and `order_table.rs`. Filtering in `stub_part` fixes the single source of truth for every reader.

## 2. Places that change
- **`stubturn.rs` `stub_part`:** when retaining `st.past`, also drop any `(p, q)` where `self.move_ok(p, q) || self.turn_ok(p, q)`. (`update_stub_turns` runs in `net/derive.rs` after node tables are compiled, over the full connected `reached_edges` component, and `compile_stub_turns` verifies incremental == fresh.)
- **`net/cycle.rs` `path_past` (new private helper), `paths_past`, `cycle_past`:**
  - Extract per-run check `path_past(e, stops, path, stations_only)` that computes `shunt_spans(e, stops, path)` only when the path has a reversal (`turns_back`) and either a `stub_move_past` pair or an unbuilt cut; skip `stub_move_past` on indices inside any shunt span `(k - m - 1)..=(k + m - 1)` (entry, in-legs, reversal, out-legs, exit — the same span `wrong_cost` excludes), and check `at_cut` on `path[k - m..k - 1]` as today.
  - Also check `stub_move_past` on the run-to-run / closing join pairs (`(r0.last(), r1[0])` and `(r1.last(), r0[0])`, or `(r0.last(), r0[0])` when `r1` is empty) so a boundary stub turn cannot be missed.
  - `paths_past(stops, paths, stations_only)` delegates to `path_past` with `stops` for both runs (keeping its signature for `wasm/turns.rs` and `world/impact.rs`); `cycle_past` calls `path_past` with each run's own `c.runs[r]`.
- **`net/cycle.rs` `route_cycle_search`:** remove the `if c.view.built_only` guard and its T-7319 comment so `assert_eq!(prop.cycle.past, self.cycle_past(c, &prop.cycle.runs), ...)` runs for every `View` under `#[cfg(test)]`.
- **`wasm/tram_tests.rs` `t7359_planned_cycle_past_agrees_with_search` (new):** one `#[test]` covering two cases (R33's 5th test slot).
- **`docs/track-rules.md`:** add `t7359_planned_cycle_past_agrees_with_search` to R33's check column.

## 3. Readers, from a search (master)
- **`paths_past`** (owner: `net/cycle.rs` `paths_past` / `path_past`):
  - `net/cycle.rs:1515` (def), `:1557` (`cycle_past`)
  - `wasm/turns.rs:823` (`rests_on_unbuilt`)
  - `world/impact.rs:53` (`Frozen::capture`)
- **`cycle_past` & `cycle_rank`** (owner: `net/cycle.rs` `cycle_past`):
  - `net/cycle.rs:1390` (`route_cycle_search` test assert), `:1488` (`search_one` capped fallback), `:1556` (def), `:1577-1578` (`cycle_rank`)
  - `runs.rs:1093`, `:1097` (`resplit_routed`)
  - `wasm/order_table.rs:515` (`quickest_runs`)
  - `wasm/route_search.rs:128`, `:144` (`turn_offers`)
  - `world/impact.rs:329` (`rederive_ops`)
  - `wasm/tram_tests.rs:1581`, `:1583` (`t7334_blueprint_platform_not_taken_over_built_platform`)
- **Second place — `Pass::search` / `train_steps` / `stub_move_past`** (owner: `stubturn.rs` `StubTurns::past` via `stub_part`):
  - `stubturn.rs:520` (`stub_move_past`), `:570` (`stub_steps` -> `net/steps.rs:78` `train_steps`, `wasm/order_table.rs:88`, `:199`)
  - `net/cycle.rs:893` (`Pass::next`), `:1519` (`paths_past`)
  - `wasm/turns.rs:878` (`waited_ends`)

## Deletes
- The `if c.view.built_only` workaround guard (and its T-7319 comment) around the `cycle_past` assertion in `net/cycle.rs` `route_cycle_search`.
- Normal node-table moves (`move_ok` / `turn_ok`) from `StubTurns::past`.
- No old model, fallback, or save migration exists; saves are unchanged.

## What the player will see
Planned lines no longer accept a slower detour offer or slower reroute by mistake when their ordinary track shares a turn or move with a stub walk past an unbuilt station, or when they reverse in a shunt that stops before an unbuilt station. No new controls, text, or UI changes.
Changelog (track, `--fix`): "Planned lines no longer take a slower detour or reroute when their route shares track with a turn past an unbuilt station".

## Not asked for
None.

## 4. Edit time and derived state
- **Edit time ok.** `stub_part` checks `move_ok`/`turn_ok` only on `st.past` when non-empty (empty for most singles; O(degree) per pair when non-empty). `path_past` computes `shunt_spans` only when the path has both a reversal and a `stub_move_past` pair or unbuilt cut. No whole-world scan, no skipped cache, no extra per-edit or per-preview work.
- **Derived state: none.** `StubTurns` is already compiled incrementally in `update_stub_turns` and verified against a fresh compile by `compile_stub_turns`.

## Production files
- trainworld/sim/src/track/stubturn.rs#stub_part
- trainworld/sim/src/track/net/cycle.rs#route_cycle_search#path_past#paths_past#cycle_past (`path_past` is new)
- trainworld/sim/src/track/wasm/tram_tests.rs#t7359_planned_cycle_past_agrees_with_search (new)
- trainworld/docs/track-rules.md

## 5. Done command, tests, fixture, budget, estimate
- **Done commands** (all allowed for Gemini Neon; budget row: "Trip figures, sim" — Rust full suite, no app/WASM/game run needed since `app/` and WASM exports are untouched):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `node trainworld/checks/gates.mjs --change fix`
- **Tests:**
  1. Removing the `built_only` guard in `route_cycle_search` immediately exercises all 6 existing `View::Planned` tests that failed in T-7334 (`t5249_remove_platform_with_stopping_lines`, `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`, `t6073_ring_clicked_in_order_keeps_its_order`, `t6283_click_order_does_not_change_the_round_trip`, `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`, `waypoint_row_insert...`) plus the entire ~1,246-test suite.
  2. `t7359_planned_cycle_past_agrees_with_search` (in `wasm/tram_tests.rs`, copying the 2-track crossover shunt shape from `t7319_oneway_double_shunt_and_far_turn_run` and a two-way corridor beside an unbuilt station from `t5249_remove_platform_with_stopping_lines`; if a shape doesn't reproduce in 2 runs, stop and report the shape needed):
     - **Case A (normal move/turn in `StubTurns::past`):** show a planned line's ordinary move/turn is absent from `StubTurns::past`, `cycle_past` in `View::Planned` is `false` (matching `route_cycle().past`), and a slower detour/reroute does not beat it.
     - **Case B (shunt before an unbuilt station):** show a planned line whose shunt reverses before an unbuilt station (while a stub walk past that station puts the shunt's entry/exit pair in `StubTurns::past`) has `route_cycle().past == false` and `cycle_past == false` in `View::Planned`.
- **Stop rule:** any failure in `agent_cargo.py test --full` (including `compile_stub_turns` or the now-unconditional `cycle_past` assertion in any `View`) stops the run.
- **Estimate:** recent small sim fixes in `notes/landings.jsonl` (T-7348 +10/-15, T-7354 +41/-22, T-7378 +37/-5) are tiny edits; with `--full` test run and 1 new test (~50–70 lines total), **40–55 minutes**. Builder: **Gemini Neon**.

VERDICT: simplest
