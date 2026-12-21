# T-7359 plan: planned lines agree on unbuilt-track reliance (`past`)

Revised 12-21 after three plan reads (`notes/T-7359-read-saves.md`, `notes/T-7359-read-readers.md`). **Tally for T-7323: 3 of 3 findings held up (0 rejected):**
1. **Load-time `resplit_routed` on blueprint saves (`read-saves` #1) — held:** `settle_lines` (`world/load.rs`) runs `resplit_routed` on every load in `View::Planned` for open simple blueprint lines (`!line_constructed(l)`). Documented below under "Saved blueprint lines on first load".
2. **`waited_ends` out of sync with `paths_past` (`read-readers` #1) — held:** `waited_ends` (`wasm/turns.rs`) duplicated `paths_past`'s scan without skipping shunt spans or checking join pairs. Both now share one helper (`Network::for_each_past_step`).
3. **Join-pair rule wrong for two-way loops (`read-readers` #2) — held:** two-way loops close each lap onto itself `(r0.last(), r0[0])` and `(r1.last(), r1[0])` (`cycle.rs`, `invariants.rs` `runs_gap`), not cross-run. Fixed via explicit `is_loop: bool`.

Nothing was built, run, or measured; all findings are read from master's code. Paths in the text are under `trainworld/sim/src/track/` unless prefixed with `trainworld/`.

**At the top**
- **Approach differs from TASKS.md's guess:** TASKS.md suggested storing the search's `past` boolean on the line. That does not work: `past` is a property of `(stored path, current network, View)` — it flips without re-routing whenever a station is placed on a turnback (`relay_station_ops` -> `rests_on_unbuilt`), whenever track/stations are constructed, or when queried in a different `View` (`Planned`, `Quickest`, `AsBuilt`, T-7339's `Waiting`) or on an old save. Storing it on `LineData` would add stale derived state and still require `cycle_past`/`paths_past`. Instead, this plan fixes the root causes in `StubTurns::past` and puts `paths_past`, `cycle_past`, and `waited_ends` behind one shared step walker.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. Only R33's check column adds the 1 new test (R33 has 4 named tests today; `checks/track-rules.mjs` allows 5).
- **Goals (`trainworld/GOALS.md`):** none further away. No new refusal, rollback, or undone edit; save format is unchanged.

## 1. Simplest model and invariant
**Why the two places disagree today:**
1. `StubTurns::past` (`stubturn.rs`) is documented as *"Subset of `moves` offered only by a walk that passed an unbuilt station or unbuilt crossover on built track."* In `stub_part`, `st.past` drops pairs in `unmarked` (other stub walks) but never drops pairs already offered by the normal node tables (`move_ok` / `turn_ok`). In `train_steps` (`net/steps.rs`), `Move` and `Turn` have `past = waits_on(view, q)` (`false` in `View::Planned`), so `Pass::search` takes the normal `Move`/`Turn` with `past = false`, while `paths_past` sees `stub_move_past(w[0], w[1]) == true` and falsely marks the stored route `past = true`. That is why 6 existing tests failed T-7334's `cycle_past` assertion under `View::Planned` and forced the `if c.view.built_only` guard in `route_cycle_search`.
2. When a route takes a `Shunt` (reversing before any unbuilt station cut), `train_steps` uses `StepKind::Shunt` + `StepKind::ShuntOut` (`past = false` in `Planned` unless a shunt leg crosses an unbuilt station cut) and skips `StepKind::Stub` on `shunt_out_ok`. Both `paths_past` and `waited_ends` test `stub_move_past` on every interior pair without skipping shunt spans `(k - m - 1)..=(k + m - 1)`, omit boundary join pairs, and `cycle_past` passes `c.runs[0]` for both runs instead of each run's own `c.runs[r]`.

**Invariant:** `StubTurns::past` holds only stub-only moves (never a pair accepted by `move_ok` or `turn_ok`), and **one** walker (`Network::for_each_past_step`) defines every `past` step of `[run0, run1]` — skipping shunt spans for `stub_move_past`, checking shunt cuts via each run's own `shunt_spans`, and checking boundary join pairs per `is_loop` (each lap onto itself for loops, cross-run for open lines). `paths_past`, `cycle_past`, and `waited_ends` all read that one walker. As a result, `prop.cycle.past == net.cycle_past(c, &prop.cycle.runs)` holds for **every** `View` (`Planned`, `Quickest`, `AsBuilt`, and T-7339's `Waiting`), and `rests_on_unbuilt` and `waited_ends` always agree.

**Why nothing simpler works:**
- Storing `past` on `LineData` goes stale on edits, cannot answer `View`-dependent callers or `rests_on_unbuilt`, and leaves `waited_ends` reading false positives from `StubTurns::past`.
- Fixing `paths_past` and `waited_ends` separately keeps two hand-synced copies of the same shunt-span and join-pair rules.

## 2. Places that change
- **`stubturn.rs` `stub_part`:** when retaining `st.past`, also drop any `(p, q)` where `self.move_ok(p, q) || self.turn_ok(p, q)`. (`update_stub_turns` runs in `net/derive.rs` after node tables are compiled, over `reached_edges`, and `compile_stub_turns` verifies incremental == fresh.)
- **`net/cycle.rs` `for_each_past_step` (new), `paths_past`, `cycle_past`, `route_cycle_search`:**
  - `for_each_past_step(is_loop, run_stops, paths, stations_only, visitor)` visits every real `past` event and stops early when `visitor` returns `true`:
    - Per run `r`: compute `shunt_spans(e, run_stops[r], paths[r])` only when `paths[r]` has a reversal (`turns_back`) and either a `stub_move_past` pair or an unbuilt cut. Yield non-shunt interior `stub_move_past` pairs (index `i` outside `(k - m - 1)..=(k + m - 1)` for every span `(k, m)`), filtered by `!stations_only || unbuilt station at path_nodes(p).1`; yield each shunt cut `h` in `path[k - m..k - 1]` with `at_cut(h)` and unbuilt station at `path_nodes(h).1` (passing `run`, `k - m`, and the station node).
    - Boundary join pairs (checked with the same `stub_move_past` and `stations_only` filter): when `is_loop`, `(r0.last(), r0[0])` and (if non-empty) `(r1.last(), r1[0])`; when `!is_loop` and both non-empty, `(r0.last(), r1[0])` and `(r1.last(), r0[0])`.
  - `paths_past(is_loop, stops, paths, stations_only)` calls `for_each_past_step` with `[stops, stops]` and returns `true` on the first event.
  - `cycle_past` calls `for_each_past_step` with `is_loop = c.one_way || stops_closed(c.runs[0])` and `c.runs` (each run's own stops).
  - `route_cycle_search`: remove the `if c.view.built_only` guard and its T-7319 comment so `assert_eq!(prop.cycle.past, self.cycle_past(c, &prop.cycle.runs), ...)` runs for every `View` under `#[cfg(test)]`.
- **`wasm/turns.rs` `rests_on_unbuilt`, `waited_ends`:**
  - `rests_on_unbuilt` passes `is_loop = net.line_runs_once(l) || stops_closed(net.line_stops(l))` to `paths_past`.
  - `waited_ends` replaces its duplicated interior-pair and shunt-cut loops with one call to `net.for_each_past_step` (`stations_only = true`, same `is_loop`, `[stops, stops]`), filtering the yielded station node by `only_stations` and mapping each stub event via `stub_stop` (for boundary joins, checking both the arrival and departure ends) and each shunt-cut event via the existing backward stop scan from `k - m`.
- **`world/impact.rs` `Frozen::capture`:** pass `is_loop = net.line_runs_once(l) || stops_closed(net.line_stops(l))` to `paths_past`.
- **`wasm/tram_tests.rs` `t7359_planned_cycle_past_agrees_with_search` (new)** and **`docs/track-rules.md`** (add it to R33's check column).

## 3. Readers, from a search (master)
- **`paths_past`** (owner: `net/cycle.rs` `for_each_past_step` -> `paths_past`):
  - `net/cycle.rs:1515` (def), `:1557` (`cycle_past`)
  - `wasm/turns.rs:823` (`rests_on_unbuilt`), `:859-902` (`waited_ends`, now folded onto `for_each_past_step`)
  - `world/impact.rs:53` (`Frozen::capture`)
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
- The `if c.view.built_only` workaround guard (and its T-7319 comment) in `net/cycle.rs` `route_cycle_search`.
- Normal node-table moves (`move_ok` / `turn_ok`) from `StubTurns::past`.
- The duplicated `stub_move_past` / `shunt_spans` loops in `wasm/turns.rs` `waited_ends`.
- No old model, fallback, or save migration exists; save format is unchanged.

## Saved blueprint lines on first load
Constructed lines load in `View::Quickest` (`world/load.rs`), where `cycle_past` is always `false`, so no constructed line changes on load. For saved **blueprint** open simple rail lines (`!line_constructed(l)`), `settle_lines` runs `resplit_routed` in `View::Planned` on every load (`world/load.rs`):
- A saved blueprint line that was previously falsely flagged `past = true` (normal `Move`/`Turn` or non-cut shunt pair in `StubTurns::past`) now has `base_rank.past = false` and keeps its quicker saved route instead of being replaced by a slower resplit.
- Conversely, a saved blueprint line that genuinely relied on a boundary-join `stub_move_past` turn or a run-1 shunt across an unbuilt cut at a one-way stop listed only in `c.runs[0]` now has `base_rank.past = true`; if `resplit` finds a non-past candidate, `settle_lines` replaces its saved runs and route on that first load (subsequent save/load changes nothing further). No running trains or money are affected because the line is unbuilt.

## What the player will see
Planned lines no longer accept a slower detour offer or slower reroute by mistake when their ordinary track shares a turn or move with a stub walk past an unbuilt station, or when they reverse in a shunt that stops before an unbuilt station. Constructing an unbuilt station also agrees with whether a line's turn actually rests on it. No new controls, text, or UI changes.
Changelog (track, `--fix`): "Planned lines no longer take a slower detour or reroute when their route shares track with a turn past an unbuilt station".

## Not asked for
None.

## 4. Edit time and derived state
- **Edit time ok.** `stub_part` checks `move_ok`/`turn_ok` only on `st.past` when non-empty (O(degree) per pair). `for_each_past_step` computes `shunt_spans` only when a run has both a reversal and a `stub_move_past` pair or unbuilt cut, and short-circuits on the first event for `paths_past`/`cycle_past`. No whole-world scan, no skipped cache, no extra per-edit work.
- **Derived state: none.** `StubTurns` is compiled incrementally in `update_stub_turns` and verified by `compile_stub_turns`.

## Production files
- trainworld/sim/src/track/stubturn.rs#stub_part
- trainworld/sim/src/track/net/cycle.rs#route_cycle_search#for_each_past_step#paths_past#cycle_past (`for_each_past_step` is new)
- trainworld/sim/src/track/wasm/turns.rs#rests_on_unbuilt#waited_ends
- trainworld/sim/src/track/world/impact.rs#Frozen::capture
- trainworld/sim/src/track/wasm/tram_tests.rs#t7359_planned_cycle_past_agrees_with_search (new)
- trainworld/docs/track-rules.md

## 5. Done command, tests, fixture, budget, estimate
- **Done commands** (all allowed for Gemini Neon; budget row: "Trip figures, sim" — Rust full suite, no app/WASM/game run needed since `app/` and WASM exports are untouched):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `node trainworld/checks/gates.mjs --change fix`
- **Tests:**
  1. Removing the `built_only` guard in `route_cycle_search` immediately checks all 6 existing `View::Planned` tests that failed in T-7334 (`t5249_remove_platform_with_stopping_lines`, `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`, `t6073_ring_clicked_in_order_keeps_its_order`, `t6283_click_order_does_not_change_the_round_trip`, `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`, `waypoint_row_insert...`) plus every two-way loop and shunt test across the ~1,246-test suite.
  2. `t7359_planned_cycle_past_agrees_with_search` (in `wasm/tram_tests.rs`, copying the 2-track crossover shunt shape from `t7319_oneway_double_shunt_and_far_turn_run` and a two-way corridor beside an unbuilt station from `t5249_remove_platform_with_stopping_lines`; if a shape doesn't reproduce in 2 runs, stop and report the shape needed):
     - **Case A (normal move/turn in `StubTurns::past`):** show a planned line's ordinary move/turn is absent from `StubTurns::past`, `cycle_past` in `View::Planned` is `false` (matching `route_cycle().past`), and a slower detour/reroute does not beat it.
     - **Case B (shunt before an unbuilt station + `waited_ends` agreement):** show a line whose shunt reverses before an unbuilt station (while a stub walk past that station puts the shunt's entry/exit pair in `StubTurns::past`) has `route_cycle().past == false`, `cycle_past == false`, and `waited_ends` empty.
     - **Case C (two-way loop join pairs):** show `cycle_past` closes each lap onto itself on a two-way loop, matching `route_cycle().past`.
- **Stop rule:** any failure in `agent_cargo.py test --full` (including `compile_stub_turns` or the unconditional `cycle_past` assertion in any `View`) stops the run.
- **Estimate:** small sim fix across 4 Rust files (~80–110 lines total, comparable to T-7354/T-7334's scoped fixes in `notes/landings.jsonl`) plus `--full` suite: **50–65 minutes**. Builder: **Gemini Neon**.

VERDICT: simplest
