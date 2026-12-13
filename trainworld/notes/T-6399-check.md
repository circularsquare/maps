VERDICT: simplest
- Changes stay inside one function, [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L420-L509) (`quickest_runs`), reusing `route_search::line_cycle_cost` and `platforms::choose_runs_in`'s existing `initial` bound rather than caching `best_runs`' slot price (which `price_slots` clamps with `b.1.min(cost)` at [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L746)).
- Skipping own-order pricing can never let a slower order win: when no candidate passes `solve.cost(&indices) + EPS < own`, `quickest_runs` returns `None` and commits `d`; when any candidate passes (after `seen` and pin checks), own order is priced lazily with `initial: None` before that candidate, and a candidate only wins on `cost + EPS < best` ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L502)).

2. edit time ok
- Removes unconditional own-order router pricing ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L449)) and skips router-pricing candidates the table ranks no better; `line_cycle_cost` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L22-L26)) is pure path arithmetic with no search.
- Passing candidates use `choose_runs_in(..., Some(best))` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L692-L696)), keeping `limit = INF` when `auto_xo && run_ends(cand) != d0_ends` so new turnbacks aren't cut. No whole-world scan in a loop.

3. derived state: none
- `HopTable` memo is unchanged; `own` and `best` are local to one `quickest_runs` call. Zero overlap with T-6017's files.

4. visible: as asked
- Faster stop clicks only; the narrow order difference (a `greedy`/`axis` candidate the table misjudges due to flat `XO_TIE_S` or one-way-by-track `limited` estimation) stays within L3's recorded lie ([DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L22)).

4b. limits: replacing `+ 4` with `+ PRICED` in [scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L211) removes the upper bound on how many router pricings `quickest_runs` may run
- All four stop rules compare against master's path in the same run/session (no fixed ms/MB numbers).
- Fix: keep an explicit cap on `PRICED` (e.g. `assert!(priced <= 4)` alongside `warm[routes] <= warm_off + priced`, or `assert_eq!(priced, 0)` when the scan line's order doesn't change) so a regression that prices many orders can't slip past `warm_off + PRICED`.

5. gaps: two small implementation details to fix; readers, done command, and callers match master
- **Reset `PRICED` per call:** `edit_scans_real_nyc` calls `a.drop_stop(l, 0)` at [scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L160) before the measured `add_stop` at `:205`, so `quickest_runs` must reset `PRICED` at entry (like `WIDE.set(...)` overwrites at `:487`), not only increment it.
- **Step 2 radius expansion and `distance`/`near`:** `HopTable::hop` re-searches cleanly when `limit` rises (`misses` checks `old < limit` at [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L112)), and `filter(|s| s.is_finite())` should guard `line_cycle_cost` too. However, when Step 1's stored round trip is smaller than the edit's hop and Step 2 raises `solve.limit` and clears `solve.steps` (`:465-481`), `solve.distance` and `solve.near` still reflect the smaller radius (`INF` for the far station, so on a >9-stop line `near` falls back to station-id order and `Solve::cost`'s `limited` branch at `:283` computes `INF + INF - INF = NaN`). Rare (extending a >9-stop line past its whole prior round trip), but worth refreshing `distance`/`near` from `table.times` if Step 2 triggers (or noting as accepted).
- **Readers verified:** `quickest_runs` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L839)), `choose_runs_in` (`platforms.rs:765, :776`), `choose_runs_cost` (`lines.rs:465-466`, `order_table.rs:447`), `line_cycle_cost` (all 9 call sites match), `prepare_with` (`order_table.rs:64, :451`), and `WIDE` (`scan_tests.rs:181, :208`) all match the plan's table.

CHECK: PASS WITH FIXES
