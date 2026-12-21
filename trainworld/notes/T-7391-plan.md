# T-7391 plan: single-entry leaf destinations reuse one entry search

**Call made mid-build, 12-21 16:53 (orchestrator, answering t7391-count's question 1):** Go on without the check file (it reached master after your tree was made; you can read it at C:/Users/anita/projects/maps/trainworld/notes/T-7391-check.md). What you need from it: a branch is a connected group of master's leaf stations (leaf_ix, chain) joined by rides; its entries are the distinct non-leaf route nodes a train rides from into the branch, counting only directions a train serves; two-entry chains are not exact, so count them only for comparison. Scope: count the same searches T-7355 counted for its Idea 1 table (the skims searches DemandApi does, one per wanted station, S as in that table), so your one-entry and two-entry sums can be checked against its net figures 321, 214, 117 and 215. Leave the inter-city market's own searches out, and say in one line how many there are if that is free to read. Give each of the 5 periods and their total; where T-7355 used one period or a union, use the same for the comparison and say which. Question: "trainworld/notes/T-7391-check.md is missing from this worktree (only T-7391-plan.md exists under trainworld/notes/T-7391*). Should I proceed without it using T-7391-plan.md, T-7355.md, and search.rs, or is there a key finding from T-7391-check.md I need (e.g. exact definition of branch/entry or period/pass handling)? I will proceed by inspecting the snapshot metadata and search.rs while waiting; also confirming whether S and branch counts should be counted over all populations in each save (commutes + everyday + market, or just DemandApi/skims) and in all 5 periods (PERIODS = 0..5) using Netwo"

Written against master. Paths are under `trainworld/` unless noted.

## Differences from the task note and T-7355's table (read first)
1. **Only single-entry leaf components (`e = 1`, plus isolated `e = 0`) are exact; two-entry interior chains (`e = 2`) stay direct searches.** Under Spiess-Florian pooling (`pool_cost`, [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L2286-L2300)), a station outside an interior chain `c_0 -- u_1..u_k -- c_1` with lines toward both `c_0` and `c_1` within `wait_spread` pools them, lowering `dist` below `min(S(r_0) + D_0(j), S(r_1) + D_1(j))` and propagating that lower cost upstream. `notes/T-7355.md` counted both (`ber-10`: 47 dead-end / 125 interior = 214 net saved; `nyc-10`: 43 / 93 = 321; `bel-10`: 13 / 18 = 117; `bel-all`: 45 / 90 = 215). Single-entry exactness covers dead-end branches, one-way loops/circles with one hub, and one-way interior stretches — roughly half of T-7355's 19–31% (worker reports exact counts on `ber-10` and `nyc-10`).
2. **Mathematically exact, not `f32::to_bits()` `loads hash`-identical.** Shifting `S(r_0)`'s `dist` by `+ D_0(j)` gives bit-identical strategies (`next`, `board`, `change`, `share`, `start`, `entry_dep`) and algebraically identical costs, but IEEE 754 `f32` addition is not associative (`(D_0 + w_1) + w_2` vs `(w_1 + w_2) + D_0`), shifting `dist` and `Loads` by ~1–3 ULPs (~1e-6). Per `CLAUDE.md` ("No bit-exact rule"), verify bit-exact strategies, `|rail_trips_diff| / rail_trips < 1e-6`, and max line drift `< 0.001%` against `PLAIN_SEARCH`, rather than demanding identical `f32::to_bits()` `loads hash`.

## Goals and track rules
- **Goals (`trainworld/GOALS.md`):** Serves Performance 2; makes no goal further away.
- **Track rules (`docs/track-rules.md`):** 0 rows added, 0 rows removed (demand kernel only).

## Simplest model and invariant
- **One owner (`DestSearch` in `sim/src/demand/kernel/search.rs`)**: materialize each leaf destination's normal `DestStrategy` and `Skims` column from a cached entry search `S(r_0)` inside `DestSearch` / `skims_extend`. Zero changes to `Skims` layout, mode choice, assignment, everyday, intercity, or trip explorer — and `IntercityApi::pass_searched_in` (`Columns::Search`) gets the speedup automatically.
- **Invariant:** Reuse T-2652's `leaf_ix` / `chain` ([search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L1894-L1917)) plus `g.st_walk_off[u] == g.st_walk_off[u + 1]` (already true by `near` symmetry). Group leaves into connected components `C` over ride edges `(rn[r].prev -> r)` where both endpoints have `chain == true`. Let `Entries(C)` be the set of distinct non-leaf route nodes `p` with `rn_next[p]` in `C`. Whenever `Entries(C) == {r_0}` (size 1), every path from `G \ C` to any `u_j in C` passes through `r_0` with additive tail `D_0(j)` (sum of `adj_cost` along `r_0 -> ... -> u_j`, including crowded `fac`). Thus one reverse search `S(r_0)` rooted at `r_0` (`dist = 0`, `next[s + r_0] = s + f_1`, `ride[r_0] = 0`, `alight[f_1] = (u_1, 0)`) gives the exact strategy on `G \ C` for every `u_j in C`.
- **Why nothing simpler works:** Copying `sk.strategy(c_0)` fails because riders already on line `L` stay on board through `c_0` without paying transfer + wait + `rn_left`; rooting at route node `r_0` preserves same-line boardings and `rn_left` at `c_0`. Leaving `Skims` virtual/indirect would duplicate leaf-splicing across 6 readers (mode, fans, assign, everyday, intercity, trip explorer) and break non-linear fares (`ZoneWork`, `trip_km`, `trip_base_mul`, `trip_ends`).
- **Edge cases handled automatically:**
  - **Same-line boardings & `rn_left` / crowded `adj_cost`:** `S(r_0)` sets `next[s + r_0] = s + f_1` (on-train), so `r_0` offers at `0 + rn_left[r_0]` and relaxes `rn[r_0].prev` at `prev_cost` (crowded); local walk in `C` accumulates crowded `prev_cost` and `rn_left` per hop.
  - **Circles & through-running (`line_on`):** Two-way circles have `|Entries(C)| >= 2` and stay direct; one-way circles with one hub have `|Entries(C)| == 1` and work via `S(r_0)`.
  - **Non-linear fares (`FareCurve`, `FareZones`, `rn_base_mul`, `st_base_at`, `rn_in`/`rn_out`):** `DestSearch::run_by` runs its existing `ZoneWork`, `trip_km`, `trip_km_on`, `trip_base_mul`, `trip_ends`, and `entry_costs` unchanged on the spliced `DestStrategy`.

## Changes
- **`sim/src/demand/kernel/search.rs`**
  - `Search` & `Search::new`: compute single-entry leaf components (`leaf_comp`, `comp_entry`, `comp_first`, `comp_leaves`) from `leaf_ix`, `lf_off`, `lf_rn`, `chain`, and `st_walk_off` (O(nr)).
  - `EntrySnap` (new) & `Search::run_entry` (new): run reverse search from `r_0` (`dist[s + r_0] = 0.0`, `ride[r_0] = 0.0`, `next[s + r_0] = s + f_1`, `alight[f_1] = (u_1, 0)`), run `leaf_join` only on leaves outside `C`, run `late_fix` with `next[s + r_0]` temporarily `NONE` then restore `s + f_1`, and snapshot `dist`, `next`, `board`, `offer`, `order`, `cn`/`cn_bits`, `share` (plus raw `SharesBuild` entries for the rare case a leaf in `C` accepts >1 departure), `start`, and (when `entries`) `entry`/`entry_dep`.
  - `Search::splice_leaf` (new): walk backwards locally from `dst`'s `lf_rn` inside `C` to get local `dist`/`next`/`offer`/`local_order` and `D_0(j)` at `r_0`; copy `EntrySnap` into `self` with `+ D_0(j)` on `G \ C`'s `dist` and `offer` (preserving `local_order` ahead of `snap.order` so topological order holds); run `leaf_join` on `C \ {dst}` (appending to `order` and updating `share` only if a leaf accepted >1 departure).
  - `DestSearch` & `DestSearch::run_by`: add 1-slot `entry_cache: Option<(usize, EntrySnap)>` (plus `#[cfg(test)]` `spliced: u64` counter). When `dst` is in a single-entry component (and `skims_extend` enabled it or `entry_cache` hits), populate `self.q` via `splice_leaf` instead of `self.q.run(dst)`, then execute existing post-search fare/entry/start logic unchanged.
  - `skims_extend`: group `todo` by single-entry component; only use `entry_cache` for components with `>= 2` wanted leaves (single wanted leaf runs `Search::run(dst)` directly so we never do more searches than master). Process each component's leaves back-to-back so peak extra memory is 1 `EntrySnap`. Shift `snap.wm` by `+ W_0(j)` (sum of `rn_ride` along `r_0 -> ... -> dst`) for `G \ C` and compute `wm` locally on `C` (or run `walk_column` on `d.view()`).
  - `DestSearch::check_plain`: keep `next`, `board`, `change`, `share`, `sorted(order)`, and topological order bit-exact; for spliced destinations, compare `dist` and `offer` within `1e-4` instead of `to_bits()`.
- **`sim/src/demand/kernel/tests.rs`**
  - `leaf_stations_leave_every_strategy_as_it_was`: compare `Loads` within `1e-4` on spliced runs (bit-exact on non-spliced), and assert `spliced > 0` on `synth_network()`.
  - `single_entry_leaf_destinations_match_plain_search` (new): prove exact strategies and `r`/`walk`/`Loads`/`trip::routes` within `1e-4` against `PLAIN_SEARCH` on: (a) a dead-end branch (`k = 4`) with `rn_left` and crowded `adj_cost`, (b) a one-way loop with 1 hub, (c) a two-way interior chain (asserts `spliced == 0`), (d) bent `FareCurve` + `FareZones` + `rn_base_mul` + `rn_in`/`rn_out`, and (e) `Columns::Search` (`IntercityApi` path) with `entries = true`.

## Readers, from a search (all unchanged; one owner: `DestSearch` / `skims_extend`)
- **`Skims::r`:** `kernel/mode.rs:35,53,122`; `kernel/fans.rs:31,89,190`; `everyday.rs:1380`; `intercity/logsum.rs:268`; `trip.rs:121,149,281,921`.
- **`Skims::walk` / `walk_max`:** `api/pass.rs:81`; `kernel/mode.rs:330-333,848`; `everyday.rs:1300,1311,1410`; `trip.rs:112,120,177,180,185,288,289`.
- **`Skims::strategy` (`slot`/`next`/`board`/`order`/`change`/`start`/`share`/`entry`/`entry_dep`):** `kernel/assign.rs:185-191`; `everyday.rs:635-665`; `intercity/logsum.rs:270-276,292-294`; `intercity/market_trip.rs:292`; `trip.rs:442-457`.
- **`DestSearch` directly:** `intercity/logsum.rs:247,279,296` (`Columns::Search`); `trip.rs:453` (`waits`).

## Deletes
None. Reuses T-2652's `leaf_ix`, `leaves`, `lf_off`, `lf_rn`, `chain`, `chain_step`, `leaf_join`, `PLAIN_SEARCH`, and `check_plain` without adding a second leaf detector.

## What the player will see
Nothing visible changes: calculating trips runs faster on saves with rail or bus branches, with the same ridership figures. No new player text; no changelog item until before-release timing confirms the speedup.

## Not asked for
- **Interior two-entry leaf chains (`e = 2`):** Leaving them direct keeps zero rider drift, at the cost of roughly half of T-7355's 19–31% search reduction. Should we file a separate follow-up to test an approximate two-entry merge and show you its rider shift on NYC/Berlin?
- **ULP tolerance vs bit-identical `loads hash`:** Confirm that `f32` non-associativity (~1–3 ULP shift in `loads hash`, `< 1e-6` relative in `rail trips`, bit-exact strategies) is acceptable for T-7391 per `CLAUDE.md`'s no bit-exact rule.

## Edit time and derived state
- **Edit time ok:** Cuts `k - 1` full reverse Dijkstra searches per single-entry component of length `k >= 2`; adds one `O(nr)` pass in `Search::new` and `O(n)` memcpy per spliced leaf. No whole-world scan inside stop/pair/line loops, no skipped cache.
- **Derived state: none.** `leaf_comp` is built in `Search::new` from `Graph`; `entry_cache` lives only inside one `DestSearch` pass and drops with it.

## Production files
- `sim/src/demand/kernel/search.rs#Search#Search::new#EntrySnap (new)#Search::run_entry (new)#Search::splice_leaf (new)#DestSearch#DestSearch::run_by#DestSearch::check_plain#skims_extend`
- `sim/src/demand/kernel/tests.rs#leaf_stations_leave_every_strategy_as_it_was#single_entry_leaf_destinations_match_plain_search (new)`

## Done command, fixture, budget
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/edit-work.mjs <tree>` (compares against master in the same run; no invented thresholds)
  - `node trainworld/checks/gates.mjs --change refactor`
- **Searches saved to check:** Assert `spliced > 0` on `synth_network()` and on dead-end branches in `single_entry_leaf_destinations_match_plain_search`; if `ber-10` / `nyc-10` snapshots from T-7355 are present, check single-entry searches saved against T-7355's dead-end counts (47 dead-end chains on `ber-10`, 43 on `nyc-10`) and `|rail_trips_diff| / rail_trips < 1e-6` against `PLAIN_SEARCH`.
- **Fixture:** `network::synth_network()` and `common_test_net` in `sim/src/demand/kernel/tests.rs`. If a shape doesn't reproduce in 2 runs, stop and report the shape needed.
- **Budget:** `Trip figures, sim` row (`agent_cargo.py test --demand --full` + `edit-work.mjs`; orchestrator runs the NYC figure diff at landing; no timed run).

## Estimate
- **Similar work:** ~150–250 line Rust sim tasks in `notes/landings.jsonl` (T-5852, T-5853, T-5685) run ~60–80 min.
- **T-7391:** **60–80 min**, builder **Gemini Neon**.

VERDICT: simplest
