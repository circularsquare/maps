# T-8035 plan: one copy of the selection figures, and no table exports only tests call

**Call made mid-build, 12-27 13:30 (orchestrator, to t8035):** The review passed the code and found one thing: comments and one doc still name deleted functions, and the description of the answer's layout on the Rust side is gone. Fix finding 1 in C:/Users/anita/projects/maps/artifacts/trainworld/review/t8035-T-8035-code-written-20261227132826304775-opus.md (put the layout description beside the function that now writes it), change nothing else. Then rebase onto master once (T-8014, T-7819 and T-8013 land about now; if they are not in yet, rebase on what is there, the landing does the rest), build the WASM, typecheck, gates, agent_cargo.py test --full, and node trainworld/checks/t1148-market-rule.mjs if your rules allow it (on master it gave 3 of 3 PASS); if it is refused, say so and leave it to the landing. No second review if nothing else changes. End the report with Fate: done.

**From its check (T-8035-check.md, simplest, PASS WITH FIXES; these win over the text below):** one worker does T-8035, then T-8032, in one tree and one landing, after T-7840. Run `agent_cargo.py check`, `wasm` and `test --full` without `--tree`. Run t1148-market-rule.mjs in the tree only; the orchestrator gives master's result in the brief. Docs: demand-market.md names `table_rows` and `commute_corridors` in two more places (near lines 52 and 83). The new sum over sampled rail pairs holds to f32 precision (about 1e-6 relative), and the old checks at 1e-9 stay at 1e-9. The holiday test keeps its place totals beside the totals per far zone.


Read 12-27 on master 6456cf59f and in tree t7840's diff (T-7840, hotels inside a zone). Nothing was built or run. Paths without a folder are in
`trainworld/sim/src/demand/intercity/`. Line numbers are master's before T-7840, which moves them a little.
**Starts after T-7840 has landed.** Build it together with T-8032 (one worker, one tree, one landing): both edit `intercity.rs`, `build.rs`,
`corridor_file.rs`, `exports.rs` and `tests.rs`. This one first.

## Rule
A selection's figures come from `selection_all` (every mode) plus `selection_rail` (what rail carries), in the game and in every test. The corridor
table is read through `table_summary`, `place_rows` and `rows_at` in both. Nothing the game runs changes, so no figure can.

Nothing simpler works: hiding the old copy behind `#[cfg(test)]` would still need every change to long trips written three times (T-7842 and T-7840
both had to).

## What was wrong in finding 3
- **Not 11 dead WASM exports. Five are:** `corridor_rows`, `corridor_rows_pairs`, `corridor_rows_trips`, `corridor_rows_commutes`, `corridor_rows_modes`.
- **`corridor_modes` and `corridor_trips` are in use. Keep both:** `bin/market_pack.rs` and the standing check `t1148-market-rule.mjs`.
- `corridor_summary`, `corridor_pairs`, `commute_base`, `selection_flows_day` and `station_flows_dense` are in plain `impl` blocks (selection.rs:234 has no
  `#[wasm_bindgen]`), so they were never in the WASM interface.
- It missed what falls with them: `selection_flows` and `station_flows` (api.rs), `table_rows`, `n_rows`, the stored count `Corridors.rows` and
  `Market::zone_row`. `pair_at` is left with test callers only.
- The note above `selection_rail` says it matches `selection` "to the bit". The tests only ever asked for 1e-9, and for walking the two never matched:
  `selection` gave only the walkers rail takes (negative), the game adds those to the walking with no rail. No test read that number.

## Readers
Searched app, sim, checks, tools, pipeline, docs (wasm/ is generated). Text hits for `selection(` in `api/flows.rs` and `everyday/` are other types' functions.

| Name (defined) | Read by | Verdict |
|---|---|---|
| `selection` (selection.rs:384) | selection.rs:276 (`selection_flows_day`); t4720.rs:40; t7842.rs:176 | delete |
| `selection_flows_day` (selection.rs:275) | api.rs:68; tests.rs:321, 322, 417, 2096, 3076; T-7840's new `holiday_visitors_arrive_at_the_hotels` | test helper on the live path |
| `selection_flows` (api.rs:67) | tests.rs:342, 359, 363, 579, 583, 963, 966, 1364, 1568, 1645, 2345 | test helper |
| `station_flows_dense` (selection.rs:279) | api.rs:75 | delete |
| `station_flows` (api.rs:74) | tests.rs:308, 517, 540, 541, 550, 589, 1640 | test helper over `station_flows_day` |
| `corridor_summary` (selection.rs:239) | tests.rs:192, 227, 306, 1632, 1703 | move to tests.rs |
| `commute_base` (selection.rs:260) | tests.rs:108, 189 | move to tests.rs |
| `commute_corridors` (api.rs:30) | tests.rs:209 | move to tests.rs |
| `corridor_pairs` (selection.rs:255) | tests.rs:108, 189 | delete; tests use `Market::each_corridor` |
| `corridor_modes` (exports.rs:538) | bin/market_pack.rs:97; checks/t1148-market-rule.mjs:37; tests.rs:108, 1420, 1464, 1695 | **keep** |
| `corridor_trips` (exports.rs:739) | checks/t1148-market-rule.mjs:37; tests.rs:108, 189, 852, 2795, 2831; t4199.rs:52; t4632.rs:51 | **keep** |
| `corridor_rows` (exports.rs:551) | tests.rs:110, 132, 156; t4199.rs:53 | delete |
| `corridor_rows_pairs`, `_trips`, `_commutes`, `_modes` (exports.rs:556-583) | tests.rs:113, 132, 156 | delete |
| `table_rows`, `n_rows` (selection.rs:309-337) | the five above only | delete |
| `Corridors.rows` (intercity.rs:1085) | selection.rs:310; filled in at build.rs:515, corridor_file.rs:197, market.rs:563 | delete |
| `Market::zone_row` (market.rs:742) | selection.rs:446 only | delete; `zone_row_each` stays |
| `pair_at` (setup.rs:153) | selection.rs:444; tests.rs:28, 1480, 1519; t2216.rs:137, 177, 290 | `#[cfg(test)]` |
| `Selection::dense`, `StationSel::dense`, `write_zone_xy` (market.rs:656) | the functions above and the `unpack_*` test helpers | `#[cfg(test)]` |

Still used by the game, so they stay: `solvable` and the method `cpair_of` (market_trip.rs), `closed_places`, `e_legs`, `each_table_row`, `ByGid::get`.
The app calls `selection_all_day`, `selection_rail_day`, `shown_selection_rail_day` (demandWorkerQuery.ts:305, 307) and `table_summary`, `place_rows`,
`rows_at` (demandWorkerMarket.ts:42, 62, 92). App comments naming the old functions: demandProtocol.ts:381, 386, 655, 657.
Docs naming them: demand-market.md:84, 184, 190; demand-runtime.md:458; code-map.md:171 (file list).

## Change
1. **Test helpers.** `selection_flows_day` becomes test-only and adds `unpack_selection` of `selection_all_day` (over `solved_mask`) and `unpack_rail` of
   `selection_rail_day`. `selection_flows` is that on a weekday. `station_flows` is `unpack_station` of `station_flows_day` on a weekday. Same names and layout, so
   the 20 or so tests that call them keep their bodies and expected results, and now check what the game runs.
2. **Delete** `selection` and everything marked delete. Its note on `air` moves to `selection_all`. The note above `selection_rail` says what it adds to.
3. **Table tests.** One helper in tests.rs builds the table from `each_corridor`, `corridor_trips`, `cw.commute` and `corridor_modes`: the corridors with trips or
   commutes, ascending, with their six numbers. `place_rows_are_the_table_rows_of_a_place` and `summary_is_the_table` compare with it, still to the bit.
   `corridor_rows_are_the_corridors_with_trips` tested only the deleted functions and goes. In t4199.rs the `corridor_rows` line goes: `place_rows` of every place, compared
   there already, has each row's corridor.
4. **Tests that lose the old copy as their comparison** (see below).
5. **Last, moves only:** new file `zone_legs.rs` with `LONG_HOLIDAYS`, `LONG_REST`, `long_part`, `e_legs`, `airport_legs`, `zone_legs`, `zone_longer_all`, their `_day` and `shown_` exports,
   and the `everyday_*_legs` exports with their four helpers. `RailView`, `RailShares`, their fields and `rail_view` become `pub(super)`. `selection.rs` ends near 900 lines.
6. Docs and comments name the live functions. The code map lists `zone_legs.rs`.

## Tests that compared with the old copy
The old copy was also a slow, plain version to hold the fast ones to, so three tests need something in its place. Tolerances stay as they are or tighter.
- `selection_all_and_rail_match_selection` (tests.rs:3059): rename it for what it still shows, that a market split in two (`base` and `part`) answers as one opened whole
  (`direct`). Keep the 1e-9, the days, both chunk settings and the unserved part. Add what the old copy proved about sampled pairs: divide each far zone's rail in the answer by the
  selection's weight, `residents` and `day_weight`. Per far place those add up to the sampled pairs' `pair_rail` times the load factors, and inside a place they go by
  `eachway`. Assert first that the sampled case leaves out some pair that has trips.
- `holidays_of_all_modes_and_of_rail_match_the_selection` (t7842.rs:162): with one square selected, each far zone's holiday part, all modes and rail, is its trips times
  `holiday_parts` of the two zones, each end, every pair solved or sampled. Take far zones whose pairs are over `min_trips`.
- `far_explorer_and_bubble_trips_are_the_corridors` (t4720.rs): call `selection_all`. There is no network, so rail adds nothing. Asserts unchanged.

Already independent and unchanged: `zone_legs_add_up_to_a_whole_place_selection` (all modes, rail and walking against the map's legs),
`holidays_and_the_rest_are_all_the_longer_trips`, and `intercity_selection_places_conserve_and_rail_is_within_all` (against the pairs).
In T-7840's new test, the two lines comparing `selection_flows_day`'s arriving trips with `selection_all_day`'s then compare a thing with itself: delete them. Its other asserts stay.

## Traps
- T-7840 replaces the weight arrays with `Shares`. Write against that. `selected_weights` is `pub(super)` there and `market_trip` reads it.
- The helper's walking numbers differ from the old copy's in a world with everyday outings (above). If a test fails on a walking number, stop and report it.
- A helper written inside a `#[wasm_bindgen]` impl reaches the interface. Put the test ones in plain `#[cfg(test)]` blocks.
- Do step 5 after the tests pass, with no edit inside a moved function, so the review can read it as a move.
- `station_map` and `exits` in the same block as the deleted ones stay.

## What the player will see
Nothing. No player text, no changelog. **Edit time:** no change; no code the game runs is altered. **Derived state:** one stored count (`Corridors.rows`) goes, none added.
**Track rules:** none added or removed. **Goals:** none touched.

## Deletes
- `selection`, `station_flows_dense`, `corridor_pairs`, the five `corridor_rows*` exports, `table_rows`, `n_rows`, `Corridors.rows`, `zone_row`.
- Out of the game build and into test code: `selection_flows`, `selection_flows_day`, `station_flows`, `corridor_summary`, `commute_base`, `commute_corridors`, `pair_at`, `dense`, `write_zone_xy`.
- About 300 lines net (an estimate). Nothing old is kept beside the new.

## Proof
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py --tree <name> test --full`: no new failures against master, no unused-code warnings.
- `agent_cargo.py --tree <name> wasm`, then the typecheck. The class `IntercityApi` in the generated `sim.d.ts` has lost exactly the five `corridor_rows*` functions against master's.
- `node trainworld/checks/t1148-market-rule.mjs` in the tree and on master: the same lines.
- `market_pack` still builds (`agent_cargo.py check`).
- The review reads the production diff as deletes, visibility and moves. Any changed line inside `selection_all`, `selection_rail`, `zone_legs`, `airport_legs` or `station_sel` is a fault.
- No benchmark, no game run.

## Production files
trainworld/sim/src/demand/intercity.rs
trainworld/sim/src/demand/intercity/api.rs
trainworld/sim/src/demand/intercity/build.rs
trainworld/sim/src/demand/intercity/corridor_file.rs
trainworld/sim/src/demand/intercity/costs.rs
trainworld/sim/src/demand/intercity/exports.rs
trainworld/sim/src/demand/intercity/market.rs
trainworld/sim/src/demand/intercity/selection.rs
trainworld/sim/src/demand/intercity/setup.rs
trainworld/sim/src/demand/intercity/zone_legs.rs
trainworld/app/src/workers/demandProtocol.ts
trainworld/docs/code-map.md
trainworld/docs/demand-market.md
trainworld/docs/demand-runtime.md

## Test files
trainworld/sim/src/demand/intercity/tests.rs
trainworld/sim/src/demand/intercity/t4199.rs
trainworld/sim/src/demand/intercity/t4720.rs
trainworld/sim/src/demand/intercity/t7842.rs

`zone_legs.rs` is new. `costs.rs` and `demandProtocol.ts` change in comments only.

## Size
About 60 minutes, Neon: sim only. Deleting is mechanical; the two rewritten tests need care, which is why not Helium.

VERDICT: simplest
