# T-7229 diagnosis 3: why `t7401` stores `e1, e2, B`, missed readers, and tree verdict

## 1. Cause of `t7401_line_through_a_one_way_join_gets_its_crossover`

**Premise the last run assumed:** with T-7443 removing the dead-end exception in `shunt.rs`, planned junctions read the same as cut ones, so `t7401` would pass (and `T-7229-design2.md:48` claimed `stub_walk` passing a planned crossover was harmless because "at a crossover the cut track also goes straight on").

**Observation (temporary prints in `crossover_tests.rs`, `order_table.rs`, `platforms.rs`, 2 runs of `track::wasm::tests::crossover_tests::t7401_line_through_a_one_way_join_gets_its_crossover`):**
- Every case passes except `branch 400, built true, line first true, corner []` (`stops=[12, 2, 3]`, where `12=B`, `2=e1`, `3=e2`).
- Run 1 output:
  ```
  === CASE branch 400, built true, line first true, corner [] stops=[12, 2, 3] ===
      price_slots [12, 2, 3]: on_track=RouteCost { past: false, secs: 960.9620952407605 } prop=Some((RouteCost { past: false, secs: 960.9620952407604 }, []))
      price_slots [2, 3, 12]: no_on_track prop=Some((RouteCost { past: false, secs: 893.5486307586873 }, [Candidate { piece: 0, part: 0, a_key: 0, b_key: 1, s0_dm: 20000, s1_dm: 20196, place: AtNode(11), short: false }, Candidate { piece: 0, part: 1, a_key: 0, b_key: 1, s0_dm: 25000, s1_dm: 25196, place: OnPart, short: false }]))
    quickest_runs: clicked=[12, 2, 3] own=RouteCost { past: true, secs: 982.5383053698183 } bound=RouteCost { past: false, secs: 960.9620952407605 } | try order=[2, 3, 12] est=RouteCost { past: true, secs: 930.0383053698183 } priced=Some(RouteCost { past: false, secs: 893.5486307586873 })
  === STORED [2, 3, 12] ===
  ```
- Run 2 output (forward path of that 960.96 s `on_track` route and piece 0's planned junctions):
  ```
  FWD: ["e=4 k=0 d=0 pf=1 nodes=(12, 11) win=Some((63.0, 1094.1023537395201))",
        "e=0 k=0 d=0 pf=4096 nodes=(11, 2) win=Some((2000.0, 2500.0))",
        "e=0 k=0 d=1 pf=12288 nodes=(2, 9) win=Some((2434.95, 2500.0))",
        "e=3 k=0 d=0 pf=0 nodes=(9, 8) win=Some((0.0, 58.13000000000011))",
        "e=0 k=1 d=1 pf=512 nodes=(8, 0) win=Some((0.0, 2376.8203))",
        "e=0 k=1 d=0 pf=512 nodes=(0, 8) win=Some((0.0, 2376.8203))",
        "e=0 k=1 d=0 pf=8192 nodes=(8, 2) win=Some((2376.8203, 2500.0))",
        "e=0 k=1 d=0 pf=1 nodes=(2, 3) win=Some((2500.0, 3500.0))"]
  edge 0 bp_nodes: [s=20000000 node=11, s=23768203 node=8, s=24349500 node=9, s=25650500 node=6, s=26231797 node=7, s=33768203 node=4, s=34349500 node=5]
  edge 0 cuts: [(0, 2500.0, 2), (0, 3500.0, 3)]
  ```

**Exact missed reader (`stubturn.rs:251`, `compile.rs:1519-1535`, `stubturn.rs:382-467`):**
- `stub_entry` (`trainworld/sim/src/track/stubturn.rs:251`) calls `self.leaving_port(node 11, c, rec_key)` (`trainworld/sim/src/track/compile.rs:1519-1535`), which sets `span[1 - yw] = 0`. That produces `p0 = (e=0, k=0, d=0, pf=4096)` spanning the whole distance from the branch junction `node 11` (`s = 2000.0`) straight to the station cut `node 2` (`e1`, `s = 2500.0`), skipping the intermediate planned junctions `node 8` (`2376.82`) and `node 9` (`2434.95`) where `e1`'s crossover `e=3` attaches.
- `stub_walk` (`trainworld/sim/src/track/stubturn.rs:382-467`) never visits `node 9` (`2434.95`) and therefore never calls `turn_step_clear` (`trainworld/sim/src/track/pair_walk.rs:5-30`), which on cut track returns `false` where a crossover single links to the same track (blocking the walk on unbuilt track, or marking `passed = [None]` via `turn_step_clear_with(..., true)`).
- `stub_for_walk` (`stubturn.rs:363-368`) then emits the wrong-way stub moves `(12->11, 11->2)` and `(11->2, 2->9)` with `passed = []` (`past = false`).
- Because `[12, 2, 3]` now gets a `past: false` `on_track` route (960.96 s), `price_slots` (`trainworld/sim/src/track/wasm/platforms.rs:959`) calls `propose_cands(MidRun::UntilClosed, true)` (`Candidates::turnbacks()`, `MidPieces::Nowhere`), which disables `join_cands` (`trainworld/sim/src/track/net/cycle.rs:1169`), so the 514.48 s join-crossover route at `node 11` is never proposed.
- Meanwhile `[2, 3, 12]` has no `on_track` route, so `price_slots` (`platforms.rs:987`) calls `propose_cands(MidRun::UntilClosed, false)`, proposes `AtNode(11)`, gets `893.55 s < 960.96 s`, and wins in `quickest_runs` (`trainworld/sim/src/track/wasm/order_table.rs:584-588`).
- This directly refutes `T-7229-design2.md:48`: at a crossover, cut track does *not* simply go straight on in `stub_walk`.

## 2. Other missed readers of the same kind (by reading)

Yes, `t7401` is one more missed reader of the same kind. Other readers of piece ends, piece lengths, or whole pieces in the five files that share the fault:

| File:line | Function | Fault with planned junctions on an uncut piece |
|---|---|---|
| `sim/src/track/shunt.rs:340-350` (and `:333-338`) | `shunt_next`, `shunt_onward` | Checks only `at_cut(h)` (station cuts) and otherwise calls `tracks_into` on the piece's real end. Never steps across a planned junction to the next window. Called by `far_turn_run` (`:287`), `shunt_legs` (`:371`), `shunt_span` (`:406`), and `stubturn.rs:275` (`push_shunt_legs`). |
| `sim/src/track/shunt.rs:264-308` (esp. `:275, :294-305`) | `far_turn_run` | Measures `part`, `limit`, `start`, and `bare_end` from `cuts_of` and `edge_len` only, ignoring planned junctions on the piece; `with_part(..., path_part(away))` at `:275` drops planned windows. |
| `sim/src/track/shunt.rs:141-163` | `walk_turnback_side` | Walks whole pieces using `edge_len` and `walk.step` at real piece ends (though `crossover_stretches` at `:177-191` does inspect `blueprint_nodes`). |
| `sim/src/track/net/cycle.rs:1185-1206` (`:1186-1187, :1196`) | Waypoint repeat-segment guard | Compares `(path_edge(q), path_part(q), path_dir(q))` instead of `part_field(q)`. Two distinct planned windows on the same `(piece, part, dir)` collide and are falsely rejected as a repeated segment after a waypoint. |
| `sim/src/track/wasm/turns.rs:497, 505` | `lay_far_end` | Keys returning entries by `(path_edge, path_part, dir)` instead of `part_field` (or overlapping windows), so an outward entry in one planned window can falsely pair with a return entry in another planned window of the same part. |
| `sim/src/track/wasm/turns.rs:122-125` | `crossing_at` | For `Place::OnPart`, matches `path_edge` and `path_part` without checking the planned window / chainage span, so multiple planned windows in one part can match the wrong entry. |
| `sim/src/track/spacing.rs:182-188` | `other_lines_on_end` | Reads `net.lines_on_edge(path_edge(p))` for the whole piece. Used by `seed_share` (`:193-202`) and `end_room` (`:207-229`). An uncut piece lets another running line on a different window of the same piece mark `l`'s terminus as shared in `seed_share` (`end_room` filters by `end_node` at `:221`). |

Checked and **not** affected:
- `sim/src/track/profile.rs`: pure 1D kinematics; does not read `Network`, pieces, ends, or planned junctions.
- `sim/src/track/net/cycle.rs:815-824`, `:1546-1575` (`mirror_of`), `:1878-1882` (`cycle_starts`): already use `blueprint_host`, `stretches`/`path_window`, and `windows_ahead`.
- `sim/src/track/wasm/turns.rs:1120-1141, 1222-1249` (`drop_turnback_ops`): already checks `blueprint_host`.

## 3. Equal-cost ties by piece number: player impact vs. test setup

- **Same edit twice / undo:** No player-visible fault — piece IDs are deterministic within a session and undo/redo restores them.
- **Construct / reload:** A player *can* see a cosmetic flip on a symmetric Terminal scissors if a planned line's two equal-cost diagonals swap when Construct splits the host (allocating new piece IDs) or when save/load renumbers pieces — both diagonals have identical travel time and serve the same stops, though an Auto platform can swap sides. Separately, `t7231` (3.2 µs) and `t7229` (6.75 µs) reflect 0.1 mm planned chainage vs. 1 mm real-cut rounding, which no player can perceive.
- **Tests that need only a new setup (piece-number tie on already-built Terminals, zero planned junctions at routing time):**
  1. `t7412_a_shifted_train_keeps_its_stand` (`gap_pass_tests.rs:763`)
  2. `a_local_moves_the_express_timed_behind_it` (`move_train/tests.rs:315`)
  3. `trains_take_even_turns_at_a_merge` (`spacing.rs:514`)
  4. `t7192_count_pairs_wait_both_ways_at_every_phase` (`timing/tests.rs:297`)
  5. `t7192_end_k_survives_a_reload` (`timing/tests.rs:338`)
- **Tests that do NOT just need a piece-number setup:**
  - `t7401_line_through_a_one_way_join_gets_its_crossover`: real bug in `stubturn.rs` (section 1).
  - `t7231_a_blueprint_station_leaves_running_lines_alone` & `t7229_auto_turnback_waits_for_edit_stops`: 3.2 µs / 6.75 µs from 0.1 mm vs. 1 mm cut grid.
  - `t6565_drawn_crossover_on_running_line_owes_nothing`: untraced part 1 mirror diagonal between planned crossover and split twin (likely the 0.1 mm vs. 1 mm tie break or piece-number tie).

## 4. Verdict on the tree: **(b) stop, and land only the pure simplification**

The orchestrator's lean to **(b)** is **right**:
- `T-7229-design2.md:3, 154` drew the line: *"If another real fault of this kind turns up after this, option 2 is reopened: no third round of closing gaps."* Section 1 proved `t7401` is a real fault of this kind (`stubturn.rs`), and Section 2 found **6 more readers** with the same fault.
- Finishing **(a)** would require fixing `stubturn.rs` (stepping through planned junctions inside a piece and checking `turn_step_clear` at each), fixing the `shunt.rs` / `cycle.rs` / `turns.rs` / `spacing.rs` readers, updating the 5 piece-number timing tests + `t6565` + µs tolerances for `t7231`/`t7229`, and running full tests + WASM + `edit-work.mjs` + `held-saves.mjs` — roughly **120–180 minutes**, with `edit-work.mjs` still unproven after T-7313 and ongoing risk of more missed readers.
- **(b) stands cleanly without planned junctions for auto-turnbacks:** `crossovers.rs` (`plan_crossover` delegating to `plan_manual_crossover`, deleting `assemble_crossover`, `crossover_s`, `halves`, `halves_data`) and `manual_crossover.rs` (`XoCuts`, `cut_ends`, `cut_end`, `join_crossover` replacing the five copied cutting blocks) net ~350 fewer lines. Keeping `split_planned` in `turns.rs` (`lay_plan` / `lay_join`) so automatic turnbacks still cut on master's schedule preserves all existing behavior with zero planned-junction reader risk. The two window-order fixes (`net.rs` `app_order`/`from_app_order`, `net/cycle.rs` `cycle_starts`) are small, self-contained, and already help manually drawn crossovers, so they can land with (b) or separately. Estimated effort for (b): **~30–45 minutes**.
