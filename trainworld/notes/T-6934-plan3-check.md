VERDICT: simplest
- Extends plan 2's shared room check ([xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L129-L180)) to reversing candidates by moving five existing pure `Network` helpers into `net/xo_room.rs` and adding one `Network::turn_room` upper bound + `pair_walk::placement::any_steps` ([pair_walk.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L29-L96)) that both proposer and placer share.
- `turn_room`'s three terms (`walk`, `mate[!facing]`, `!facing && !terminal && split`) match `lay_turn` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L479-L510)) and `spot_past_split` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L918-L945)) 1-for-1, guarded by `Bound::Check` asserts in `lay_candidate` and `Walk::step`.

2. edit time ok
- Eliminates refused reversing rounds on Yongsan (10–11 down to 1–2) and Geumjeong (9 down to ~2).
- `turn_room` is memoised per `Pass` by `(station, piece, dir, slot_in, slot_out)` beside `xo_room` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L600-L602)) and walks only local pieces within `THROAT_MAX_M` (`WALK_LEGS` = 16, [shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L12)). No whole-save scan and no skipped cache.

3. derived state: none
- The `turn_room` memo lives only inside `Pass` for a single search, dropped when the search finishes.

4. visible: as asked
- Faster stop hover/click where no turnback fits; no new player text or UI. Line 14 Yongsan stays refused `NoRoomForCrossovers` (station pair may come from `name_short`), and rarely a `far_cand` click master refused on an unfit first step may now accept further out (covered by stop rule 2). The "calculating" tag idea is explicitly left as a question for Anita, not built.

4b. limits: ok
- Stop rules compare tree vs master in the same run (no fixed speed or memory number). No penalty, rule, or test limit is removed (`tight <= room` and `far_cand`'s `room >= tight` are kept and ANDed with the new room check).

5. gaps: none
- Every reader of the five moved functions (`arrival_side`, `anchor_obstacle`/`_ex`, `crossover_at_node_info`, `crossover_on_side_info_net`, `host_room`) was verified by `git grep` and matches the plan's Readers table ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L204-L360), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L18-L23), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L485-L487), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L796)).
- Done command (`agent_cargo.py test --full`, temporary Seoul/Asia breakdown test, `gates.mjs --change fix`, budget row "Trip figures, sim"), test update ([reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L519-L601)), and fixtures are complete. No new off-by-default setting and no post-edit pricing step. (Implementation note: in `lay_candidate`, evaluate `turn_room` before `self.lay_turn` mutates `self.w.net`, as the plan's "had ... true" implies.)

6. goal P1 still untrue: slowest Seoul clicks remain several seconds in WASM from 200k-capped searches and hover/click redo; held by nobody (plan recommends a follow-up capped-search task)
- goals: none further away
- Adds no refusal, rollback, or undone edit (only prunes reversing candidates `lay_turn` already refuses, checked by `Bound::Check` and stop rule 2).

CHECK: PASS
