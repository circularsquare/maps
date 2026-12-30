VERDICT: simplest

1. One owner for picked ends ([end_join.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/end_join.rs#L103-L167)) and one for unpicked ends ([oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L290-L409)), with no new saved state, no fallback model, and no app change. Storing the picked node ids directly (`[Option<u32>; 2]`) right beside `self.route_end = rb.node` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1017)) and in `drawn_tail_merge` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L840-L852)) keeps `finish_single_way` trivial and handles `end_station_shift` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1004-L1016)) automatically.
rule: A single track joins the rail the ring marks at each end, whatever direction is set.; exceptions: where the ring marks no single rail (zoomed out on a double drawn as one line), the set direction chooses the rail (keep — without it, a zoomed-out one-way single would land on the wrong-way rail half the time).

2. edit time ok
Skipping 0–2 picked nodes inside `way_conns` ([oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L313-L325)) does strictly less work than master; no loops, scans or caches are added.

3. derived state: none
The picked-end marker is ephemeral per-route tool state beside `route_end`, overwritten on every `route_op_as` / `drawn_tail_merge` call, never saved or kept across edits. `end_join` already decides picked rails; `way_conns` stops overriding them.

4. visible: as asked
No new UI or text. Picking a rail that opposes the set direction keeps the clicked join and shows the existing red unusable-junction mark (R58).

5. limits: ok
No fixed speed/memory stop rules, no penalty or refusal removed, and R5's wording in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L47) is unchanged.

6. gaps: two plan fixes needed
   - **R5 test cap (`MAX_TESTS = 5`):** [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L47) already lists 5 tests in R5's Check cell, which is the cap in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11), and `t7227_branch_construct_keeps_auto_joins` ([answer_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L1934)) is a helper called from `t7227_undo_auto_x_keeps_other_blueprint_node` ([answer_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L2047)), not a `#[test]`. Adding it to R5's Check cell will fail `track-rules.mjs`. Fix: add only `wasm/draw.rs` `finish_single_way` (and `wasm/oneway.rs` `way_conns`) to R5's Code cell; leave R5's Check cell untouched (no new `#[test]` is added).
   - **Missed test scene leaning on the swap:** In [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L439-L459), both `one_way_legs` (`legs(..., [1, 2])`) and `teardrop` (when `loop_tracks == 1`, `[(400.0, 1), (-400.0, 2)]` with `set_route_join` + `set_route_ways`) pick the wrong-way rail on right-hand traffic and lean on `way_conns` swapping them. Add `one_way_legs` and `teardrop` to the plan's "Look out for" list (`legs(..., [2, 1])` in `conns_tests.rs` and `turns_tests.rs:53` already match right-hand traffic).
   - **Verified clean:**
     - `way_conns` has only two callers: `finish_single_way` ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L752)) and `post_split_removal_ops` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1459)).
     - Both ends & `drawn_tail_merge`: `route_op_as` settles both picks through `branch_end` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L930-L937)) and shifts dead-end stations before setting `route_end` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1004-L1017)); `drawn_tail_merge` reverses `ends` when `bundle_k == 1` so `plan.single`'s `a`/`b` match ends `[0, 1]` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L841-L846), [manual_crossover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L535-L548)).
     - Double drawn as one line: `railHit` sets `same: true` (< 1 px) so [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L204) omits `pick`; at multi-piece nodes [trackEndPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackEndPick.ts#L30-L31) returns `undefined` when merged; at loose ends `slotTargetsAt` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L665-L728)) fans out explicit arrow targets with picks, matching [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L334).
     - Quads: drawing a quad skips `finish_single_way` (`tracks != 1`, [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L739)); drawing a one-way single from/to a quad works identically (`edge_tracks >= 2` in [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L338)).
     - Construct after blueprint & undo: `add_route` runs `finish_single_way` in both the direct and `move_plan` paths ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L766-L777)); `construct_ops_with_plan` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L411-L508)) only applies stored `move_plan_ops` and sets `built = true` without calling `way_conns`; `finish_single_way` returns a single `Op::Batch`, so `undo` reverses it atomically.
     - Commands & budget: `agent_cargo.py test --full`, `agent_cargo.py wasm`, `checks/play.mjs`, and `changelog.py add` (`--area track --fix`) are all permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L89) and fit the sim + 1 game run budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119-L121).

## Goals

No goal id is tagged in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L405).
goals: none further away (moves Track 5 closer; adds no new refusal or rollback for Track 4 or Track 9).

CHECK: PASS WITH FIXES
