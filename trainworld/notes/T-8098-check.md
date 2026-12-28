1. simpler exists: drop `pos`-based move grouping in `capacity::build_nodes` and group moves by the same canonical `(end_side0, end_side1)` track-end pair that `moves_cross` takes, so `move_at` and `d_move_at` are actually deleted instead of keeping two models side by side.
   - Step 3 keeps `d_move_at` (`pos`) to group moves in [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L493-L579), which contradicts step 5's deletion of `move_at`/`d_move_at` and makes crossing results ambiguous if two distinct track-end pairs share `(pa, pb)` (e.g. a `linked_onto` crossover end and the track it leaves).
   - rule: Two moves through a junction wait for each other only when their drawn rails swap sides across the junction; exceptions:
     - linked crossover ends compare at the track they leave with no crossings counted (keep — their crossing of other tracks is counted as a diamond, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1225-L1231));
     - 200 m crossing cap (`RANK_D`, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L737)) (**drop/fix** — see gaps: drops real crossings on shallow high-speed and wide branches where `find_crossings` does not backstop it);
     - "never half a pitch apart → no order, so no crossing" (**drop/fix** — drops real crossings on short diverging pieces whose rails part by less than 2 m before the piece ends).

2. edit time risk: `build_node_tracks` turns a short-circuited rare path into the common path on every 3+-port junction, and leaves the cost unmeasured until after building with no fallback.
   - On master, `together` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L746-L750)) short-circuits before `Self::chord_hits` whenever two pieces share a track offset at the node (`(x - y).abs() < TRACK_PITCH_M / 2.0`), which skips `chord_hits` on every ordinary Y-junction/branch.
   - Under the plan, every cross-piece rail pair on the same side runs `chord_hits` (plus a half-pitch separation search for meeting rails) on load and on every edit touching a 3+-port node. The plan names this ("the pairs add a crossing test for pairs the grouping skipped") but gives no count bound on `player-big.save` (103 cities, 336 lines, [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L8-L13)), leaves `edit-work.mjs` to the end, and states no fallback if work grows > 1%.

3. derived state: pairwise end-order table in `NodeTracks` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L260-L269)), refreshed in `build_node_tracks` via `compile_node` on touched nodes.
   - `ends_seen` / `same_end` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L755-L800)) only checks `(track, arrive, leave, pos, moves, turns)`, not the new pair order, so an edit that flips pairwise order without changing `pos` would not be flagged by `same_end` for `Derived::moved`.
   - Note also that the test check in [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L216-L225) (`check_blueprint_nodes`) only compares `NodeTracks` on blueprint nodes, not ordinary physical junctions.

4. visible: as asked.
   - Only removes false junction waits/marks/flyover offers at wide throats where tracks never touch; card text/UI bugs are explicitly deferred.

5. limits: ok.
   - The 1% work threshold compares against master in the same `edit-work.mjs` run; R84 wording in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L68) stays unchanged (22 words <= 30) and no penalty or refusal is removed.

6. gaps:
   - **Real crossings silently lost (200 m cap + no `find_crossings` backstop):** on a diverging double-track 320 km/h HSR Y-junction ($R = 7,183\text{ m}$, [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L57)), the branching inner rail (-2 m) does not cross the straight outer rail (+2 m) until $\sqrt{2 \times 7183 \times 4} \approx 240\text{ m} > 200\text{ m}$ (and a 160 km/h 4-track branch crossing 12 m takes $\approx 208\text{ m} > 200\text{ m}$). Because the diverging centre lines never cross away from the shared node, `find_crossings` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L610-L658)) returns early with empty `candidates` and never runs `rail_hits`. Master's `rank` caught this at the junction; under the plan, neither junction nor flat crossing marks it, so crossing trains stop waiting.
   - **Real crossings silently lost ("never apart → no crossing"):** two tracks starting at the same offset on a short piece (e.g. 50 m at $R = 1,796\text{ m}$, parting by 0.70 m < 2.0 m by piece end) never reach half a pitch apart, so the plan assigns no order and drops real crossings between diverging moves.
   - **Missed 6th crossing reader (`wasm/kept.rs:937`):** `Kept::pairs_at` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L918-L958)) calls `n.move_at(v, p, q)` and checks `(x.0 - y.0) * (x.1 - y.1) < 0.0` (line 946) to maintain live conflict pairs and node flags. It is missing from Readers and Production files (the plan counts five products instead of six); deleting `move_at` breaks compilation, and leaving `kept.rs` on `move_at` makes live conflict pairs/flags disagree with `capacity::move_conflicts`.
   - **Contradicted deletion & misclassified test reader:** `capacity.rs:493, 506` still calls `d_move_at` under step 3, contradicting step 5's deletion of `move_at`/`d_move_at`; and [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L509-L526) is listed under "`pos`, staying" even though it calls `node_move_places` (deleted in step 5) and checks `(p0.0 - p1.0) * (p0.1 - p1.1) < 0.0`.
   - **Commands & test budget:** `edit-work.mjs` and `agent_cargo.py test --full` are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L306) and fit the `Trip figures, sim` / `Edit speed` budget rows; extending `t6416_four_singles_between_quads_cross_nothing` (already on R84, 2 tests < 5) adds no unowned track test; step 1 has an explicit stop rule within 2 runs.

## Goals

- No goal id is in T-8098's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L546-L548)).
- goals: none further away (assuming the unbounded `build_node_tracks` work in Q2 is bounded/measured so Performance 2's save-open budget is not regressed).

CHECK: FAIL
