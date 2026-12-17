VERDICT: simplest
Replacing `Ports`'s `[_; MAX_PORTS]` arrays ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L100-L106)) with `Vec`s, widening `PortIx`/`EndAt.port`/`MeetEnd.port`/`rank`/`moves`/`turns` to `u16`, replacing the `u8` port bitmasks, and deleting `MAX_PORTS` and `Issue::TooManyPorts` is the simplest model that removes the cap without rewriting ~270 `p.end[j]`/`p.side[j]`/`p.rank[j]` readers. Using `Cow<Ports>` in `ports_at` avoids allocations on non-host nodes.

2. edit time ok
No whole-world scan, skipped cache, or whole-save work is added. `ports_at` ([net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L53-L63)) borrows for non-host nodes; per-node scratch `Vec`s in `derive_node`, `build_node_tracks`, `auto_rank`, `connector_with`, `store_joins`, and `settle_old_joins` stay bounded by that node's port count.

3. derived state: none
`Ports` (including its 2-slot host tail) is already derived from edges by `set_edge` and `derive_node`; no new derived state is introduced.

4. visible: as asked
Only the "Too many tracks meet here." refusal is removed (and `parallel_host_slot_free` in [shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L158-L164) no longer bails out at 8 ports). No new UI, controls, or player text.

4b. limits: ok
Stop rules compare NYC total rail trips and `perf_bench` memory against master with no fixed speed or memory threshold. The deleted `MAX_PORTS` / `TooManyPorts` cap is paired with what it guarded (fixed arrays, `u8` bitmasks, and `u8` port/move indices).

5. gaps: `ports_at` assignment vs push, plus minor `u8`/`Copy` reader sites
- **Fix in plan (`ports_at`):** [T-6881-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6881-plan.md#L36-L37) keeps `n + 2` slots in `Ports` (needed by `port_end`, `compiled_port_side`, `port_links`, `one_sided` at [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L100-L134) and [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1299-L1308)), but [T-6881-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6881-plan.md#L60-L61) says "`ports_at` returns `Cow`, pushing the host's two codes onto an owned copy." With `n + 2` slots already allocated, `.push()` would place the host codes at `real + 2..real + 4` instead of `real..real + 2`; `ports_at` must assign `p.end[real]` and `p.end[real + 1]` as in [net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L58-L59), and `Ports::remove` should keep `len == n + 2` (e.g. `Vec::remove(i)`).
- **Minor compiler-caught readers omitted/misclassified:** explicit `u8` annotations on `.moves` closures in `drop_moves` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L981)), `has_crossing_move` ([wasm/conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L74)), and `moves` ([wasm/crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L35)); `Vec<u8>` for `MeetEnd.port` in `nearest_pairs` ([net/conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1605-L1614)); and `.copied()` on `ports_before` in [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L167).
- Done command, fixture (`straight` in [wasm/tests/scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L456)), `l10n.mjs drop`, and all other `MAX_PORTS`/`TooManyPorts`/`tooManyPorts`/`ends_in`/`port_links` readers match the codebase.

6. goal T4 still untrue: other track-draw refusals outside Track 4's list remain (e.g., 17th track on a piece held by T-6893, platform/tram rules held by T-6492 and T-6497, and other shape/rule refusals in [refusals-2026-12-14.md](file:///C:/Users/anita/projects/maps/trainworld/notes/refusals-2026-12-14.md#L36-L50) held by nobody); this plan closes `TooManyPorts`.
goals: none further away
Removing `TooManyPorts` adds no refusal, rollback, or undo and moves no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43) further away.

CHECK: PASS WITH FIXES
