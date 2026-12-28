VERDICT: simplest

1. **Simpler model:** `VERDICT: simplest` — reuses `Network::joined_by` ([paths.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/paths.rs#L550-L581)) with no new track-walking code and no second path beside it.
   rule: A waypoint goes in the hop giving the quickest round trip (existing track up to twice the least time when automatic crossovers are on, then new crossovers, then existing track without a limit, preferring a trip that keeps the return run), and if no route can reach it, it goes in with the line broken; exceptions: none.

   **Deciding question (on `tw/t8115`):**
   - **Multi-piece shunts:** `joined_by` is **true** — it floods whole pieces via `ports_at(n).ends()` -> `piece_nodes(c >> 1)`, ignoring direction, turns and shunt rules, skipping only `edge_barred(e, tram)` ([paths.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/paths.rs#L568-L578)).
   - **Planned junctions:** **true** — `piece_nodes(e)` includes `edge_recs[e].blueprint_nodes()` ([derive.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/derive.rs#L507-L510)), and `ports_at(n)` adds the host piece's two ends from `dedges.bp_hosts` ([edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/edit.rs#L61-L72)), so both directions cross planned junctions.
   - **Planned (moved) track & blueprint track:** **true** — `MovePlan` only holds pending geometry/chainage while routing keeps using live `Network` topology and `edge_kind` ([move_plan.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/move_plan.rs#L1-L39)); blueprint pieces are regular edges in `edge_a`/`edge_b`/`node_ports`/`bp_hosts` and `joined_by` does not filter by `edge_built`.
   - **Crossovers the edit would lay (including on another piece up to 10 km away):** **true** — every candidate generator in `net/propose.rs` (`build_cands` [L298-L355](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/propose.rs#L298-L355), `far_cand` [L382-L441](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/propose.rs#L382-L441), `build_joins` [L244-L296](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/propose.rs#L244-L296), `crossing_in` [L454-L475](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/propose.rs#L454-L475)) only joins tracks of one piece or two pieces already meeting at a node; none bridges disconnected components.
   - **Stations of the line's complex:** **true** — the plan includes `d.stops`, every `node`/`serves` of `d.circuit.runs()`, and their `stand_nodes` ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L23), [perdir.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/perdir.rs#L631-L635)).
   - **Line 35 on piece 4075:** not run (read-only), consistent with [T-7777.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7777.md#L102) (22-piece unjoined island) and [T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L7).
   - **Asked per hover or per price:** once per hover in `via_slot` (before `price(&places)` and `price(&opposite)`, skipped when `!left_out.is_empty()`, and bypassed on click by `stop_memo.via` at [vias.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/wasm/vias.rs#L67-L72)).
   - **Cost of one `joined_by` on the big save:** tiny (~22 pieces on 4075; at most ~3,123 pieces on the main connected component per [T-7777.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7777.md#L93) + one `vec![false; node_count]` allocation) — **provided it is one flood, not a loop** (see #2).

2. **edit time risk: calling `joined_by(a, stop, tram)` in a loop over stops scans the waypoint's whole component once per stop.**
   - `Network::joined_by` takes a single target node `b` ([paths.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/paths.rs#L550)). Hovering a waypoint on a 3,000-piece disconnected city while editing an 80-stop line in another city would run 80+ full-component floods (~240k piece visits + 80 `node_count` allocations), contradicting the plan's claim of "one flood over pieces" ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L37)).
   - **Fix:** extract `joined_any(&self, a: u32, targets: &[u32], tram: bool) -> bool` in [paths.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/paths.rs#L550) (with `joined_by(a, b, tram)` delegating to `joined_any(a, &[b], tram)`), expanding anchors for all `targets` into `to` once and running a single flood that stops at the first stop reached.

3. **derived state: none**
   Computed on demand in `via_slot`; no new cache or synced state.

4. **visible: as asked**
   No strings, rule rows, or route answers change ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L33-L35)).

5. **limits: ok**
   Done/Stop rules compare against same-run / master work ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L50-L52)); the 2-minute hard stop on 35:4075 is a hang guard. No penalty, rule, refusal, or test limit removed; 0 track rule rows changed.

6. **gaps: two small fixes (`tram` match and `hover2.mjs` scratch path)**
   - **`tram` flag:** use `net.stops_tram(&stops) || net.path_tram(&d.path)` (matching `CycleInput::of` at [cycle.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/cycle.rs#L198) and `cut_off` at [cut_off.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/cut_off.rs#L251)), not `net.line_tram(id)` ([edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/net/edit.rs#L162-L164)), so a line with a tram stand-in stop in `runs` or tram track in `d.path` can never be falsely rejected across a tram bridge.
   - **Production files / `hover2.mjs`:** add `sim/src/track/net/paths.rs#joined_by` to Production files for `joined_any`; specify copying `hover2.mjs` into the worker's own scratch folder and updating `const T` ([hover2.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7777/hover2.mjs#L7)) per `worker_allowlist.py`. Under `Bound::Check` ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L47)), assert both `price(&places)` and (when applicable) `price(&opposite)` are `None`.
   - Existing test `t7618_a_waypoint_click_builds_what_its_hover_showed` exists ([vias_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8115/trainworld/sim/src/track/wasm/vias_tests.rs#L1296)), 0 new track tests; `performance` changelog area and Edit speed budget row match.

## Goals

No goal tag on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L91).
goals: none further away

CHECK: PASS WITH FIXES
