VERDICT: simplest
Tightening the admissible heuristic in [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L580-L591) with undirected `(piece, part)` hop bounds built once per `route_cycle_search` call solves the budget exhaustion in one production file, without post-load retry plumbing or touching `t6336b`'s functions.

2. edit time ok
`HopBounds` runs one small undirected `(piece, part)` A* per distinct unordered stop pair once per `route_cycle_search` call ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1070-L1120)), shared across `LapMode::Either`, both laps, and `propose_on` clash re-searches (no whole-world scan inside a stop loop; an unconnected hop floods its component once and returns `None` immediately). Stop rule 4 gates on `belgrade_stop_probe` hover/click ms and `edit_scans_real_nyc` against master in the same run ([scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L12-L62)).

3. derived state: none
`HopBounds` and `Pass::aim` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L537)) are local to one `route_cycle_search` call and dropped with it.

4. visible: as asked
The 8 Korea lines come up running at load with no added load time, and every line keeps its same cheapest cycle.

4b. limits: ok
All four stop rules compare tree against master in the same session, and no penalty, rule, or test limit (`CYCLE_SETTLE_MAX`, `t5415_settle_cap_per_pass`, `t6253_one_pass_all_starts`) is removed.

5. gaps: none
- **All first-check findings ([T-6333-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6333-check.md)) are handled against master:**
  - *One-way tracks:* `hop_time` now steps undirected over `(piece, part)` via `node_ports[n].ends()` + `enter_part` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L215-L217)) and `cut_at(n)` (`k`, `k + 1`, [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L242-L245)), using `d_time`/`d_of` or `edge_time` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L112-L114), [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L350-L379)); `cycle_starts` is untouched.
  - *Stand-ins (`serves != node`):* `aim[k]` stores `(node, serves, rest)`, hop bounds take the min over end node sets (returning `None` only when all pairs of a hop are disconnected), and `Pass::rest` measures to the nearer of `node` and `serves` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L657-L660), [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L728-L742)).
  - *Float rounding:* each hop bound is scaled by `1 - 1e-9` so summation order cannot cross `f > price` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L777)). (In `t6333_far_fast_track_leaves_the_bound`, compare `rest` to `track_time + terminus_s` within a small tolerance such as `1e-6` rather than exact `==`.)
  - *Edit time:* `HopBounds` deduplicates stop pairs once per `route_cycle_search` call and Stop rule 4 gates on `belgrade_stop_probe` and `edit_scans_real_nyc`.
  - *Readers table & done command:* `SEARCH_COUNTS` at [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1073) is added (all callers of `Pass::new`, `Pass::rest`, `search_one`, `route_lap`, `aim`, `v_top`, and `take_search_counts` match master); `--ignored --nocapture` (matching [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L13-L14)) and the reverted temporary print in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L601-L632), plus `node trainworld/checks/gates.mjs --change fix`, are in Done.
- **Overlap with `t6336b`:** **none.** `t6336b`'s declared `net/cycle.rs#search` is strictly `Pass::search` ([T-6336-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6336-plan2.md#L72), [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L746), editing line 837). T-6333's `net/cycle.rs` edits (`Pass.aim` at line 537, `Pass::new`, `Pass::rest`, `route_cycle_search`, `search_one`, `route_lap`, and new `hop_time`/`HopBounds`) share no function with `Pass::search`.

CHECK: PASS
