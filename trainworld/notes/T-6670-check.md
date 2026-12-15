VERDICT: simplest
- [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L636-L653): drops `path_reversals` and `net::quicker` in `autofill_in`'s E23 loop, comparing `c.cost_s` with the same `0.001` s tie window as D4 (`beats_choice` in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L601-L606)) so ties stay on run 0.
- Keeping `autofill_in` rather than routing through `choose_runs` is right because non-click paths (`set_stops`, `order_table`, `impact`, `load`, `resplit_routed`) also call it. Leaving `net::quicker` for `turn_offers` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L133)) keeps scope to candidate 9.

2. edit time ok
- [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L642-L650): strictly removes work (`net.path_reversals(p).len()` sum per tried run) with the same `route_keep` calls.

3. derived state: none
- No fields or caches added; only the comparison inside [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L641-L651) and docs ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L137-L142), [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1657-L1658)) change.

4. visible: as asked
- Matches candidate 9 ([proposals.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md#L101-L107)) and Anita's 12-15 yes ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L930-L932)): only on a rare <= 0.001 s tie between directions with different reversal counts does a one-way station land in run 0 instead of fewer reversals. No player text or UI change.

4b. limits: ok
- No fixed speed or memory stop rule. Removes R50 and E23 (approved in candidate 9) and names what they held up (covered by the general quickest-round-trip rule and D4; `t6120_quicker_prefers_seconds_then_reversals` stays in [cycle_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle_tests.rs#L704-L720) for `turn_offers`).

5. gaps: two minor gaps in readers table and load-path check
- `autofill_in` readers table ([T-6670-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6670-plan.md#L48)) omits 6 production callers: [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1016) (`resplit_routed`), [gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L460), [onetrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L222), [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L523), [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L316), and [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L82). (`net::quicker` readers and E23 block readers match the repo; `net.rs:1677` re-export stays.)
- Because [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L82) (and `resplit_routed`) calls `autofill_in`, the change touches the load path; add `node trainworld/checks/held-saves.mjs` at landing per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L204) alongside `agent_cargo.py test --full` and `gates.mjs --change delete`.
- No edit pricing step added; no new fixture needed; existing `oneleg_tests.rs` guards are named.

6. goal T8 still untrue: removes 2 of the ~35 rules needed for 30% off 118; held by T-6609, T-6334, T-6665..T-6669, T-6671, T-6672, T-6674, T-6677
goals: none further away
- [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L16) T8 moves closer (net -2 rules, complete via general rule + D4); no other goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43) is moved further away.

CHECK: PASS WITH FIXES
