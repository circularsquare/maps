VERDICT: simplest
One pure comparator `quicker` in [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs) (beside `Cycle::cost_s` at line 342) owns the `(seconds, reversals)` order with the standard `0.001` s tie window (`runs.rs:492`, `platforms.rs:503`, `vias.rs:329`), shared by the only two places in `sim/src/track/` that currently rank reversals ahead of time: E23 in [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L482-L497) and `turn_offers` in [route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L98-L118). No extra state or repair step.

2. edit time ok
E23 ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L487-L495)) already routes both trial cycles and computes both `cost_s` and `path_reversals`. In `turn_offers` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L113-L117)), dropping the early return on `line_partway_reversals > old_rev` means `line_cycle_cost` now runs even when `new_rev > old_rev`, but `route_existing` already ran on line 113 and `line_cycle_cost` ([route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L22-L26)) only walks the already-routed path (at most 2 ends per line).

3. derived state: none
Nothing stored changes shape; both call sites rank already-routed candidates at edit/query time.

4. visible: as asked
Matches her 12-11 answer ("yeah pick the quickest run with reversal only breaking ties, be consistent", [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L658)) and her 12-09 principle on partway reversals by cost: E23 picks the quicker run and `turn_offers` offers a quicker loop turn even with an extra partway reversal; existing saved lines keep their stops until edited; no new player text.

4b. limits: ok
No fixed speed or memory stop rules. The two removed reversal-first gates (`runs.rs:492` and `route_search.rs:114`) are named with what they held up (existing `oneleg_tests.rs` E23 tests where both rankings agree; turnaround time is already priced in `line_cycle_cost`).

5. gaps: one stale doc sentence missed
- **Readers:** verified against master by grep. Every unhinted caller of `autofill`/`autofill_in`, plus `turn_offers` (`lines.rs:47, :976`, `stop_pass_tests.rs:80`) and `line_partway_reversals` (`route_search.rs:104, :114`), matches the plan's table. (Minor: [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L375) `seed_empty_lap1` also passes `Some(PathHint::Run0(...))` and skips E23.)
- **Docs:** in addition to [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L181) and [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1789-L1790), [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1599-L1601) still carries the stale T-3711 sentence ("the one whose line turns back fewer times over both runs") right above the T-5686 cost-pricing sentences — update it alongside `DECISIONS.md:181`.
- **Done command, tests, fixture, edit pricing:** `agent_cargo.py test --full` and `gates.mjs --change fix` match `CLAUDE.md` ("Trip figures, sim"); no new step after an edit; comparator unit test needs no fixture and no invented map is added.

CHECK: PASS WITH FIXES
