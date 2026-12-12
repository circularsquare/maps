VERDICT: simplest
Matches Anita's 12-12 bundled-switch call, drops tree `t6349`'s three workarounds (`across_built`, `Touch.placed_platforms`, and the re-enabled-half loop in [links.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6349/trainworld/sim/src/track/wasm/links.rs#L286-L291)), keeps R41 strict, and uses one on-demand `held_off` read at Construct all instead of syncing switches across `lengthen_op`, joins, cuts, and old saves.

2. edit time ok
Disable/Enable walk only the picked pieces/stops; explicit Construct walks only the boundary of its piece set; `held_off` runs only on Construct all and its quote, short-circuiting with zero walks when nothing is switched off. No whole-world scan inside a loop, no cache skipped.

3. derived state: none
`EdgeData.off` and `StationData.off` remain the only stored flags; `held_off` is computed on read for Construct all and its quote, with nothing kept in sync after edits.

4. visible: as asked
Matches Anita's 12-12 bundled-switch rule and the orchestrator's explicit-Construct call; no new UI or player text.

4b. limits: ok
No fixed speed or memory stop rules; restores strict R41 and replaces plan 1's unreleased one-way switch rule with Anita's bundled rule.

5. gaps: three concrete fixes needed before building (plus one minor edge case):
- **Built station over blueprint pieces breaks `platform_group` / `held_off`:** Plan line 21 restricts `platform_group` to "blueprint stops", but a built station can sit over two blueprint pieces (the plan's own test at line 129 creates this state via `construct(&[], &[Av E])`). Skipping built stops in `platform_group` lets one blueprint piece under `Av E` be disabled while the other stays enabled, so `construct_all()` builds half the platform and is refused `Meets::Built` at [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1601). Fix: traverse through built stops' `platform_pieces` to bundle their blueprint pieces (only skipping the `off` write on built stations, as [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L435) already does).
- **Quote/charge mismatch via `spread_price` on `held_off()` members:** [costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L65) calls `self.spread_price(n)`, whose readers [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1691) and [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1745) check raw `station_off` / `edge_off` rather than `held_off()`. If a `held_off()` blueprint station shares a stored spread cluster with an active blueprint station (or an active spread pushes onto a `held_off()` piece), `blueprint_cost_items` will drop or over-quote the spread against `construct_all`'s charge. (Also note [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L220-L230) quotes one piece's `e.cost` on the single-piece Construct button while `construct(&[e], &[])` charges for `platform_closure`.)
- **Missed breaking test:** [blueprint_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L157-L164) switches off end station `n0` on unbuilt `edges[0]` and then asserts `b.off_edges() == edges[1..]`. Bundling `n0` with `edges[0]` will fail line 164 (plan lines 133-134 missed it).
- **Minor:** In [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L190-L197) and [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L271-L277), if the only remaining blueprint is a mixed `held_off()` group, `blueprint_cost_items` returns empty, while prepending `held_off()` switch-off ops makes `construct_all_ops()` non-empty so `construct_all()` succeeds with $0 charge instead of `NothingToConstruct`. (Also, plan line 60 says master left a built station flagged off, but [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L949) already stores `off: d.off && !d.built`.) Done command and fixture are valid.

CHECK: PASS WITH FIXES
