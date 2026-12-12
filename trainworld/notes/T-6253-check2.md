VERDICT: simplest
- `Touch::ports_before` already captures each touched node's last-derived `Ports` before `set_edge` mutates it ([net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L235-L240), [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1084-L1086)), and `Ports::add` is called only in `set_edge` ([net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L269-L270)).
- Falling back to `self.touch.ports_before` in `set_edge`'s `kept` closure ([net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L248)) fixes all rollback paths (`Op::Batch`, `Op::Split`, `Op::DeleteEdge` in [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L839-L906), and raw inverses) at the single write site without re-deriving on refusal.

2. edit time ok
- Only runs when an end moves to a different node in `set_edge` ([net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L248)): one `HashMap::get` on `self.touch.ports_before` and a scan of at most `MAX_PORTS` (8) entries ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L24)). No derive added on refusal, no whole-world scan, no cache skipped.

3. derived state: none
- Reuses existing `Touch::ports_before` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1086)), cleared by `take_touch` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L25-L32)); `derive_node` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L304-L350)) remains the sole writer of derived sides and ranks.

4. visible: as asked
- Internal invariant fix with no UI, text, or routing-rule changes; resolves the six broken lines on her Korea save's 430-station passing edit and prevents refused split-batch sketches from corrupting nearby junction port sides.

4b. limits: ok
- Stop rules (a)-(d) are correctness checks against master's broken list and the six known lines; `t6179_day324_loads_in_time` ([load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L39-L68)) asserts no speed number (`T6179_SECS=3600` is only the test timeout) and compares timings against master's. No penalty, rule, or test limit is removed (`t5417_delete_edge_no_inline_reroute` in [world/impact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact_tests.rs#L314-L331) replaces its derive workaround with a stricter port-equality assert).

5. gaps: none
- Verified by `git grep`: `Touch::ports_before` has only the three sites the plan lists ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1086), [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L141), [net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L236-L238)); `Ports::add`/`remove` are called only in `set_edge` ([net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L244-L270)); all `apply_raw` and `apply_and_derive` rollback paths route through `set_edge`.
- No overlap with T-6017 ([T-6017-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6017-plan.md#L144-L148)); done commands, fixtures (`t5417_split_back_vias` + `add_point` as in [drag_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/drag_tests.rs#L235) + her Korea save), and edit pricing paths (unchanged) all check out.

CHECK: PASS
