VERDICT: simplest
The local branch-leg predicate in `stubturn.rs` removes the piece-count gates and host-geometry dependency in one place without adding a pair-walk helper or stored relation.

2. edit time ok
`update_stub_turns` (`trainworld/sim/src/track/net/derive.rs:238`) already runs only over the touched component; the new crossover test reads `linked_ends` at the single's two end nodes (`conns.rs:1266`); two-way singles still exit `stub_at` and `stub_walk` immediately.

3. derived state: none
`StubTurns` (`stubturn.rs:29`) is already derived per edit and asserted equal to a full recompile in test builds (`net/derive.rs:404`).

4. visible: as asked
A crossover between two one-way singles now lets a line turn back (clearing `NoRoomForCrossovers` and the R58 unusable badges on its ends), with no new player text and an ack noted for the routing-rule change.

4b. limits: ok
No fixed speed/memory thresholds; removing the `count < 2` gate and "single track set one way is never reversed down" exception is justified because a lone one-way single has no branch-leg crossover at both ends (and the second half of the new unit test verifies it).

5. gaps: three small fixes needed before launch:
- `trainworld/sim/src/track/pair_walk.rs:5-21` (`turn_step_clear`, called from `stubturn.rs:350` in `stub_walk`): iterates every port `c` at the node without skipping `single == e || single == o`. Previously `stub_walk` only walked 2+ track pieces so `slots.len() == 1` was never true for `e` or `o`; now `e` can be a one-way single split off a double with `Join::Link` (`wasm/route.rs:1910,2081,2191`), causing `linked_ends(c, i)` to match `ours` and return `false`, blocking `stub_walk` at node 332. Fix: skip `single == e || single == o` in `turn_step_clear` and add `pair_walk.rs` to Production files.
- `trainworld/sim/src/track/stubturn.rs:186,296` (`stub_at`, `stub_walk`): letting `count < 2` through when `edge_way(e) != 0` must still reject `count == 0` (busways, excluded by `line_slots(e, false)`), i.e. require `count == 1 && self.edge_way(e) != 0`.
- `trainworld/sim/src/track/wasm/mend_tests.rs` & Done command: `t6822_her_friesenstrasse_turns_at_her_crossover` loads an untracked save from `artifacts/trainworld/scratch/...` like `t6551_her_berlin_save_node1` (`mend_tests.rs:922`), so it needs `#[ignore = "..."]` and the Done command needs an explicit `agent_cargo.py test t6822_her_friesenstrasse_turns_at_her_crossover -- --ignored` alongside `test --full`.

6. goal T7 still untrue: `TASKS.md:821` tags T-6822 `{goal:T7}` ("Every crossover mark is a real crossover you can select and delete", `GOALS.md:15`), but this plan does not touch crossover marks (it serves T3); held by nobody.
goals: none further away

CHECK: PASS WITH FIXES
