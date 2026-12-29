VERDICT: simplest
1. Deleting `wrong_cost`, `StubW::slow_s`, and `StepKind::Stub::slow_s` leaves one per-entry source (`st.slow`, [stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L258-L260)) shared by search, `run_price`, and `build_run`. (`StubW::r` also has no production reader left once `wrong_cost` goes; [stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L537) only checks `is_some()`.)
rule: A train running against its track's way goes at most 40 km/h once more than 450 m from where it turns back; exceptions: none (a shunt turns within 440 m, so it never exceeds 450 m).

2. edit time ok
No whole-world scan or skipped gate; `edit-work.mjs` compares against master on `typical` and `big`. Note for step 4: store each entry's extra seconds on `st.slow` at derive time (as [stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L374-L378) already computes) instead of calling `edge_limits` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L54), allocates a `Vec`) inside the search loop.

3. derived state: none
Removes the duplicate switch-level `StubW::slow_s` and reuses existing `StubTurns::slow` (rebuilt with `StubTurns`). Search, `run_price`, and `build_run` all read that one source.

4. visible: as asked
Internal route-pricing consistency fix; no UI or player-text change.

5. limits: ok
No fixed speed/memory number, no loosened tolerance (`assert_price` at [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L653-L657) stays unchanged), and no removed refusal. R73 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L148)) is unchanged (21 words <= 30).

6. gaps: 3 small fixes for the brief
- [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L148) (R73 code column) still cites `wrong_cost`, which step 5 deletes; update that code pointer.
- Done when says "From master, `node trainworld/checks/edit-work.mjs t8021 --saves typical,big`", but a worker runs from its own tree; [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L298-L302) already resolves `maps()` from the worker's tree (pass `<tree>`). All commands pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L309) and fit the `Trip figures, sim` / `Edit speed` budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120-L121)).
- Step 7 checks [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L181-L208); also check its start-entry pricing at line 156 (`net.entry_time(p)`).
- All other master citations, callers (`wrong_cost`, `stub_w`, `stub_steps`, `StepKind::Stub`, `entry_runs`, `each_shunt`), and extended tests (`t6348_router_price_is_the_stored_price`, `t6124_shunt_through_plain_joint_not_capped`, no new unnamed track tests) verified.

## Goals
`T-8021` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L81-L83)) has no goal tag.
goals: none further away

CHECK: PASS WITH FIXES
