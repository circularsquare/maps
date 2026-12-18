VERDICT: simplest
- Deleting `|| self.pin == Pin::Any` in `RunStop::stand` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L107)) and checking `reachable_places` across sides 0 and 1 in `open_end` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L138)) unifies exact and normal `A` on every turning end with no override in `stand_list` and no repair step. Rings never retain `Pin::Any` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L129), [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L859)), and stop 0's `Stand` on a balloon is skipped by `append_layers` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L342)) and `serve_walk` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L148)).

2. edit time ok
- Removes one boolean clause in `RunStop::stand` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L107)) and adds at most one `reachable_places` call per turning end inside `open_end`, gated behind `flexible` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L133-L138)). No whole-world scan, skipped cache, or whole-save work.

3. derived state: none
- `RunStop.side` is already stored and rewritten from the routed path by `settle_auto` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L855-L861)).

4. visible: as asked
- Exact lines on `A` at a turning end turn from whichever side gives the quicker round trip, with `A` lit on the routed side; no new controls, no new player text, and R93's wording is unchanged ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L153)).

4b. limits: ok
- No fixed speed or memory numbers; the new test compares against the side-1 pin's round trip in the same run, and the stop rule is a 2-try fixture check ([T-6902-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6902-plan.md#L63-L68)). No penalty, rule, or test limit removed.

5. gaps: none
- Readers verified by grep against [T-6902-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6902-plan.md#L79-L94): all 6 `Pin::Any` sites ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L107), [L838](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L838), [L859](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L859); [late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L381), [L444](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L444); [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1141)), the sole `Stand.side` reader (`stand_on`, [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L82)), all `stand_list`/`run_stands` callers, and all `.stand()` callers match.
- Done command includes `agent_cargo.py test --full`, `agent_cargo.py wasm` before `held-saves.mjs`, and `gates.mjs --change fix` ([T-6902-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6902-plan.md#L122-L128)).
- Fixture `scenes::double_line()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L134-L146)) matches the shape; `open_end` keeps `stop.side == side` in `arrivals` so `t6543_exact_end_uses_all_turning_room` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L13-L42)) stays green. No off-by-default setting or post-edit pricing step added.

6. goals: none further away
- `T-6902` has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L897).
- Track 6 holds (`A` picks "any platform", and pinned platforms still hold their side via `Stand.pinned`, [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L86-L93)); Track 8 is unaffected (0 rules added/removed); no new refusal or rollback (Track 4/9 unaffected); no perf regression.

CHECK: PASS
