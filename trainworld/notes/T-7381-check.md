VERDICT: simplest
- Raising T-7360's upper level limit on `store_04_split_ways` by replacing `Network::legacy_04: bool` with the save's load level (`u32`, 0 outside load) reuses the single load-time conversion without adding a second rule or line-repair guesswork ([T-7381-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7381-plan.md#L47-L54), [ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/ways.rs#L190-L212)).
- The lower bound `> OLD_STATION_WAYS` (18) is genuinely needed so `pin_station_runs` ([wasm/saves.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/wasm/saves.rs#L275-L278), [ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/ways.rs#L246-L260)) still sees unset ways on pre-0.4 saves; skipping `auto_turnbacks` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1214), populated at [save/decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L627) and not taken until [wasm/saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L372)) is exact and adds no new state.

2. edit time ok
- Runs only once on load in `reload_with` ([world/load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/world/load.rs#L47-L49)), gated by `load` and the cleared load level, and returns immediately when `old_side_joins` is empty ([ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/ways.rs#L191-L193)); no edit, trial, or preview path calls it.

3. derived state: none
- Restored directions are stored once on `TrackRec::way` during load ([ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/ways.rs#L200)); the load level field is a transient load handoff cleared at the end of `reload_with`, replacing `legacy_04` ([net.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/net.rs#L1491-L1492)).

4. visible: as asked
- 0.4 saves re-saved in a 0.5 beta open with their split singles one-way as the beta showed them, their lines keep running with the same stops, and `lay_old_loops` no longer widens those singles into free loops ([T-7381-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7381-plan.md#L101-L110)). No unasked UI or behaviour.

4b. limits: ok
- No fixed speed or memory stop rules; the stop rule compares held lines against T-7360's run ([T-7381-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7381-plan.md#L154)).
- Removes T-7360's `<= LEGACY_04_LEVEL` upper limit and explains what it held up (beta saves up to 0.5.0.5 still carry `old_side_joins` and ran the same direction rule; post-T-7286 saves carry none).
- 0 track rule rows added or reworded (only [docs/track-and-service.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/docs/track-and-service.md#L279-L283) is updated).

5. gaps: one ordering bug in clearing the load level
- **Fix needed (`load_level` cleared before Part B):** the plan says to clear the load level "where `legacy_04` is cleared" ([T-7381-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7381-plan.md#L74-L75)) and also says to "limit Part B to level 41 and lower with the same number" if Helsinki L10 changes ([T-7381-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7381-plan.md#L83-L85)). In [world/load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/world/load.rs#L150-L152), `self.net.legacy_04 = false` runs at line 150, **before** `self.settle_net()` at line 152 calls `self.store_missing_ends()` ([world/load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/world/load.rs#L226-L229)) -> `self.net.store_split_pairs()` ([world/load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/world/load.rs#L285)). Clear `load_level = 0` **after** `self.settle_net()` (inside `if load`), and gate Part B on `1..=LEGACY_04_LEVEL` if triggered so `0` outside a load never matches.
- **Verified ok:** all four rows in the Readers table match `git grep` (`old_side_joins`, `legacy_04`, `auto_turnbacks`, `OLD_STATION_WAYS`); the two allowed test expectation changes ([wasm/conns_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/wasm/conns_tests.rs#L731-L754) part 1 and [wasm/conns_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7360/trainworld/sim/src/track/wasm/conns_tests.rs#L978-L985) level 42 control) are the only tests affected; fixture `artifacts/trainworld/scratch/t7381/sg-beta105.net` exists; done command covers `--full`, ignored Singapore test, wasm, `held-saves.mjs`, and `gates.mjs`.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L708) carries no goal tag in T-7381's head line.
- Against [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no new refusals or rollbacks (T4, T9 untouched), player-set ways stay untouched (T6), 0 track rules added (T8), and stopping `lay_old_loops` from widening beta split singles helps T1.

CHECK: PASS WITH FIXES
