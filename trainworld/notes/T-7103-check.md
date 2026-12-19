1.
VERDICT: simplest
- Pricing an end-moving slot by `propose_cycle` alone would change picks under D1 (`MidRun::UntilClosed`), because [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L921-L956) uses turnbacks-only (`propose_cands(UntilClosed, true)`) when existing track closes and all candidates only when it does not.
- Using `Pass::rest` at `search_one`'s starts as a zero-state floor gate reuses the pass `route_on_track` already builds, adds no extra search, and avoids all candidate/recount complexity.

2. edit time ok
- No extra search, no whole-world scan, and no cache skipped: a floored slot builds the same `Pass` master built ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1243-L1248)) and returns before settling any state; a non-floored slot runs master's exact searches plus one comparison per start.

3. derived state: none
- `gate: f64` and `floored: &mut bool` are local to one `route_on_track` / `route_cycle_search` call beside `limit`/`ub` and `cut`; nothing is stored across edits.

4. visible: as asked
- No UI, player text, refusal, or pick changes; only faster stop hovers and clicks where losing end-moving slots are floored.

4b. limits: ok
- All stop rules compare against master in the same session or check a ratio of capped searches ([T-7103-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7103-plan.md#L59-L61), [T-7103-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7103-plan.md#L127-L136)); no fixed speed or memory number.
- No penalty, rule, or test limit removed. Track rules add 0, remove 0, rewrite 0 rows (only E34's Check cell in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L108)).

5. gaps: two fixes needed before launch (one `LapMode::Either` soundness bug, one missing reader)
- **`LapMode::Either` pick mismatch if `balloon` is gated after `circle` is not floored:** in `route_lap` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1216-L1234)), `Either` compares `circle.cost_s + dwell_s` against `balloon.cost_s`. If `circle` is not floored and returns `190 s` (`real_cost_s = 220 s` with `dwell_s = 30 s`) while `gate = 200 s` and `balloon`'s floor is `210 s`, gating `balloon` skips it so `route_lap` returns `circle` (`190 s`, beating `best = 200 s` and winning) whereas master returns `balloon` (`210 s`, losing); it can also flip `routed.loop_kind` in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L922). Fix: since `balloon`'s floor is always `>= circle`'s floor (`Pass::new` at [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L670) only adds `terminus_s >= 0` for `!circle`), in `LapMode::Either` pass `gate` to `circle` only: if `circle` is floored, skip `balloon` and set `*floored = true`; if `circle` is not floored, pass `f64::INFINITY` to `balloon`. (Also ensure `search_one` does not mark `*floored = true` when unbarred `starts` is empty, and have `route_with`'s `inp.no_partway` branch at [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L243-L259) return `(None, None)` immediately when the strict search is floored.)
- **Missing reader of `route_on_track`:** `plan_removal_ops` at [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1048) calls `route_on_track` and is omitted from the plan's Readers table and Production files (passes `f64::INFINITY` for the gate).
- All other readers, the done command, `y_line` fixture ([stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L55-L66)), `Bound::Check` coverage, and the edit-speed budget are complete.

6. goal P1 still untrue: Seoul stop clicks without a hover still run the winning slot's own searches (and any losing end-moving slot whose floor is under `best`), and other big-save edit waits remain; held by T-6934, T-7101, T-7102, and T-6558..T-6963 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L303-L310)).
goals: none further away
- Adds no refusal, rollback, or undone edit (T4, T9 untouched), changes no track rule (T8 untouched), and preserves master's picks once the `LapMode::Either` fix in item 5 is applied.

CHECK: PASS WITH FIXES
