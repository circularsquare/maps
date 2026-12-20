VERDICT: simplest
T-6769 already put the room in one owner (the station's stored spread). Solving the new faces around `old`'s middle inside `spread_delta` ([lanes.rs:433-464](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L433-L464)) and passing the same `before` to the ghost ([across.rs:107-126](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/across.rs#L107-L126), [spread.rs:982-1008](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L982-L1008)) fixes the root fault with no new state or repair pass.

2. edit time ok
`spread_delta` adds one `solve_shifts` per parallel group (linear in lanes, [lanes.rs:353-374](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L353-L374)). Ghost hover adds one local `spread_before` when `joined` is a faced station ([spread.rs:636-640](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L636-L640)), matching what `apply_spread_updates` already does on click ([ops.rs:344](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L344), [ops.rs:1187](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1187)).

3. derived state: none
No new stored or cached state is added; one ghost/edit divergence is removed (`spread_of_with_nodes` and `spread_shifts_with_nodes` previously used `SpreadAsk::default()` at [spread.rs:984](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L984), [spread.rs:996](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L996)).

4. visible: as asked
Adding a platform on a parallel track laid beside a station succeeds without moving the station's track, and the ghost matches the click; no new text or controls.

4b. limits: ok
No fixed speed/memory thresholds, no removed penalties/rules/test limits, and 0 track-rule rows added or rewritten (R16 at [track-rules.md:83](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L83) stays 11 words; only its Check cell gains the new test).

5. gaps: `t6578_side_by_side_delete_takes_off_only_its_push` ([spread_tests.rs:1959-1990](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L1959-L1990)) will fail under this plan and conflicts with its Stop rule.
- Readers table verified by `git grep` across `trainworld/sim/src/track/`: every reader of `solve_shifts`, `spread_delta`, `SpreadAsk.before`, `spread_of_with_nodes`, `spread_shifts_with_nodes`, `pick_pushes`, `pick_shifts`, and `spread_before` matches the plan's table. Done command, fixture, and pricing (still via `Op::Spread` inside `apply`/`dry_apply`) are sound, and no off-by-default setting is added.
- **Missed breaking test:** in `t6578_side_by_side_delete_takes_off_only_its_push`, `top` (lanes 0-1) and `bottom` (lanes 2-3) share a cluster with `stored = [+3, +3, -3, -3]` (or `[+1, +1, -1, -1]` when `wide`) and `old_middle` between lanes 1 and 2. Deleting `owner` (`top`) re-solves `member` (`bottom`) with `before: Some(&prev.spread)` ([ops.rs:379](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L379)). On master, `ls.shift` re-centres on `bottom` (`[+6, +6, 0, 0]`), so `pinned = [+6, +6, 0, 0]` (2 pushes on `top`, matching [spread_tests.rs:1983-1985](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L1983-L1985)). With this plan, `spread_delta` solves `bottom` around `old_middle` (`[+3, +3, -3, -3]`), so `pinned = [+3, +3, -3, -3]` (4 pushes; neither track moves). Keeping `+3`/`-3` is actually better under R8 and Track Goal 1, so the plan should either pre-approve updating `t6578`'s expected pushes (instead of citing it as passing and requiring all of `spread_tests.rs` to pass unchanged) or note that the worker will stop and ask on `t6578`.

6. goals: none further away
T-7207 has no goal tag in [TASKS.md:982](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L982). No new refusal, rollback, or undo is added; Track 1 and Track 9 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) become more true.

CHECK: PASS WITH FIXES
