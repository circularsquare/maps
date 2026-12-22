Landing 1 of the check in notes/T-7229-check.md, which covers both.

VERDICT: simplest

1. Simplest model: one owner (`apply_host_edit` in [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L602-L653)) materializes planned junctions when a piece ending at them becomes built, deleting Construct's copy ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L480-L484), [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L625)), the split-and-rollback machinery in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L604-L769), and `plan_crossover`'s/`plan_parallel_crossover`'s separate split/wiring paths in [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L363-L520). No old model is kept beside the new one; old saves load as ordinary joints without migration.

2. edit time ok
- No whole-world scan is added inside a loop; `crossover_stretches` reads one piece's `blueprint_nodes()` (capped at 15), and `apply_host_edit` walks only the edit's own ops.
- Automatic turnbacks and joint-drawn crossovers stop splitting built hosts and reworking passing lines until Construct or leaving Edit stops.

3. derived state: none
- Stretches are computed on demand from the piece's stored `blueprint_nodes()`. No new cache, table, or copy is added.

4. visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L152-L155) (T-7229) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L699-L701) (T-7422): no recalculation of other lines until leaving Edit stops / Construct, no new in-game text, same routes, prices, and track look.

5. limits: ok
- Stop rule compares `edit-work.mjs` against master in the same run (no fixed speed or memory number).
- No penalty, rule, test limit, or refusal is removed or loosened; 0 rule rows added or rewritten.

6. gaps: `docs/track-rules.md` test cap and unnamed new tests in Landing 1.
- **R13 is already at the 5-test cap:** [T-7229-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7229-plan.md#L62) says R13 has 4 tests named now, so the new one fits. In [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L112-L147), `checkNames` counts every backticked symbol after a file token, so R13 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L77)) already has **5**: `invariants.rs` `after`, `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`, `t6551_delete_tracks_keeps_straight_joins`, `t6612_add_track_beside_a_single_keeps_its_joins`, and `t7228_merge_and_flyover_on_a_running_line_owe_nothing`. Adding `t7422_a_joint_keeps_planned_junctions_planned` to R13 without replacing one of those 5 will fail `checks/track-rules.mjs`.
- **Two other Landing 1 tests have no rule row:** [T-7229-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7229-plan.md#L46-L47) adds a "Four tracks" test and a "Terminal bought on a built station with one drawn leg" test in `wasm/tests/answer_tests.rs`, which is not in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L153)). Either fold them into existing `#[test]` functions or name a rule row with room (< 5 entries) for each. (Landing 2's R63 has 4 entries and R80 swaps one of its 5, so both pass.)
- **Verified ok:** all readers in the Readers table match master; all 6 done commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) (by inspection; couldn't run Python in read-only mode) and fit the "Edit speed" / "Trip figures, sim" budget rows plus `held-saves.mjs` (citing [handoff.md](file:///C:/Users/anita/projects/maps/trainworld/notes/handoff.md#L19)'s 5 failing master lines); pricing is consistent across `construct_quote`/`trial_with_bill` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L185-L202), [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L409-L424)), Terminal `EditMode::priced` ([upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L68-L70)), and `finalize_line_crossovers` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1765-L1803), [costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L404-L414)); fixtures and the 2-run stop instruction are present. (Minor: [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md) has no `finalize_line_crossovers` line, so the conditional check on line 88 is a no-op.)

## Goals

- goal P1 still untrue: unbuilt stations, Construct/New line, passing loops, and settling/timing still do whole-save or host-cutting work; held by T-7231, T-7236, T-7311, T-7313, T-7244 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L156-L174)).
- goal T4 still untrue: other drawing refusals outside [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L8-L15)'s listed cases remain; held by T-7418 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L695-L697)) and other open T4 tasks.
- goals: none further away

CHECK: PASS WITH FIXES
