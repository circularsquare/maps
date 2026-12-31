1. Simplest model and rule

VERDICT: simplest

- Reusing `move_plan_rows`'s existing `in_move_layout` visit ([move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L49-L72), [move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L648-L744)) and parameterising `cable_towers` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L288-L354)) and `inactive_crossings` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1640-L1660)) avoids laying the network again and deletes `crosses_unseen` from inactive crossings and diamonds with no second model left behind.
- rule: While a move waits for Construct, flat crossing marks and cable towers stand where their track is drawn — today's place for built track, Construct's place for planned track and the move overlay; exceptions: none.

2. Edit time

edit time ok

- When `!a.has_move_plan()`, `move_plan_rows` is not called ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L400)), so normal edits pay nothing.
- While a move waits, `readPlan` runs once per edit ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L397-L400)) and `buildStateSteps` skips `inactive_crossings_info` and `cable_towers` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L830), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L870)). Inside `in_move_layout`, pass `moved.pieces` to the existing `crossover_diamonds_on` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L690-L710)) rather than scanning every crossover in the world twice.

3. Derived state

derived state: none

- Nothing is stored in the sim; `crossings` and `towers` are read on demand from the same helpers. In the worker, the two lists live beside `planRows` in `readPlan` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L393-L402)) and are replaced on every `cs.changes` bump (see gap 2 for clearing on empty plans).

4. Visible extras and controls

visible: as asked
controls: none new

- Only updates existing crossing marks and cable towers (`networkMarks.ts` unchanged); no new UI or controls.

5. Limits, refusals and track rules

limits: ok

- No fixed speed or memory numbers (`edit-work.mjs` compares against master in the same run). No refusal is loosened or removed. No track rule is added or rewritten (`R118` in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L186) already covers it).

6. Gaps

gaps: 3 small fixes before launch

- **Today-list filter for crossings vs towers ([T-8408-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8408-plan.md#L28)):** "today's lists without those that belong *only* to unbuilt pieces in `moved.pieces`" is right for a shared-node **tower** (a staying piece at that node still needs its tower), but wrong for a **crossing** of `(e1, e2)`: a crossing does not exist at today's place if **either** `e1` or `e2` is an unbuilt piece in `moved.pieces` (matching `crosses_unseen`'s `.any(...)` at [move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/move_plan.rs#L453-L455)). Implementing `.all(...)` for crossings would break `t7546_an_edit_that_ends_a_move_is_a_discard` ([move_plan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan_tests.rs#L872)). State `.any(...)` for crossings and `.all(...)` for shared-node towers.
- **Clearing the worker's two lists ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L400-L402), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L139-L155)):** `readPlan` returns early at line 401 when `!planRows && !planned.size && !plannedNodes.size && !plannedLines.size`. Clear the two cached lists before that early return (and in `forget(true)`), or they can outlive a move plan whose other maps were empty.
- **Missed reader and `cable_towers` neighbour bends:** `app/src/workers/clockSnapshot.ts:612` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L612)) also calls `parseMovePlan(s.movePlanRows)` (safe, just missing from the Readers list). Also note in `cable_towers` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L292-L316)) that `turned_joints` and `near` must still see adjacent cable edges before filtering emitted towers, so a tower at a joint between a moved and unmoved cable keeps its bend info.
- Checked ok: all commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L296); budget row fits [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L114-L123); no new track `#[test]` is added (extends `t7546_a_branch_follows_its_moved_track` at [move_plan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan_tests.rs#L446)); fixture `t7883_cabins_go_round_at_both_ends` ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L441)) and 2-run stop instruction are present; changelog area `track` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); removing `crosses_unseen` from `append_diamond_crossings_where` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L830-L857)) cannot affect active diamonds since active requires both edges built.

## Goals

- No goal id in `T-8408`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L336-L338)).
- goals: none further away.

## Worth its minutes, or is a smaller change nearly as good?

A ~10-minute change — skipping unbuilt moving cables in `cable_towers` with `waits_to_move` (matching what `crosses_unseen` already does for crossings) — removes the only jarring visual bug (towers floating in mid-air where no cable is drawn). What the remaining ~50 minutes buy is showing planned towers along a moved cable's new path before Construct, and showing inactive crossing Xs at a moved planned track's new crossing (which only appears while a track tool is active). If minutes are tight, the 10-minute hide is nearly as good for what players see; the 60-minute plan is worth it only if you want `R118` completely uniform and `crosses_unseen` gone from inactive crossings.

CHECK: PASS WITH FIXES
