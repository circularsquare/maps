VERDICT: simplest

1. Fixing the timing in [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs) with one helper (`T.undoAtClick()`) is simpler than adding a synchronous bypass in [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L183-L209), where `undoTurn()` must still register `undoing` for later stop edits (`queueStopEdit`, [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L131)) and resolves in microtasks before any frame or worker message.
   rule: An undo draws its change immediately at the click (unchanged by this check-only fix); exceptions: after an edit an undo cannot take back whole such as Construct (keep: would draw a partial/wrong revert), across a draw-anchor move (keep: old-anchor positions would hide every edge/line/station), or while another edit/click is still out (keep: undo must wait for the in-flight click's order).

2. edit time ok
   No production app or sim code is changed; only [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs) and [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L200) are edited.

3. derived state: none
   `T.undoAtClick()` is a check helper that reads existing `R.ahead` and `pm.pendingNow()` directly without caching or duplicating game state.

4. visible: as asked
   No player-visible UI, strings, or game behavior changes.

5. limits: ok
   No fixed speed or memory stop rule is used, no refusal or limit is loosened, and no track rule rows are touched. Expected results stay the same, and the two "nothing drawn" checks are tightened to verify the undo was handled.

6. gaps: two small check details in `T.undoAtClick()`
   - **Stale `undoMiss` on iteration 2 of line 300**: The loop at [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs#L285-L308) runs twice (`'a train count'`, then `'a deleted line'`). On iteration 2, `undoMiss` is already `"the draw anchor moved"` from iteration 1, so checking `undoMiss` alone does not prove `pendingSent` ran before reading `R.ahead`. Also assert `at > 0` (the entries' count `T.undoAtClick()` already returns, created unconditionally in [pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L331-L334)) at both line 300 and line 437.
   - **Preserve `m.edges.size` in `drawn`**: [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs#L438) sums `+ m.edges.size` in addition to the 6 fields summed at lines 205, 352, and 367 (Construct changes edge `built` state). Include `m.edges.size` in `T.undoAtClick()`'s `drawn` sum so line 438 does not drop that check.
   - **Verified claims**: `undoTurn()` in [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L183-L208) awaits `afterStopEdits().finally(...)` ([world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L155-L161)) with no timer when idle before calling `sendEdit()` -> `clockClient.ts:1619` `pendingSent()`. `docs/architecture.md:200` indeed still lists `, a new line or copy` under `noUndo`, though [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L129) and [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L227-L232) join them (T-4185) and [clockWord.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWord.ts#L57) only sets `noUndo` when `!api.can_undo()`. `node trainworld/checks/t4170-one-path.mjs <url>` is allowed by `checks_scripts()` / `agy_checks` / `_codex_rule` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L501-L506) (verified by reading; python cannot be executed in this read-only check), fits the single-run budget, and master's failing result is cited in the plan.

## Goals

- No goal tag is in `T-8391`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L504-L506)).
- goals: none further away

CHECK: PASS WITH FIXES
