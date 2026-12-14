VERDICT: simplest
This is a measuring-only landing (`trainworld/notes/T-6426.md` only; no production code changes) for grouping that already landed on master (`f4fc130f9`). Using two throwaway worktrees at master's tip—one untouched (`t6426m`) and one with the single join condition in [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L212-L215) disabled (`t6426ref`)—isolates the join cleanly from later master commits and avoids mutating the main tree's WASM via `snap_wasm.py` ([edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L1076-L1079)).

2. edit time ok
No production code changes; the throwaway edit in `t6426ref` is never landed and the tree is removed in step 3 ([T-6426-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6426-plan.md#L44-L45), [T-6426-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6426-plan.md#L93-L95)).

3. derived state: none
No production code or state is added. The existing `cs.waitingStop` and `cs.stopFolds` live in [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L420-L421) and are cleared on start/edit/restart ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L215-L220), [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L329)).

4. visible: as asked
Nothing new is visible to the player; the grouping already shipped in `f4fc130f9`, and this task only measures it on boblovespi's save per [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L182-L184).

4b. limits: ok
All three stop rules and the Goal check compare `t6426m` against `t6426ref` or against master's own lone first clicks in the same session, with no fixed speed or memory numbers ([T-6426-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6426-plan.md#L47-L57)). No penalty, rule, or test limit is removed.

5. gaps: none
- **Readers:** Every reader in the plan's table was verified by `git grep` and matches master (`waitingStop` at [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L312), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L215-L220), `clockMain.ts:769`; `stopFolds` at [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L327-L329), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L229-L233), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L689-L690); `toggle_stops` at `lines.rs:297`, `clockEdits.ts:444`, `stop_edit_tests.rs`; `sendStopEdit` at `world.ts:140`, [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L280); burst reads at [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L764-L793)). Nothing is moved or deleted.
- **Done command & outputs:** [bench_hold.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/bench_hold.ps1#L24) accepts `-Cores 4 -Run "..."`, and [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L1063-L1066) accepts `--save`, `--only stop,burst`, `--steps`, `--runs 3`, `--label`. Per-click `work` (`folded`, `queued`, `apply`) is written to the split JSON ([edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L252), [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L1147); `ms.folded` set at [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L335)).
- **Fixture & pricing:** `C:\Users\anita\Downloads\trainsworld-new-york-boblovespi-day-511.save` exists on disk and is listed in [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L52). No edit step or pricing path is touched.

CHECK: PASS
