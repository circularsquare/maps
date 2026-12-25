1.
VERDICT: simplest
Removing `T-7739` deletes the entire waiting-target subsystem (`line_set`/`AskRows`, `raise_waiting`, `room_grew`, `Begun::waiting`, `asked_rows`, `came_back`, `without_returns`, `line_row_set`, `schedule.goesBack`) and leaves only `T-7517` (live 0.5.1.1). Keeping `T-7739.level` and switching `LWT1` to `ro` in [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L423) to skip and discard its bytes matches existing read-only legacy blocks ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L351-L418)) and satisfies `every_written_block_is_listed_and_counted_in_the_level` ([save/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L53-L66)) with no second model kept beside it.
rule: No line gets more trains because of an edit to another line; a line cut by full track stays at what runs until you raise it, reset it, or undo; exceptions: none.

2. edit time ok
Strictly less work per edit than master: deletes `forget_set` and the pre-edit `waiting_limits` scan ([world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1627-L1718)), `raise_waiting` and its potential second settle ([world/settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L302-L310)), `without_returns`/`came_back` ([wasm/edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L392-L409), [wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L517-L527)), and `line_row_set` hashing/serialization ([wasm/touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L128), [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L241)).

3. derived state: none
Adds no derived state; removes `Network::line_set`, `TrackWorld::asked_rows`, `TrackWorld::came_back`, `Begun::waiting`, and `RowFigs.set`.

4. visible: as asked
Matches Anita's 12-25 call (`"lets take out trains come back by themselvves."`, [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L241), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L705)), removing both the automatic return and the `schedule.goesBack` hover.

5. limits: ok
Check 3 ([T-7852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7852-plan.md#L38)) compares against master in the same `edit-work.mjs` run with no fixed speed/memory threshold. No penalty, rule, or test limit is removed or loosened; 0 track rule rows added or rewritten.

6. gaps: two fixes needed in Checks 2 and 4; all other readers, commands, and claims match master.
- **Check 2 wrong folder and worker allowlist ([T-7852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7852-plan.md#L37)):** `artifacts/trainworld/scratch/livevsnew` has no Hong Kong LRT 610 or 51-lines replay data; those live baselines (`cnt-live-hk.json`, `cnt-live-1..6.json`) and scripts (`r610.mjs`, `cmp.mjs`, `fin.mjs`) are in `artifacts/trainworld/scratch/t7836/p2/` ([notes/T-7852.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7852.md#L74)). In addition, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L696-L699) only lets `node` run scripts inside the tree or the worker's own `artifacts/trainworld/scratch/<tree>/`, and [r610.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7836/p2/r610.mjs#L4) hardcodes `.tw-snap/trainworld/app/src/wasm/track/sim.js`. Fix: point Check 2 to `artifacts/trainworld/scratch/t7836/p2/` for the live baseline JSONs and instruct the worker to copy/adapt the replay script into its own scratch folder pointing at its own tree's WASM.
- **Check 4 fixture ([T-7852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7852-plan.md#L39)):** names no save/scene fixture (nor the "if it doesn't reproduce in 2 runs..." stop rule) for the browser run; name [3-hong-kong.save](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/detour-tour/saves/3-hong-kong.save) or the paused New York sandbox setup from [notes/T-7739.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7739.md#L35).
- **Verified OK:** Every reader of `line_set`, `AskRows`, `put_set`, `asked_rows`, `came_back`, `without_returns`, `line_row_set`, `RowFigs.set`, `schedule.goesBack`, `LWT1`, and `c1133` ([changelog/next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L215-L225)) is covered by the plan's file list (note `each_limit_of` in [capacity/limits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/limits.rs#L231) is also called by `Capacity::turn_limits` at [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L308), which is in the plan's file list). Check 1 extends an existing save block test (0 new track tests). `edit-work.mjs` and `wiki_build.py` exist and are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L306), within the testing budget.

## Goals

Task `T-7852` has no goal head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L704).
goals: none further away

CHECK: PASS WITH FIXES
