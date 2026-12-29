1. simpler exists: delete `doubleEnds` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L542-L558)) and `tk.doubleIndex` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L458)) instead of patching `doubleEnds` in Step 4. `doubleEnds` has only one caller ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L117)), three of its four fields (`ids`, `byNode`, `singles`) have zero readers anywhere, and its `loose` check is just `es.length === 1 && es[0].tracks >= 2 && es[0].a !== es[0].b` (with `fromA = es[0].a === nd.id`) on `atByNode = edgesAt(tk, w)`, which `snap` already computes at [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L71). Removing it eliminates a redundant derived cache and a second full-edge pass after every edit. The rest of the plan (reusing `nodesNear`, `edgesNear`, `edgeOf`) is the simplest model.
   rule: A pointer move only inspects handles and track near the pointer (or the few selected points), picking the same target as before; exceptions: keep fallback to all points when `pointerLocal` is null (no camera yet, or globe drag until T-8335) so handles and snapping still work before a camera frame or on a pitched/globe view.

2. edit time ok
   - No whole-world scan is added inside a loop, no cache/gate is skipped, and no whole-save work is added on edits.
   - `clickWorld()` ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L64) via `patchRows`, [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L283-L309)) and `plannedMap` ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L136-L139)) preserve ascending edge-id order, so `edgeOf` ([worldDiff.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldDiff.ts#L137-L148)) binary-searches in O(log n) without building a map per edit. Removing `edgeById_` (and `doubleIndex` above) cuts two full-edge passes on the first move after each edit.

3. derived state: none
   - The plan removes `tk.edgeById_` and `offEdges` and adds no new caches or derived tables. (Step 4 should also remove `tk.doubleIndex` rather than keep it.)

4. visible: as asked
   - Internal pointer-move work reduction only; no player-visible change.

5. limits: ok
   - No fixed speed or memory numbers (the guard test compares item counts at 20 vs 2,020 pieces). No penalty, refusal, rule, or test limit is removed or loosened, and no track-rule rows are added or rewritten.

6. gaps:
   - **Unexported `pickedNodes()`**: Step 1 ([T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L30)) tells `nodeDrag.ts` to use `pickedNodes()`, but `pickedNodes` is private in [dragHandles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/dragHandles.ts#L31) while Risks ([T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L62)) says to leave `dragHandles.ts` untouched (in the `t8183` stack) and omits it from Production files. Either export `pickedNodes` in `dragHandles.ts` or read `bpPicked.peek()` / `dragNodes()` directly in `nodeDrag.ts`.
   - **Allowlist refuses the `test:ts` command**: [T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L79) passes three `.test.ts` paths to one `npm run test:ts --prefix trainworld/app` command, but `ts_test_form` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210) allows only a single `src/<path>.test.ts` file per invocation. Split into three separate commands.
   - **Invalid docs heading for `pointerWork.test.ts`**: Step 5 ([T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L45)) suggests citing `docs/track-rules.md` or `"Pointer"` in `docs/architecture.md`. [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L172-L204) rejects `docs/track-rules.md` as a comment pointer (line 176), `docs/track-rules.md` is not in Production files, and `docs/architecture.md` has no `"Pointer"` heading. Name an existing heading such as `docs/architecture.md "Drawing and picking"` ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L319)).
   - **Minor details**:
     - `w.movePlan` points in Step 1 ([T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L31)) must include both `w.movePlan.nodes` and `w.movePlan.anchors` ([movePlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L78-L80), [L119-L124](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L119-L124)), and `edgePad(net)` must guard `net` being null ([nodeDrag.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/nodeDrag.ts#L108)).
     - Table line ref [T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L15) cites `nodeDrag.ts:91`; actual line is [nodeDrag.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/nodeDrag.ts#L100).
     - All callers of `edgeById` / `edgeById_` match the plan ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L397), [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L163), [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L412), [xoDrop.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/xoDrop.ts#L64), [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L454)), and the App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)) matches the commands.

## Goals

- No goal id is in T-8336's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L470-L472)).
- goals: none further away

CHECK: PASS WITH FIXES
