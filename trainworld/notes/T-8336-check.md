All five items from the previous plan check are in [T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L64-L71) (deleting `doubleEnds`/`tk.doubleIndex`, avoiding private `pickedNodes`, including both `movePlan.nodes` and `movePlan.anchors` plus guarding missing `net`, noting one file per `npm run test:ts` call, and citing `"Drawing and picking"`). No simpler model is left, though the `dragNodes()` substitution in line 68 introduces one hidden `w.edges` scan that needs a small fix.

1. 
VERDICT: simplest
   - Deleting `edgeById`/`edgeById_` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L399-L406), [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L454)), `doubleEnds`/`doubleIndex` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L544-L560), [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L458)), and the per-move `offEdges` Set ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L183)) leaves only the existing spatial indexes (`nodesNear`/`edgesNear`), `edgeOf`, and `edgesAt`.
   - `rule: handles and track snapping check only the points and track near the pointer (plus selected and pending-move handles), picking the same target as a full scan; exceptions: none`

2. `edit time ok`
   - Removes two per-edit full passes over `w.edges` (`edgeById`, `doubleEnds`) and keeps `edgesAt` and `handleEdges` at one pass per edit ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L499-L511), [movePlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L103-L117)); `nodesNear`/`edgesNear` carry incrementally across edits ([snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L68-L85), [snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L260-L283)).

3. `derived state: none`
   - Adds no new cache or table; removes three (`edgeById_`, `doubleIndex`, `offEdges`) and reuses `handleRule`, `nodesNear`, `edgesNear`, `edgeOf`, and `edgesAt`.

4. `visible: as asked`
   - No player-visible changes; tie-breaking and hit results stay identical.

5. `limits: ok`
   - No fixed speed/memory stop rule, no loosened refusal or test limit, and no track-rule row changes.

6. `gaps: dragNodes() scans all w.edges on Select-tool pointer moves when blueprint track is clicked; Commands still groups three test files in one npm run test:ts call; guard test must not count O(log N) binary-search reads in edgeOf as full scans.`
   - **Fix 1 (required):** Line 68 tells [nodeDrag.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/nodeDrag.ts#L100-L124) to call `dragNodes(bpPicked.peek())` on every `hit()`, but clicking blueprint track sets `bpPicked` with `edges` and no `nodes` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L797)), and `dragNodes` walks all of `w.edges` ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L46-L55)). Fix `dragNodes` in [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L50-L53) to look up `p.edges` via `edgeOf(w, id)` (already imported on line 16) and skip `dragNodes` when `p.built` is true (matching [dragHandles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/dragHandles.ts#L33)); add a picked-blueprint-edge case to `pointerWork.test.ts` to guard it.
   - **Fix 2 (minor):** Split [T-8336-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8336-plan.md#L88) into three separate `npm run test:ts --prefix trainworld/app src/map/<file>.test.ts` commands so it matches line 70 and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210).
   - **Fix 3 (note for worker):** `edgeOf(w, id)` does binary search (`O(log N)` indexed reads in [worldDiff.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldDiff.ts#L143-L145)), so `pointerWork.test.ts`'s fake `edges` should count iterations (`Symbol.iterator`/`find`/`filter`/`forEach`/`map`) rather than raw `edges[mid]` reads, or allow `O(log N)` indexed reads. Also, `danglingEndSnap` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L299-L350)) can drop the `offEdges` parameter altogether and call `edgeOff(e)` directly since `edgeOff` is already imported in `trackSnap.ts`.
   - Verified all callers of `edgeById` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts), [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L25), [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L30), [xoDrop.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/xoDrop.ts#L9)), `doubleEnds` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L119) only), and the heading `"Drawing and picking"` ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L321)).

## Goals

- No goal tag on T-8336 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L430-L432).
- `goals: none further away` (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); no refusal, rollback, or behaviour change).

CHECK: PASS WITH FIXES
