VERDICT: simplest

1. One pure module (`map/areaPoints.ts`) caching local handle positions keyed on `drawnKey(w, net)` (and `pick` for movable handles) is the simplest model that avoids recomputing `nodeHandleLocal` every frame without polluting `WorldView` or `NetworkBuffers` with view/pick-dependent state. No old runtime path is kept beside it (`?patch=check` calls `nodeHandleLocal` directly as a DEV check).
   rule: Dragging a selection box picks every visible track piece whose two handles lie inside it and every visible station inside it, and each picked movable point shows a handle square at its drawn track; exceptions: none.

2. edit time risk: `pickPoints` keyed on the `pick` object will rebuild on every box-drag frame at `zoom >= MARKS_ZOOM` (9, [dragHandles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/dragHandles.ts#L16)).
   - In [blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L330-L338), `startBox` sets `bpPicked.value = unionPicked(base, this.within(rect))` on every `preview` frame, which always allocates a new `BpPicked` object ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L136-L143)) and synchronously fires the `effect` calling `this.place()` ([blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L122-L130)).
   - In master, `place()` stops at `MAX_SQUARES` (400, [blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L75), [L141](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L141)) and skips `nodeHandleLocal` for off-screen nodes ([blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L227-L228)). An eager `pickPoints(w, net, nodes, byNode)` over all picked nodes would compute `nodeHandleLocal` for every picked node on every box-drag frame at zoom >= 9—potentially worse than master on a large drag, and failing the plan's own "0 calls of `nodeHandleLocal` per box frame after the first".
   - Fix before launch: make `pickPoints` lazy per node (computed on first on-screen lookup, keeping the `MAX_SQUARES` and `onScreen` bounds) and either avoid replacing `bpPicked` when `within` returns the same pick or reuse cached node entries across box-drag frames when a node's incident picked edges are unchanged.

3. derived state: two caches of local handle coordinates in `map/areaPoints.ts` (box points for `within`, pick base+handle points for `handle`), refreshed whenever `drawnKey(w, net)` changes (`w`, `renderer.net`, `shownNet`, `patchedNet`, `hidden.v`, `anchor().version`), plus `pick` for `pickPoints`, and dropped on box `finish`/`cancel`/tool switch.
   - Both call the existing `nodeHandleLocal` and `plannedNodeLocal` ([movePlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L93-L163)); recomputing per frame is the 24 ms/frame bottleneck, and storing on `WorldView` or `NetworkBuffers` is not simpler because handles depend on `w`, `net`, `shownNet`/`patchedNet`, `anchor().version`, and (for `handle`) `movableOf.byNode`.
   - Invalidation check: `world` and `renderer.net` are replaced as new objects on edits/loads ([world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L3-L4), [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L736)), `clickNet` returns a new `view` object on pending patches ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L179)), `hidden.v` bumps on every `hidden.blueprints`/`levels`/`modes` change ([visibility.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/visibility.ts#L52-L69)), and `onlyOneKind` + `stationHidden` remain live each frame. Neither cache touches pricing or charging.

4. visible: as asked (no player-visible change).

5. limits: ok (stop rule uses `nodeHandleLocal` call counts against master, not fixed ms/MB; no rules, refusals, penalties, or test limits removed or loosened).

6. gaps: four small fixes needed in [T-8364-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8364-plan.md):
   - **Command path**: line 60 writes `node trainworld/checks/ts-test.mjs <tree>/trainworld/app/src/map/areaPoints.test.ts`; workers run from the tree root, so drop `<tree>/` (or use `npm run test:ts --prefix trainworld/app src/map/areaPoints.test.ts`, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210)). `npm run check --prefix trainworld/app` is allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L850)).
   - **Tool-switch drop**: switching away from `"blueprint"` calls `blueprintBox.cancel()` ([blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L113-L118)), not `box.cancel()`; state that `BlueprintBox.cancel()` also drops the box's points.
   - **Precision under `?patch=check`**: store cached local coordinates in `Float64Array` (not `Float32Array`) so `toScreen` matches `nodeHandleLocal`'s float64 output bit-for-bit under `sameBuilt(..., 0)` ([worldDiff.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldDiff.ts#L382-L384)).
   - **Test doc citation & Done-when replay**: name the docs heading `areaPoints.test.ts`'s comment will cite (`docs/ui-building.md "The Select tool"`, [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L962)), and state the budget row (`App logic`: typecheck + 1 game run, no benchmarks) and how the single big-save replay counts `nodeHandleLocal` calls (with any temporary probe removed before reporting).

## Goals

- No goal id in T-8364's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L502)).
- goals: none further away.

CHECK: PASS WITH FIXES
