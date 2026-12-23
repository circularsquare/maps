VERDICT: simplest

1. Filtering out-of-reach segments by their existing endpoints inside `segsNear`'s `grid.near` callback ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L119-L126)) stores nothing, keeps no old model beside a new one, and avoids the per-cell table the task suggested (which would not skip Woodside's cell anyway because the 73 px line sits in it).
rule: Hovering or clicking finds the same line under the pointer as before, only checking segments whose track is within the search's reach; exceptions: none.

2. edit time ok
- `segsNear` is private to [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L107) and only called by `topSeg` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L200)) on pointer hover/click. `carryGrids` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L88-L103)) and `CellLevels` ([cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L275)) are untouched.

3. derived state: none
- The filter reads the segment endpoints already in `seg` (`Float32Array`) and adds no table, cache, or copy; existing `lastNear` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L80)) simply caches the smaller filtered list.

4. visible: as asked
- No UI, text, or behavior change; every hover and click returns the same segment as before.

5. limits: ok
- All stop rules in [T-7450-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7450-plan.md#L91-L96) compare candidate counts against before and against `placeReach = 0` (10x Line, 5x Traffic, <= 2x of `placeReach = 0`), not fixed millisecond or memory figures. No penalty, rule, refusal, or test limit is removed or loosened, and no track rule row is added or changed.

6. gaps: one minor fix in Section 5's measurement plan
- **Readers/owners:** `segsNear` is private to [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L107) with one caller (`topSeg` at [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L200)). Keeping the filter out of `CellIndex.near` leaves [snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L27) and [cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L126) untouched.
- **Master claims & allowlist:** Verified `CELL_SIDES` and `CellLevels.for` ([cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L4), [cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L353)), the 4 hover callers ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L537), [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L805), [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L184), [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L240)), `placeReach` taking both views ([linePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/linePlace.ts#L69-L80)), `cellIndex.test.ts`'s `tick()` wait ([cellIndex.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.test.ts#L40)), and [pick.js](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7425/pick.js). All three commands (`npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`) and `node trainworld/checks/play.mjs` match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L298-L303), and [package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L14-L15) defines `check` and `test:ts`.
- **Fix needed in Section 5 ([T-7450-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7450-plan.md#L85-L89)):** It specifies "One game run" while also asking for three `topSeg` columns ("before the change, after it, and before it with `placeReach` set to 0"). One post-edit run of `topSeg` cannot measure the pre-edit `segsNear`; clarify that the worker runs the probe once before editing `pick.ts` (for the two "before" columns) and once after (or reloads after editing in the same session). Note also that `.tw-trees/t7433` does not currently contain `trainworld/app/src/map/pick.ts`, though the plan already states it lands after T-7433 ([T-7450-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7450-plan.md#L68)).
- **Other items:** No Rust track test is added (`track-rules.mjs` checks Rust tests only), no existing standing game check is run, no new off-by-default setting is added, and no post-edit pricing step is touched.

## Goals

goal L3 still untrue: the new line drawing is still behind `?places=1` and has remaining layout, Traffic, and incremental-edit work; held by T-7302 (and T-7399, T-7433, T-7451, T-7453, T-7527, T-7529 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L505-L548)).
goals: none further away

CHECK: PASS WITH FIXES
