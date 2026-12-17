VERDICT: simplest
One helper (`ruleHolds`) owns which shapes a pair-rule change reaches in [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L984-L993), shared by `holds` and the `ribbon.changed` export, deleting the coarser `lows` line-id copy ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L1220-L1222)) and returning `changed: null` on pool reset ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L943-L948), [:1238](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L1238)). Keeping the tree's `sameRails`/`putRails` value-identity fix ([railPolylines.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6807/trainworld/app/src/workers/railPolylines.ts#L39-L43), [clockMain.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6807/trainworld/app/src/workers/clockMain.ts#L433-L440)) matches the same invariant one stage earlier.

2. edit time ok
Replaces the `on.keys()` scan in `lows` ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L1222)) with a single pass over kept `ribPool.byEdge` slots only when `relChanged.size > 0`, memoised per shape. No scan inside a loop over stops, pairs or lines; no cache skipped; no whole-save work per edit.

3. derived state: none
Reads the existing `shPool.relOff`/`shPool.relFlat` ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L270-L287)) and `ribPool.byEdge`/`ribPool.shape` ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L313-L321)) already maintained by `bands`; no new persisted state to sync.

4. visible: as asked
Dropping an end stop shows up faster on big saves with identical drawn output (`?patch=check` compares equal to a whole pass).

4b. limits: ok
The closing bench stop rule ([T-6807-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6807-plan.md#L130-L132)) compares against master in the same session with no fixed speed or memory threshold, and no penalty, rule or test limit is removed.

5. gaps: Step 1 probe/stop rule does not measure the fix's own set, and Done omits running `ribbonSlots.test.ts`
- **Step 1 probe & stop rule ([T-6807-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6807-plan.md#L53-L60))**: the probe counts `(b)` edges `lows` adds beyond `record`'s 12 and stops *only* if `(b) === 0`. It never counts **(b2) edges the proposed helper pass (`ribPool.byEdge` shapes whose `relFlat` hits `relChanged`) would add**, nor `ribbonSlots`' `dirty.size` (before/after `moved`) and `near.size` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L117-L155)). If a pair rule with line 1 *flipped* rather than *went*, `(b)` will be large while `(b2)` is also large, so Step 2 would save little (same failure mode as rewrites 3 and 4). Fix: log `(b2)`, `dirty.size` and `near.size` in Step 1, and stop if `(b) - (b2)` is small, not only if `(b) === 0`.
- **Done command ([T-6807-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6807-plan.md#L124-L127))**: adds a unit test section in [ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts#L8) but omits `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` from the Done command.
- **Readers / rest**: grep confirms all listed readers of `lows`, `relChanged`, `shPool.relOff`/`relFlat`, `ribPool.byEdge`, `bandWork` and `railMerc` (minor: [ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts#L1012) also reads `next.changed`, unaffected). No new off-by-default option; no pricing/charging step touched.

6. goal P2 still untrue: even if `ribbonSlots` drops from 331 ms, NYC still has the shared middle-drop gap (246 vs 143 ms built in [T-6807-bench.md](file:///C:/Users/anita/projects/maps/.tw-trees/t6807/trainworld/notes/T-6807-bench.md#L13)) plus other edits and saves; held by T-6807 (if restated), T-6806, and T-6345's remaining edit-speed tasks.
goals: none further away

CHECK: PASS WITH FIXES
