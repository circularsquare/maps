VERDICT: simplest
Replacing the `candidates` key (`n<node>` / `p<piece>:<bucket>`) in [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L611-L617) with a [ShapeGrid](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/shapeGrid.ts#L4-L46) over each live end's `points` makes `near` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L641)) the single join rule and deletes the `ends` parameter across `ribbonSlots`, `context`, and all callers. Both the cross-piece folded crossover miss (notes/T-7295-diagnosis2.md) and interior bucket-edge splits disappear together with no second join mechanism.

2. edit time ok
`lineSlots` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L584)) still runs only for lines in `redo` (`ribbonSlots.ts:170-173`). Building one `ShapeGrid` per redone line over its `2 * n` stroke ends and querying each end's box grown by `JOINT_M * maxK` is linear in the line's strokes, with no whole-world scan, skipped cache, or per-preview work.

3. derived state: none
Joints remain computed on demand inside `lineSlots` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L640-L654)) from the line's `SlotStroke` list; no stored state is added.

4. visible: as asked
Fixes the Line 1 sideways step and red I5 banner on Warsaw (and any other cross-key within-0.5 m join) with no new UI or player text.

4b. limits: ok
No fixed speed or memory threshold in stop rules; no penalty, rule, or test limit removed; 0 rows added or rewritten in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L179) (only two prose sentences in [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L329-L330) and [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L357-L358) are updated).

5. gaps: two minor implementation notes (not blockers)
- Verified every caller of `ribbonSlots` by search: [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1244) and all 10 calls in [ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts#L82-L1228) match the plan's readers table, and `ends` has no other read in `ribbonSlots.ts`.
- Minor 1: deleting `ends` leaves `type BandEdge` unused in [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L8); drop that import too.
- Minor 2: Step 1 says to add ends to `ShapeGrid` "while building `points` and `origins`" using the largest `kAtY` among the line's points — `points` (and `maxK`, defaulting to `1` if no live strokes) must finish before constructing `ShapeGrid` and inserting the ends.
- Done command, fixture (modeled on [ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts#L1212-L1236) with Warsaw pieces 449/791), and budget row ("App logic") are complete; no new off-by-default option or edit pricing step.

6. goals: none further away
T-7295 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L793-L795)) has no goal tag in its head line; it advances L2 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L29)) and moves no goal further away (no new refusal, rollback, or perf regression).

CHECK: PASS
