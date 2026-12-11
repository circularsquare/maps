VERDICT: simplest
Single-function fix in [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L396-L410) (`bundleStartSlots` `walk`): tightening the hop test from `e.tracks === nTracks` ([trackSnap.ts:400](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L400)) to requiring `otherMulti.length === 1 && otherMulti[0].tracks === nTracks` stops the walk at a quad-to-two-doubles split while preserving plain-joint and crossover-node chaining (matching R13 in [track-rules.md:85](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L85) and `auto_rank` in [conns.rs:193-212](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L193-L212)). Dropping the filter would regress T-5201; shipping stored pairs from sim to app adds a buffer/stride for one hover filter before T-5489 retires the walk.

2. edit time ok
`bundleStartSlots` ([trackSnap.ts:378-414](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L378-L414)) already reads the cached `edgesAt` map ([trackSnap.ts:493-505](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L493-L505)) and is capped at 8 hops per direction ([trackSnap.ts:398](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L398)). Checking `e.tracks >= 2` on the same node-edge list adds no scan, skips no cache, and touches no sim or save work.

3. derived state: none
`bundleStartSlots` builds a local `Map` per call ([trackSnap.ts:394](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L394)) with no new persisted or cached state.

4. visible: as asked
Matches [TASKS.md:616-618](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L616-L618): hovering either track of the sibling double shows its own snap/refusal result and lets the valid outer join be laid in one stroke, with no new UI or player text. The unrelated second sentence ("making a single track one-way changed which track a line used") is explicitly deferred to an `Ask Anita:`.

4b. limits: ok
No fixed speed or memory numbers in stop rules (the master-first stop rule checks `reads.snapAt` and `reads.drawing().preview.ok` on the same tree before editing); no penalty, rule, or test limit is removed.

5. gaps: none
- **Readers:** Every caller found by search matches [T-6068-plan.md:53-60](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6068-plan.md#L53-L60): `bundleStartSlots` at [trackSnap.ts:98](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L98), [:698](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L698); `onStartTrack` at [trackSnap.ts:103](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L103), [:185](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L185), [:719](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L719); `slotTargetsAt` at [trackSnap.ts:57](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L57), [:299](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L299), and [toolMarks.ts:120](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L120).
- **Done command & fixture:** `reads.snapAt` ([reads.mjs:483](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L483)) and `reads.drawing().preview.ok` ([reads.mjs:522-525](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L522-L525)) exist as cited; budget matches "App logic" (`play.mjs` run + `npm run check --prefix trainworld/app` + `gates.mjs --change fix`); no existing tests or callers break, and no edit pricing/charging step is added.

CHECK: PASS
