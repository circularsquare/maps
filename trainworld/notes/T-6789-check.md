VERDICT: simplest
- Extending `joinLineAxes` ([networkLines.ts:542-566](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L542-L566)) to include `LINE_PAIR` ends as fixed axes makes it the single writer for every stroke joint in one function and one file, without moving pair rails off their tracks (R38) or duplicating work in Rust/WASM.

2. edit time ok
- `joinLineAxes` runs only inside `rowStrokes` ([networkLines.ts:1150](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1150)) behind the existing per-line rebuild gate ([networkLines.ts:1214](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1214)), linear in the line's rows; removing the `LINE_PAIR` skip adds constant work per pair joint with no world scan, skipped cache, or per-preview work.

3. derived state: none
- The reconciled axis is written directly into the line's transient `LineStrokes.band` buffer (`AXES` slots, [bandConstants.ts:95-97](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L95-L97)) rebuilt with its strokes; no new cached or saved field is added.

4. visible: as asked
- Eliminates the 1-2 px band notch where a line passes between a double-track pair stroke and single track; tracks, trains, and player text are unchanged.

4b. limits: ok
- No stop rule uses a fixed speed or memory number; step 0 and Done compare against master's run in the same session, and the 1 px figure in step 0 is the existing I5 check threshold ([drawnJoins.ts:74](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L74)), which is not removed or loosened.

5. gaps: none
- **Readers:** verified by `git grep` across `trainworld/app/src/` and `trainworld/sim/`; every production writer and reader of `AXES`/`acrossAt`/`writeAcross`/`copyAcross`/`joinBand`/`sameBands` and `LINE_PAIR` matches the plan's list ([networkLines.ts:548,565,613,1081,1150](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L548), [trackStrokes.ts:131-132](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L131-L132), [rendererShaders.ts:504](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L504), [pick.ts:206,216](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L206), [drawnJoins.ts:31,47](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L31), [trafficBands.ts:159](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trafficBands.ts#L159), [strokeLod.ts:235](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L235), [networkEval.ts:116](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L116); train drawing uses `terminalBays`'s separate `acrossAt` at [networkEval.ts:321](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L321) and [rendererShaders.ts:1480,1583](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1480)).
- **Callers/tests/fixtures/done:** `joinLineAxes` is module-private in `networkLines.ts`; `t4170-one-path.mjs` and the NA stress save (`artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save`) exist; no new off-by-default setting and no edit-pricing path touched.

6. goal L2 still untrue: boblovespi's save is not verified here (and any non-pair gaps left on NA stay open); held by T-6593 ([TASKS.md:673](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L673))
goals: none further away
- L2 becomes more true; L3 shifts a single's end by under 1% of its band offset (≤ 6°); L4 is unaffected since trains do not read `Strokes.band` axes; no new refusal, rollback, or rule change.

CHECK: PASS
