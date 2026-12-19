VERDICT: simplest
Reusing `end_walk` (extracted from [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L938-L1016)) and packing walks into `lineTail`'s per-line slots deletes all three app-side overhang guesses (`rowTails`/`continuingEdge`, `lineAtX`, and `wayAt` extrapolation) with one owner per responsibility and avoids touching `lineTable`'s ~15 readers.

2. edit time ok
`line_run_rows` ([runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L162-L259)) runs only for touched lines (up to 6 short platform walks via `platform_walk_from`, which step (b) already runs); `lineWayWorld` caches per `RunRows` in a `WeakMap` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1016-L1038)); `rowTails` is deleted from `buildLines` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1487-L1491)).

3. derived state: none
Walks are computed on demand in `line_run_rows` and travel with `RunRows`, dropped automatically with `wayWorldCache` (`WeakMap`) when `runRows` is replaced; `applyLinePatch` ([clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L101)) clears run 1's walks alongside `alt`.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L693-L695) (stopped trains lie along their platform's track from front to back, including partner platforms; clicks/following match drawn positions; balloon stub stroke is left untouched and flagged under "Not asked for").

4b. limits: ok
Stop rule compares against existing Rust tests with no fixed speed or memory number; no penalty, rule, or test limit is removed (`t4075-on-track.mjs` tightens `past` to a 0.5 m must-pass); 0 track-rule rows added or rewritten (only R37's Code cell in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L174) gains `end_walk`).

5. gaps: three small fixes needed before launch:
- `RunRows.walks` breaks `npm run check` in [repeatTrack.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/repeatTrack.test.ts#L7) and [clockPatchLines.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts#L136) (and [line 268](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts#L268)): both are in Readers, neither is in Production files; add both to Production files (or make `walks` optional on `RunRows`).
- `u_tail_rows` uniform: [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L446) is in Readers but not Production files, while [rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L405) is in Production files; state explicitly whether `u_tail_rows` keeps its name (then `rendererTrains.ts` needs no edit) or is renamed (then add `renderer.ts` to Production files). Also note `lineTail`'s stale `TAIL_ROW` comment in [networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L308-L310).
- End-0 walk point order: `end_walk` walks outward from the stop (`0` to `-walk`), whereas `wayAt` ([lineTails.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTails.ts#L31-L37)) interpolates monotonically from `s0 = -walk` to `s1 = 0`; note that end-0's sampled points must be reversed before sending so `pts[0]` is at `-walk` and `pts[last]` is at `0`. (Rust `sent()` callers [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L867) and [passloop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/passloop_tests.rs#L423) are covered via `runrows_tests.rs` `sent`.)

6. goal L4 still untrue: v0.4 turning handover steps sideways across between platforms where no crossover exists ([T-6477-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6477-plan-L2.md#L164-L165)); held by nobody. All overhang and partner-platform cases of L4 are true after this plan.
goals: none further away

CHECK: PASS WITH FIXES
