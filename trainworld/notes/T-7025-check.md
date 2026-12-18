VERDICT: simplest
- L1 (extrapolate per-end values over round-cap overhangs in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L488-L518)), L2 (store each rail's lateral offset once in `LINE_PT_STRIDE` from `Rail::off_at` in [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L155-L183) and apply `lineSpreadPx` in `STROKE_VS`), and L3 (constant plain-double middle width in `STROKE_VS`/`STROKE_FS`) are each the simplest model that fixes their respective fault without per-zoom walks or post-edit repair.

2. edit time ok
- L1 and L3 are render-only (`STROKE_VS`/`STROKE_FS`). L2 appends one `f64` per line point (`self.off_at(s)`, already evaluated inside `Rail::point` at [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L173-L183)) with no extra scan, cache, or loop.

3. derived state: none
- L1 and L3 add no state. L2 sends the rail's offset with its points on every read from `polylines.rs` through `railPolylines.ts` into `Strokes.lane`.

4. visible: L2 also pulls a lone line on one track of a double up to half a line width toward the pair's middle at z15-16.5, and L3 fills the extra island gap on high-speed doubles with pale instead of white at far/mid zoom (both flagged in the plan's "Not asked for").

4b. limits: ok
- No fixed speed or memory stop rules; no penalties, rules, or test limits removed.
- Rewritten R38 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L175) is 26 words (<= 30 `MAX_WORDS` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8)).

5. gaps: L2's Readers table and Files list miss 10 files/sites that hardcode `Strokes.lane` as 2 bytes per segment (widening `lane` to 4 bytes without updating them will silently corrupt GPU/CPU buffers, picking, and join checks):
- [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L187) (`finish`), [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L207) (`pack` allocates `2 * n`), [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L221-L230) (`take(this.lane, n * 2)`).
- [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L214) (`sub(lane, 2)` and fallback `count * 2`), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L259-L260) (`KINDS`/`BYTES` hardcoded to `2`), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L398) (`new Uint8Array(n * 2).fill(LANE_ONE)`).
- [strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L104) (`cap * 2`), [strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L143-L149) (`start * 2`, `n * 2`, `total * 2`).
- [strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L240) (`m * 2`), [strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L260-L261) (`i * 2`, `last * 2 + 1`), [strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L306) (`a * 2`).
- [lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L83-L249) (lines 83, 96, 157, 219, 249 copy/write `lane` at stride 2; also [lineAhead.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.test.ts#L31)).
- [drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L41) (`s.lane?.[2 * seg + side]`).
- [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L200-L201) (`lane[2 * i]`, `lane[2 * i + 1]`; also [crossoverPick.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/crossoverPick.test.ts#L30)).
- [protocolState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L493) (`DrawnLineRow` needs `off`), [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L429) (`LanePoints` if `off` flows through it), and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L89) (`a_lane` becomes 4-wide).
- Zero-offset byte default: if signed offset encodes 0 m as `128`, every `.fill(LANE_ONE)` or zero-initialized `lane` buffer in the sites above must write `128` for bytes 2-3 (not `0` or `LANE_ONE`).
- Done command for L2 should also run `src/map/lineAhead.test.ts` and `src/map/crossoverPick.test.ts`. Memory note in L2 says "2 bytes more per line segment", actually 2 bytes more per all segments (track and line). L1 and L3 have no reader/test gaps.

6. goal L3 further away: L2 shifts a lone line on one track of a double up to half a line width toward the pair's middle at z15-16.5 even when no other line overlaps it (and rewrites R38 to codify it); the plan rightly flags this as needing Anita's call before L2, so L2 fails the goal gate until she answers that ask. L1 and L3 make no goals further away (L1, L2, L4, Track 1-9, Perf 1-3, Demand 1-5 untouched or kept). Task head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L735-L738) names no goal id.

CHECK: FAIL (L1 and L3 are clean; L2 is blocked on Anita's Goal L3 ask and on updating the 10 missed `Strokes.lane` stride-2 readers listed in #5)
