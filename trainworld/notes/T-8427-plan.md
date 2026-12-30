# T-8427 plan: old pointer shortcut and second arrow sampler go

**Call made mid-build, 12-30 11:59 (orchestrator, to t8427):** Right to stop. The spacing change is approved, and wanted: a ghost's arrows then sit where the built track's will, instead of jumping when it is constructed. Same for a direction edit's single arrow. So the rule is 'preview and built arrows come from one sampler', and the pictures to compare are built track (must be the same as before) and one 800 m ghost beside its built track (must now match each other). t3094-oneway.mjs is gone: use the unit tests named in the plan. Everything else as planned; docs only if one names the spacing.

Check every caller yourself with `git grep` before deleting; a real caller means stop and report. Nothing a player could see changes. No strings, no changelog, no new test. Update a doc line that names what goes. A one way ghost of 450 to 600 m may keep the real network's spacing (one arrow, not two): that is wanted. Proof: typecheck, app tests, gates, and one game run: hover and click a station zoomed in, zoomed out to dots, on the globe and flat; the one way ghost beside the laid track.

## The finds (Neon, 12-30; line numbers of that morning)

### 1. Remove `stationReachNow` / `stationReachStep` / `stationReachPx` (superseded by `StationIndex.queryPoint`)

- **What goes:** The old flat-camera per-station bounding-radius pre-filter (`stationReachNow`, `stationReachStep`, `stationReachWhole`, `stationReachAt`, `StationReach`, `reachWork`, `NetworkRenderer.reachOf`, and `stationReachPx`), including the `setNetwork` incremental-patching hook and `stationAt` pre-check. This was built when `stationAt()` scanned all stations linearly (T-724, T-1020, T-4314), before `StationIndex.queryPoint()` (stationCull.ts) added a Hilbert-sorted hierarchical AABB tree with the same flat-camera affine test.
- **Callers found (`git grep`):**
  - `stationReachNow`: only rendererSelect.ts:131 (defined at rendererSelect.ts:163).
  - `stationReachStep` / `StationReach`: rendererSelect.ts:165, renderer.ts:55, renderer.ts:57, renderer.ts:214, renderer.ts:870. No callers outside `renderer.ts` and `rendererSelect.ts` (nothing in `checks/` or tests).
  - `reachWork`: exported from rendererSelect.ts:297 and re-exported from renderer.ts:57; zero external readers.
  - `stationReachPx`: only rendererSelect.ts:133 (defined at stationGeometry.ts:674).
  - `TASKS.md` and open `notes/T-*-plan.md`: zero matches.
- **Files and lines:**
  - rendererSelect.ts:131-133, rendererSelect.ts:142-147, rendererSelect.ts:160-166, rendererSelect.ts:294-381 (plus unused imports on lines 4, 6-7, 13)
  - renderer.ts:55, renderer.ts:57, renderer.ts:214, renderer.ts:868-872
  - stationGeometry.ts:671-677
- **Lines saved:** ~120 lines removed, 0 lines added.
- **What replaces it:** Nothing. `rnd.stationIndex.queryPoint(...)` at rendererSelect.ts:138 already culls stations in O(log N + K) on both flat and globe cameras; globe cameras already ran `stationHit` directly on `queryPoint`'s candidates with `reach = null`.
- **Risk:** Very low. `stationHit` is exact, so removing a conservative pre-check cannot change which station is picked. On a flat camera, `stationHit` runs on the remaining stations in the hit 16-station Hilbert chunk (typically < 16 stations), while every `setNetwork` edit drops the `stationReachStep` work and `Float32Array(stationCount)` allocation.
- **How to prove nothing changed:** Typecheck, run `checks/smoke.mjs`, and verify station hover/click picking on the typical and big saves (zoomed in to boxes and zoomed out to dots, both flat and globe views) plus `stationWidth.test.ts` and `pointerWork.test.ts`.

---

### 2. Unify `oneWayTrackChevrons` and `oneWayTrackRuns` onto `sampleOneWayTracks`

- **What goes:** Two older stroke-based one-way chevron samplers (`oneWayTrackChevrons`, `oneWayTrackRuns`, `OneWayEdge`, `edgeLength`, `edgeMarkAt`, and the tuple-array `stopGrid` wrapper) that duplicate `sampleOneWayTracks` (oneWayMarks.ts:127-160) and `stopGridFlat` (oneWayMarks.ts:680-709).
- **Callers found (`git grep`):**
  - `oneWayTrackChevrons`: only trackStrokes.ts:698 (`ghostChevrons`) and oneWayMarks.test.ts:146.
  - `oneWayTrackRuns` / `OneWayEdge`: only lineAhead.ts:181 (`aheadChevrons`) and oneWayMarks.test.ts:148.
  - `edgeLength`, `edgeMarkAt`, `stopGrid`: private to `oneWayMarks.ts`, called only by `oneWayTrackChevrons` and `oneWayTrackRuns`.
  - `TASKS.md` and open `notes/T-*-plan.md`: zero matches.
- **Files and lines:**
  - oneWayMarks.ts:320-389 (`oneWayTrackChevrons`, `OneWayEdge`, `oneWayTrackRuns`, `edgeLength`, `edgeMarkAt`)
  - oneWayMarks.ts:711-715 (`stopGrid`)
  - Callers updated: lineAhead.ts:172-182, trackStrokes.ts:694-700, oneWayMarks.test.ts:145-149.
- **Lines saved:** ~74 lines removed in `oneWayMarks.ts`, ~8 lines added for polyline extraction in `ghostChevrons` (`aheadChevrons` already has `n.edgePts.get(e)` and flat coords for `stopGridFlat`, so it shrinks by ~2 lines); net **~68 lines** saved.
- **What replaces it:** Both callers construct `OneWayTrack` records and call `sampleOneWayTracks` + `assignPeerClearance`:
  - `aheadChevrons` (lineAhead.ts:172-182) reads the polyline directly from `n.edgePts.get(e)` (with `bpCode` from `T.flags[list[0]]`) and passes flat station/junction coordinates to `stopGridFlat`.
  - `ghostChevrons` (trackStrokes.ts:694-700) turns contiguous runs of `s.seg` into `pts` (x, y, 0) polylines and passes them to `sampleOneWayTracks` with an empty `StopGrid` (`sepM: 1e9, bpCode: 1, edgeId: -1, set: false, speed: 0`).
- **Risk:** Low. One minor difference to watch: on a placement ghost between 450 m and 600 m, `oneWayTrackChevrons` stepped every `300 m` from `150 m` (emitting 2 chevrons), whereas `sampleOneWayTracks` uses `Math.max(1, Math.floor(Lm / 300))` (matching the real network's exact spacing). Both emit at least 1 chevron and look the same once placed.
- **How to prove nothing changed:** Typecheck, run `npm run test:ts --prefix trainworld/app src/map/oneWayMarks.test.ts`, and run `checks/t3094-oneway.mjs` plus a visual check of a one-way track ghost and an immediate one-way toggle (`aheadChevrons`).

## Production files

- `trainworld/app/src/map/lineAhead.ts`
- `trainworld/app/src/map/oneWayMarks.test.ts`
- `trainworld/app/src/map/oneWayMarks.ts`
- `trainworld/app/src/map/pointerWork.test.ts`
- `trainworld/app/src/map/renderer.ts`
- `trainworld/app/src/map/rendererSelect.ts`
- `trainworld/app/src/map/stationCull.ts`
- `trainworld/app/src/map/stationGeometry.ts`
- `trainworld/app/src/map/stationWidth.test.ts`
- `trainworld/app/src/map/trackStrokes.ts`
