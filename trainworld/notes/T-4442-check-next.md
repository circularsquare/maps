VERDICT: simplest
- Adding `peek_noted_lines` in [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L48-L59) (returning `svc.peek_changed()` from [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L714-L722) or `[u32::MAX]` when `net.repriced()`) and walking it in `movedPaths` ([clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L26-L78)) removes full-line hashing (`line_stamp` in [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L95-L113)) from `mapPatch` without introducing a cross-sim change counter or new state.

2. edit time risk: Change 2 calls `peek_changed_lines()` lazily on `owed && (row.bus || broken !== row.broken || row.backStops?.length)`, which stamps *all* noted lines if reached; `row.bus || broken !== row.broken` should return `NEED_SETTLE` directly without stamping, and any unmoved `backStops` line left in `svc.peek_changed()` while owed would still trigger a full stamp of every noted line.
- `live_stamp` ([touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L210-L212)) always returns `None` for bus/ferry lines (so they are always in `peek_changed_lines`), and a flipped `broken` flag already moves the line; calling `peek_changed_lines()` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L48-L59)) before returning `NEED_SETTLE` hashes every noted line right before `settle()` invalidates `stamps_peeked`.
- If any unmoved line with `row.backStops?.length` is in `svc.peek_changed()` while `owed` is true, calling `peek_changed_lines()` hashes every noted line for that click; the plan's `patchLines` + Asia stop rule will immediately show whether this triggers on Asia.
- Otherwise, `movedPaths` only reads `line_broken`, `line_path`, and `line_run_rows`/`line_back_path` per noted line (a cheap subset of `line_stamp`), and `lines_info()` ([clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L34)) is unchanged from master.

3. derived state: none
- `peek_noted_lines` is a read-only view of `Service::peek_changed`; `movedPaths` keeps at most a per-call local variable; `mapPatch` writes `patchLines`/`patchSettle` into the caller's timing object ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L749-L751)).

4. visible: as asked
- Internal patch speedup and `edit_bench.mjs` timing fields only; no new player text, controls, or rule changes.

4b. limits: ok
- The stop rule ([T-4442-plan-next.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan-next.md#L133-L139)) compares tree against master back-to-back in the same session with no fixed ms or memory ceiling, and no penalty, rule, or test limit is removed.

5. gaps: two small fixes needed in Change 2 and the readers table; done commands, tests, fixture, and pricing check out.
- **Fix 1 (Change 2):** In [clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L55), return `NEED_SETTLE` directly for `owed && (row.bus || broken !== row.broken)` and restrict the lazy `peek_changed_lines()` check to `owed && row.backStops?.length` (matching the plan's own rationale at [T-4442-plan-next.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan-next.md#L45-L49)).
- **Fix 2 (Readers):** `git grep` found one `mapPatch` caller omitted from the plan: [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L580) (`app.mapPatch(cur, [], settle)`), which stays safe because the new 4th `timing` parameter is optional. All other readers (`movedPaths`, `peek_changed_lines`, `stamps_peeked`, `Service::peek_changed`, `kept_now` in [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L184) and [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L291)) match our `git grep`.
- Done commands (`agent_cargo.py wasm`, `npm run check`, `npm run test:ts` verified in [package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L14-L15), `play.mjs` with `?patch=check`, `gates.mjs --change fix`), fixture (`makeFakeApi`/`makeLineRow` in [clockPatchLines.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts#L26-L109)), and `edit_bench.mjs` output ([edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L428), [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L937)) are all sound; no new off-by-default mode or post-edit pricing step.

6. goal P1 still untrue: later clicks on Asia still wait on `previewStation` (41-51 ms), queued settle/demand work (0-152 ms), `apply` (31-46 ms), and `lines_info()` scanning all live lines in `movedPaths`; held by T-4442 (later stages) and T-4451.
goals: none further away
- Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43): track, map drawing, and demand are untouched, and edit latency on big saves improves.

CHECK: PASS WITH FIXES
