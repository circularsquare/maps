VERDICT: simplest
- Rejects the task's suggested per-cell max-reach table (which would add derived state to `CellIndex` / `PatchedIndex` across edits and still fail to skip the Woodside 2,048-unit cell containing the 73 px line) in favour of ~20 lines in [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L107-L238): dropping out-of-reach segment boxes in `segsNear` before sorting, and gating the per-segment width/ease work in `topSeg` on `start || finish || d0 || d1` (unused anywhere after [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L224-L225)).
- Replaces no system and keeps no old model beside a new one; the old band branch of `topSeg` is already slated for deletion in T-7302 ([T-7425.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7425.md#L45-L46)).

2. edit time ok
- Touches only pointer picking (`segsNear`, `topSeg`), leaving `carryGrids` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L88-L103)) and all edit/preview paths untouched.

3. derived state: none
- The box filter reads `seg` directly on each search; `lastNear` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L80)) is existing state with the same `(count, lx, ly, reach)` key.

4. visible: as asked
- No visual, UI, text, or changelog change; picking answers remain identical (the `segsNear` box test uses `reachMax`, which conservatively bounds `topSeg`'s moved box + `om` + `rails` once the missing `!lane` rail allowance at [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L198) is fixed).

5. limits: ok
- Stop rules compare answers and `accept` counts against master in the same run ([T-7450-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7450-plan.md#L91-L93)); timing compares before, after, and no-reach in the same run with no fixed-speed stop rule. No penalty, rule, test limit, or refusal is removed or loosened; 0 track rule rows changed.

6. gaps: none
- All readers and line numbers in section 3 match master (`segsNear` only at [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L200); `topSeg` across [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts), [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L239-L339), [blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L221), [busLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busLayer.ts#L1157-L1167), [crossoverPick.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/crossoverPick.test.ts#L131), and [station-geometry.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/station-geometry.mjs#L210-L213)).
- Commands (`npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`) are allowed per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L208) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L290-L302). Note: `pick.ts` is also scanned by [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L982-L1013) for `// view:` tags, which the plan already instructs keeping.
- Referenced scratch scripts (`artifacts/trainworld/scratch/t7425/pick.js`, `reach.js`) exist, the fixture (`crossoverPick.test.ts`) and 2-run stop instruction are present, and the 1-game-run plan fits the app-logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186)).

goal L3 still untrue: the new drawing stays off behind `?places=1`, Traffic still uses old bands, and remaining layout fixes are open; held by T-7302, T-7461, T-7433, T-7437, T-7453, T-7451
goals: none further away

CHECK: PASS
