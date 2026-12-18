VERDICT: simplest
One CPU/GLSL twin (`lineShiftPx` / `LINE_SHIFT_GLSL` in [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L451-L457)) shared by [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L508-L512), [oneWayMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L467) and [drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L43-L48), replacing `drawnEnd`'s double-counted rail term with the existing `|hA - hB|` half-spacing allowance.

2. edit time ok
`drawnJoinBreaks` runs only in the idle/open invariant sweep ([clockInvariants.ts:44](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L44)), dev/8800 only, never on edits, trials or previews; adding `pairExtra` + `lineSpreadPx`/`lineGrowth` over the 6 `bandViews` is constant work per join.

3. derived state: none
[drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L31-L50) reads the existing stroke buffers (`seg`, `lane`, `band`, `bends`, `flags`) directly; no cached or synced state is added.

4. visible: as asked
Shader output is unchanged; on 8800 the red I5 banner stops listing the 38 false `"drawn gap (banded)"` breaks on her North America save.

4b. limits: ok
Stop rule compares against master's 38 breaks in the same run (no fixed speed/memory numbers); no penalty, rule or test limit is removed; 0 track rule rows added, removed or rewritten.

5. gaps: three small fixes needed before/during build (readers table verified complete against `git grep` for `ribbonPull`/`RIBBON_PULL_GLSL`, `bandShiftAt`, `pairExtra`, `drawnJoinBreaks`, `HALF_GAP_M`; done command, fixture, and no-new-mode/no-pricing checks ok):
- **`track-rules.mjs` will reject new `drawnJoins.test.ts`:** [track-rules.mjs:187-204](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L187-L204) (`unpointedNewTests`) fails on any new `app/src/**/*.test.ts` file unless it is either named in a `Check` column of [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L175) (e.g. R38, which only has 2 files) or starts with a top-of-file comment pointing to a heading in another doc (e.g. `// docs/ui-map.md "<heading>"`). Add one of those (and `docs/track-rules.md` to Production files if editing R38).
- **`lineShiftPx` signature contradiction in the plan:** [T-7029-plan.md:25-27](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7029-plan.md#L25-L27) and [:53](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7029-plan.md#L53) pass an already-pulled `toMidPx`, while [:51](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7029-plan.md#L51) says `LINE_SHIFT_GLSL` calls `ribbonPull` and [:109](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7029-plan.md#L109) tests it over `(bandOn, slot, metres, width, zoom)`. Pick one consistently (calling `ribbonPull(mPx, linePx)` inside `lineShiftPx` also folds `ribbonPull` out of [oneWayMarks.ts:467](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L467) and [rendererShaders.ts:509](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L509)).
- **`drawnEnd` `pairEdge` parity with `STROKE_VS`:** in [rendererShaders.ts:364,372,414,437-440](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L437-L440), `pairEdge` is gated on `shared && !bpLine` (`band.widthLoss > 0` and `(s.flags[seg] & F_BLUEPRINT) === 0`), scales `lineK` by `TRAM_WIDTH` for trams (`(s.flags[seg] & F_TRAM) !== 0`), and uses unscaled `line` (not `drawnJoins.ts:27`'s `width: line * on`, which would square `on` when passed into `lineShiftPx`).

6. goal L2 still untrue: T-7029 fixes only the I5 check (no drawing change); held by T-7025 and T-7027.
goals: none further away

CHECK: PASS WITH FIXES
