VERDICT: simplest
Reusing T-1200's `MoreRows` / `ROWS_FIRST` / `ROWS_MORE` ([StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L141-L156)) in [listParts.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/listParts.tsx) and rendering [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L587-L591)'s existing `getRowList()` removes the duplicate recursive `groupRows` traversal ([LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L766-L793)) instead of adding a repair step or deferral layer.

2. edit time ok
Both tabs already run `scopedLists` and sorting over listed items; `LinesTab` now builds `getRowList()` once per render instead of recursing via `groupRows`, and Preact mounts at most `limit` (80) rows on a scope change. `listWorld` remains gated by `worldDiff` ([listScope.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/listScope.ts#L26-L36)).

3. derived state: none
`useRowLimit` holds only ephemeral UI scroll-batch state (already present in [StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L263)), not state derived from game edits.

4. visible: as asked
Panning across scopes stops hitching on a long Lines list; long Lines lists paginate in 80/160-row batches like Stations, and returning to a deeply scrolled Lines tab caps at row 80 under [Dock.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Dock.tsx#L113-L121) (same as Stations today, noted in plan). No new text or controls.

4b. limits: ok
Step 1 compares mounted rows to `ROWS_FIRST` (80), and the bench stop rule compares >50 ms LoAFs against master in the same run ([T-7019-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7019-plan.md#L117-L122)). No penalty, rule, or test limit removed; 0 track rule rows touched.

5. gaps: two small fixes needed in `useRowLimit` and hook placement (readers table, done command, and fixtures are otherwise complete)
- **Stale-limit bug on A → B → A pan**: if `useRowLimit(scope)` only stores `{ scope, limit }` and updates state in `more()` ([T-7019-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7019-plan.md#L55-L57)), scrolling scope A (e.g. world = `null`, `limit = 240`), panning to B (`"tokyo"`, reads 80), and panning back to A without scrolling in B matches `state.scope === scope` and mounts all 240 rows in one task. Fix: increment a `useRef` generation counter whenever `prevScope.current !== scope`, key state by `gen` (not `scope`), compute `more` from `(s.gen === gen.current ? s.limit : ROWS_FIRST) + ROWS_MORE`, and keep `key` on `<MoreRows>` ([StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L368)).
- **`sc` not in scope before early return**: [StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L270-L278) computes `sc` at line 278 *after* `if (!w) return null;` (line 271), and in [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L494-L532) `sc` is nullable before line 532. Pass `sc?.zone ?? null` (computing `sc` or `scopeZone()` before the early return in `StationsTab`).
- Readers verified by grep: `MoreRows`/`ROWS_FIRST`/`ROWS_MORE`/`rows-more` only in [StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L141-L155) and [style.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L824); `LinesTab`'s `groupRows` only at [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L766-L833) (drop unused `Fragment` import if none left).

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L311) carries no goal tag in its head line. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true; Track 4 and Track 9 are untouched (no refusal, rollback, or undo).

CHECK: PASS WITH FIXES
