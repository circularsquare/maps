VERDICT: simplest

1. Simplest model: deleting the second list (`ExactStops`) and drawing exact lines through `l.stops` / `stopRow` with one pure helper (`exactPlaces`) is simpler than keeping two lists or altering `l.stops` (which service/demand matches against, [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1438-L1457)).
   rule: An exact line uses the normal stop list with each stop's running-order numbers before its name and its edit buttons acting on the marked number; exceptions: (1) a way-back-only station omitted from `l.stops` gets its own row between the rows it runs between, without a time — keep (otherwise way-back-only stops like Sao Paulo R2's vanish from the list); (2) while editing, the dot click, Open loop button, "+ N stations passed" row, and a loop's closing row are hidden, plus boardings and bullets — keep (those actions change more than one stop, and hiding boardings/bullets makes room for the three row buttons).

2. edit time ok — app-only inspector render (`exactPlaces` is O(visits + vias) for the open line); no Rust or whole-world work.

3. derived state: none — `exactPlaces` is pure and recomputed on render; the marked number is kept by `Visit.n` and resolved via existing `placeNow` ([exactRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.ts#L98-L108)).

4. visible: as asked — matches players' request for the normal stop list on Exact stops and Anita's one-stop-per-click rule; counting stations matches every other line.

5. limits: ok — no speed/memory thresholds, no rules/penalties/refusals removed or loosened, no track-rules rows touched.

6. gaps:
   - **`Visit.place` on turned lines:** `line_visits` emits `place` as an index into `l.stops` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L174-L193)), whereas `turned.rows` folds stem passes into `TurnRow.occ` ([turnedLine.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/turnedLine.ts#L26-L30)). `exactPlaces` must match `Visit.place` against `row.occ` (not `row.i` or row index), or return-pass calls on a turned line's stem will be treated as unlisted/past-the-end.
   - **Unlisted calls in `RelatedStops`' `after` slot:** the plan's claim that all three lists show unlisted calls "with no code of their own" fails in three places in `RelatedStops`:
     1) [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L906) only passes `after` when `editingStops || !!st.vias?.length`; it must also pass `after` when an exact line has unlisted calls.
     2) [RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L155-L169) only calls `after` under the last row when `turnRows` is truthy; on a non-turned loop (`loopOnce`), `after(n - 2)` (the closing hop of a circle) is never called.
     3) [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L495) sets `.stops.related-rows li::before, .stops.related-rows li::after { display: none; }` because `RelatedStops` draws stop dots in SVG only for `li[data-r]` rows ([RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L115), [L194-L203](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L194-L203)). An unlisted call in `after` gets no half-dot in `RelatedStops` unless CSS restores a dot on `--spine` or `RelatedStops` renders it.
   - **Other exact-specific code in `LineInspector.tsx`, `ExactStops.tsx`, `style-inspector.css`, `exactRows.ts`:**
     - [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L610-L616): `plain` gates both `stopPicks` (`StopChip`) and `useRailRows`. `useRailRows` must now run for exact lines with the visit count (`exactRows(...).length`), not `l.stops.length`, or `useRowAdd` ([ExactStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ExactStops.tsx#L79-L81)) won't clear `stopRowAdd` when adding a second-direction call at an already-listed station. State explicitly that `stopPicks` stays off for exact lines (and whether `RelatedStops`' `adder` at [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L907) stays off while editing an exact line).
     - [ExactStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ExactStops.tsx#L101): `waypointRows` sets `before: reverse` for simple lines; on an exact line, plan item 4 says "after" means in running order, so `before` must be `false` on exact lines even when `reverse` is `true`.
     - [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L356-L360): `.stops:is(.exact, .ferry-ports) .btn.icon.mini...` will stop matching once `ul.stops.exact` is removed unless `.exact` stays on the `ul` or the selectors are updated.
     - [exactRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.ts#L112-L116) and [exactRows.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/exactRows.test.ts#L100): update the existing assertion on `displayedStopCount` (currently expects `6`), and include unlisted way-back-only stations in the count so Helsinki Line 14 (0 `l.stops`, 1 unlisted call) isn't shown as "0 stops" and Sao Paulo R2 isn't off by 1.
     - [checks/lib/reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L177) (noted in plan) and [checks/lib/actions.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/actions.mjs#L681-L687): `addExactStop` waits for `stops.length > before`, which won't increase when adding a second-direction call at an existing station row.
   - **Fixture path & test command:** name the verified save path `artifacts/trainworld/saves/t7253-sao-paulo-day-925.save`, the allowed test command `npm run test:ts --prefix trainworld/app src/game/exactRows.test.ts` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210)), and the docs heading `docs/ui-building.md` "Exact stops" for the new `exactRows.test.ts` comment. Budget row ("App logic") matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).

## Goals

T-8202 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L323-L325)) has no goal id in its head tag.
goals: none further away

CHECK: PASS WITH FIXES
