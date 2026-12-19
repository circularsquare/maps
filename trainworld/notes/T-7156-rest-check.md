VERDICT: simplest
Reading a pair-crossover row's own rail endpoint (`rx`, `ry`) in `drawnEnd` ([drawnJoins.ts:50-82](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L50-L82)) fixes the false `parted rails` check directly with no sim changes, no new state, and no loosened tolerance (`I5_JOIN_M` stays 0.5 m).

2. edit time ok
`drawnJoinBreaks` runs only in `checkDrawn` ([clockInvariants.ts:44](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L44)) during the dev/8800/`?invariants=1` idle and opening sweeps, never on edits, trials, or previews.

3. derived state: none
The change only adjusts how `drawnEnd` reads existing `LineRails` and `LineEntry` data during the invariant check.

4. visible: as asked
Nothing changes on the map; players never see the dev-only banner, and her Tashkent save opens without the spurious drawing banner.

4b. limits: ok
No fixed speed or memory stop rules (stop rules are functional: master still showing `15 -> 0`, or a visible jump in the piece-13 screenshots). No penalty, rule, or test limit is removed (`F_PAIR_XO` at [drawnJoins.ts:61](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L61) is dead because `rowSegs` is filled at [networkLines.ts:1269-1282](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1269-L1282) before `F_PAIR_XO` segments are appended at [networkLines.ts:1285-1302](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1285-L1302)). 0 track rule rows added or rewritten.

5. gaps: one bug in how `drawnJoinBreaks` identifies pair-crossover rows (readers table, done commands, fixture [trainsworld-tashkent-day-1.save](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/d-tash/trainsworld-tashkent-day-1.save), and no-new-mode / no-pricing checks otherwise ok):
- **`pairCrossovers(lr)` deduplicates to one `DrawnLineRow` per `(pair, piece)`:** [railPolylines.ts:55-58](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L55-L58) keeps only a single row per `(pair, row.piece)` (preferring non-faded) so `networkLines.ts` does not double-draw a two-way crossover. If `drawnJoinBreaks` builds a `Set<DrawnLineRow>` from `pairCrossovers(lr)` ([T-7156-rest-plan.md:45-46](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7156-rest-plan.md#L45-L46)), any second row on the same crossover piece inside the same `LINE_PAIR` stroke (e.g. return run on a two-way crossover, spine + branch, or faded + running) is missed and still reads the host rail. **Fix:** share a one-line predicate `isPairCrossover(lr, row)` in [railPolylines.ts:53-54](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L53-L54) (`const p = lr.strokes[row.drawnBy]; return !!p && (p.flags & LINE_PAIR) !== 0 && row.piece !== p.piece`, called by both `pairCrossovers` and `drawnJoinBreaks`), or match by `(pair, row.piece)` instead of `DrawnLineRow` identity. (Also drop the unused `F_PAIR_XO` import at [drawnJoins.ts:1](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L1) when removing the dead branch at `:61`.)
- **Minor:** `drawnEnd` is unexported ([drawnJoins.ts:50](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L50)); the new [drawnJoins.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.test.ts) case should test through `drawnJoinBreaks` (already exported) and include a second row on the same crossover piece to guard the fix above.

6. goal L2 still untrue: T-7156 has no `{serves:...}` goal tag in [TASKS.md:734](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L734), and this plan only clears the Tashkent dev banner while zoomed-out ribbon/join issues on other saves remain; held by T-7174 (and T-7179).
goals: none further away

CHECK: PASS WITH FIXES
