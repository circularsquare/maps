1.
VERDICT: simplest
Reuses the sim's existing per-rail crossover rows (`drawnBy`) and the pair's `SlotStroke` / `BandProfile` without adding a `ribbonSlots` entry, vertex attribute, or sim change. Consolidates the pair-crossover `flip` logic into one helper ([railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts)) and the middle-opening cut into one GLSL helper ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts)).

2. edit time ok
`pairCrossovers` is a single linear pass over `lr.rows` (replacing the existing pass in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1167-L1189)); `rowStrokes` only runs on lines whose `lr.key` or slots changed and appends a few segments per absorbed crossover. No whole-world scan or skipped cache.

3. derived state: none
The extra crossover strokes are emitted into `LineEntry.strokes` during `rowStrokes` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1234-L1263)), which is already keyed and invalidated by `lr.key` and `slots`. `pairCrossovers` is pure.

4. visible: as asked
Matches Anita's 12-18 ask: crossovers a line's trains take appear in the line's colour as the double's middle opens, unused legs stay grey (after T-7082), and zoomed-out doubles and `drawnOff` pairs (Lady Lane) stay unchanged.

4b. limits: ok
All three stop rules compare against master in the same run (no fixed speed or memory thresholds), no penalty/rule/test limit is removed, and [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L174) only adds `pairCrossovers` to E19's code column (0 rule rows added or rewritten).

5. gaps: two bugs in `rowStrokes` / `pairCrossovers` for absorbed crossovers
- **Flipped window in `bandPoints` when `flip === true`**: The plan passes `rev = s.rev !== flip` with the pair's window `s.w0, s.w1` into `addAlong` ([T-7087-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7087-plan.md#L42-L44), [T-7087-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7087-plan.md#L65-L68)). Because [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L569) (`cut_rows`) splits host rows at crossover ends, `[s.w0, s.w1]` is usually a partial window, and [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L745) stores `prof` knots on `[s.w0, s.w1]` (when `!s.rev`) or `[1 - s.w1, 1 - s.w0]` (when `s.rev`). In [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L462-L464) and [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L515) (`bandPoints`), `f = reverse ? 1 - pieceAt(m) : pieceAt(m)`, so flipping `rev` without passing `[1 - s.w1, 1 - s.w0]` samples `prof` outside the pair's knot range and clamps to the wrong end. **Fix:** pass `w0 = flip ? 1 - s.w1 : s.w0`, `w1 = flip ? 1 - s.w0 : s.w1` alongside `rev = s.rev !== flip`.
- **Duplicate crossover rows in one pair group**: In [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L737-L739) (`stroke_groups`), a two-way crossover (used by both runs or a spine and branch) adds multiple `lr.rows` on the same `row.piece` with the same `drawnBy`. `planOf` deduplicated `xoEnds` by point ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1164-L1166)), but drawing every member row in `rowStrokes` would overdraw the same crossover twice and double-blend alpha during fade-in and on faded lines. **Fix:** deduplicate `pairCrossovers` per `(pair, row.piece)` (preferring a non-`LINE_FADED` row over a faded one).
- Readers, flag bit `1024` ([networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L25-L45), [strokeSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeSlots.ts#L8)), `strokeLod` flag breaks ([strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L147), [strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L184)), `strokeWidth.test.ts` ([strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L335)), done commands, and real-save fixtures check out; no new off-by-default setting and no edit pricing touched.

6.
goal L3 still untrue: lines on shared track can still be pulled together rather than only pushed apart, and splits/crossovers at mid zoom still need T-7025; held by T-6495 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L785)) and T-7025 (landing before this).
goals: none further away (L1 widths unchanged, L2 no join gaps, L4 trains untouched, no new refusal or rollback).

CHECK: PASS WITH FIXES
