VERDICT: simplest
1. Reuses `Strokes.dist` (already posted in [strokePost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokePost.ts#L33) and preserved by simplified copies in [strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L269-L324)), `a_full.y`, existing wire varyings, and bit 31 of `v_stroke_flags`, with one shared `LINE_LOOKS` table replacing duplicate chains in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L821-L826) and [lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L94). Computing continuous phase once in `linePhases(lr)` is necessary because `fullAttr` resets at every edge boundary ([rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L265)) and `rowStrokes` resets `d = 0` on every shared stroke via `chain = NaN` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L884-L896)).
   rule: A line on rubber-tired track has a thin black middle (1/8 of its width), and a line on monorail track has evenly spaced white dots (1/3 of its width), one down a double until its tracks part and then one down each track; exceptions: no dots on a crossover folded into a double (`!pairXo`) — keep (a ~40 m folded crossover lies right beside the double's stroke and would put a stray dot next to the double's own).

2. edit time ok
   `linePhases(lr)` runs only in `rowStrokes` for `l.type === "monorail"` when that line's `LineEntry` is actually rebuilt ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L993-L1000)), walking its own rows once. `fullAttr` adds an O(1) flag check and unchanged runs are still copied without recomputing ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L707-L714)); `dotSpacing` is O(1) per frame in `strokeUniforms`.

3. derived state: none
   `Strokes.dist` and `a_full.y` already exist and are refreshed on the existing line-rebuild and patch paths; no new cache or sync point is added. Look flags are unified behind `LINE_LOOKS` in [networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L60-L75), and `dotSpacing` reads `lineWidthPx` ([strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L69-L71)) directly.

4. visible: as asked
   controls: none new
   Matches Anita's request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L227-L229); Step 7 (schematic) is held back for her look check on the map first.

5. limits: ok
   No fixed speed or memory stop rule (the 10% join-gap stop rule is geometric spacing accuracy). No penalty, track rule, or test limit removed; the two updated `lineLook` expectations in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L698-L700) are approved in the plan.

6. gaps: none
   - Readers checked: all 6 callers of `fullAttr` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L712-L714), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L252-L623)) pass `Strokes` (which has `flags`); `lineLook` callers ([networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L68), [lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L94-L131)) handle `F_MONORAIL` and `F_RUBBER` cleanly with `lookWidth` staying 1; bare-track `rubber` in [strokeShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeShaders.ts#L594) gets the `u_kind != 1` guard; `trainChevrons` ([oneWayMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L73-L82)) handles negative `dist` safely; `aheadStrokes` ([lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L76-L97)) gets `dist` copied as planned; `cache.stale` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L109)) already covers all inputs to `u_dots`.
   - Master claims and commands verified against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210) (`npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts` and `drawnJoins.test.ts`, typecheck, `play.mjs`, `tools/changelog.py`), [docs/ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L155-L170), and the UI budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118). Existing tests (`strokeWidth.test.ts`, `drawnJoins.test.ts`) are extended in place.

## Goals

No goal ID in T-8522's head tag (`[P2] {L:map-look}`).
goals: none further away

CHECK: PASS
