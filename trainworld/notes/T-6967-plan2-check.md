VERDICT: simplest
Reusing the existing `v_wire` / `v_wire_hw` varyings and `HSR_WHITE_SHARE` in `STROKE_VS` gives high-speed lines identical geometry to regular lines with ~10 shader lines, no new pass, varying, uniform, flag, or constant ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L601-L618), [strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L21)).

2. edit time ok
Render-only vertex shader change in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L601-L606); no CPU, sim, or save work.

3. derived state: none
Computed directly per vertex from existing stroke quantities (`lineWidth`, `pairW`, `cw`).

4. visible: as asked
Matches Anita's 12-18 11:10 rule ([T-6967-next.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6967-next.md#L7-L14)) and the orchestrator's settled Traffic pale-band rule; the zoomed-out-to-zoomed-in split between ~z15.5 and z16.5 on doubles is the smooth transition between her two stated looks.

4b. limits: ok
No fixed speed/memory stop rules, no track rules or penalties removed; the changed test expectations in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L161-L194) and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L230-L232) are named and replace T-6900 I-B's "the gap is the white".

5. gaps: two fixes needed in `STROKE_VS` / test deletes:
- **Ribbon-on-double bug (`LINE_GAP` + `2 * innerGap + lineWidth`):** `LINE_GAP` is set whenever `builtLine && lfm > 0.0` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L597-L599)), which is still true inside a Line-view **ribbon** on double track (`shared == true`, `paired == 1.0`, `pairW == 0.0`), where `w` includes `+ abs(pairEdge) * bandOn` and `- u_band_gap` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L439-L449)):
  - On a 3-line ribbon (`pairEdge == 0`), `d = 2 * innerGap + lineWidth = w - lineWidth = -u_band_gap < 0`, so `d/2 * min(1, d / lineWidth)` multiplies two negatives into a positive offset and `v_wire_hw` uses `lineWidth` instead of `cw` (>1/3 of the drawn band).
  - On a 2-line ribbon (`pairEdge > 0`), `d = pairEdge - u_band_gap > 0`, which splits a single ribbon band's white into two offset wires and shrinks `v_wire_hw` from `cw` to `lineWidth`.
  - **Fix:** Gate the two-track white on `builtLine && pairW > 0.0` (not `LINE_GAP`) and use `d = pairW` directly (as tram wires already do at [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L610)). When `!shared`, `pairW === 2 * innerGap + lineWidth` identically (both pre-floor); in a full ribbon (`pairW == 0`), it falls through to the one-stroke branch (`HSR_WHITE_SHARE / 2 * cw`, offset `0`). This also avoids needing `strokeFlag` in `strokeWidth.test.ts`'s JS eval harness ([strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L41-L46), [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L57-L66)).
- **Omitted test assertions in Deletes:** [T-6967-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6967-plan2.md#L83-L84) omits `pair.offset === 0` at [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L161) and `col.offset === 0` at [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L230), both of which also change when `v_wire.w > 0`.
- **Readers, done command, fixture:** Verified by `git grep` (`HSR_WHITE_SHARE`, `v_wire`, `LINE_GAP`, `innerGap`, `STROKE_VS`) — the Readers table matches master, and the done commands and sweep check are complete. (Note for the worker's visual sweep: [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L704) uses `rWire = max(v_wire_hw, 0.5)` when `v_wire.w > 0`, which can show subpixel peak variation on thin <3 px strokes like the Swan St box if `v_wire_hw < 0.5`.)

6. goal L1 still untrue: one-stroke and per-track line widths still differ (e.g. near island platforms, 10.7 vs 8.0 px zoomed out); held by T-6592 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L720-L722)).
goals: none further away

CHECK: PASS WITH FIXES
