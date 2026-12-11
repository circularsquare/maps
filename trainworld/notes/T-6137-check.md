VERDICT: simplest
- Packing the two 3-bit looks (`L`, `R`) into free bits 16–21 of `a_flags` (above `F_HOLE` = bit 15 in [strokeSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeSlots.ts#L8), exact in float32 below 2²⁴) reuses the existing segment attribute, post ([strokePost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokePost.ts#L65-L68)), and LOD ([strokeLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeLod.ts#L126)) with no new buffer or texture.
- Merging `u_by_level`/`u_by_speed`/`u_by_profit` into `u_paint` (matching `paintCode` in [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L95)) and sharing one GLSL `DIRECTION_GLSL` between `STROKE_VS` and `oneWayMarks.ts` deletes the duplicated CPU heading math (`chevronLook` drops `dx, dy`).

2. edit time ok
- No whole-world scan inside a loop, no skipped cache, no whole-save work on edits or previews. Way/mark edits already mark the row changed in [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L492-L501) (`edgeSame`), so `buildEdges` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L543-L582)) remakes only the changed piece; full builds add one `trackLook` per track (linear).

3. derived state: 6 look bits (bits 16–21) in `EdgeEntry.flags` / `TrackStrokes.flags` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L575-L622)), copying the sim's ways and marks from `ClockEdge` rows
- Single owner `buildEdges#piece`, kept in sync via its `looks` cache key (refreshed when `edgeSame` marks a row new).

4. visible: as asked
- Colours each track's own line by heading (red east, blue west, purple north, yellow south), two-way grey, turning along curves, automatic tracks paler, darker chevrons on top (matching Elevation/Speed/Profit). The zoomed-out single-line grey default for opposite-way doubles is flagged in "Calls for Anita".

4b. limits: ok
- Stop rule ([T-6137-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6137-plan.md#L134)) checks behaviour (colour flips after Reverse, no shader compile error) with no fixed speed or memory numbers; no penalty, rule, or test limit is removed.

5. gaps: one broken test assertion and two minor notes
- **Test breakage (`oneWayMarks.test.ts` case 2):** the plan says "cases 2-3 unchanged" ([T-6137-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6137-plan.md#L128)), but case 2 filters out two-way chevrons with `if ((buf[o + 11] & 7) !== 4)` ([oneWayMarks.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.test.ts#L66)). Under the new look bits (way `1`/`3`, set bit `4`), two-way auto is `3`, so case 2 will fail unless updated to `(buf[o + 11] & 3) !== 3`.
- **Reader table omission (no code impact):** [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L341) also reads `trackIsSet` (unchanged by this plan). All other readers of `u_by_*`, `chevronLook`, `TrackChevronStyle`, `u_darken`, `headingColoursOf`, `a_flags`, `F_HOLE`, and `oneWayTrack` match master.
- **`rightHand` incremental guard (minor):** `buildEdges` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L543)) does not check `s.rightHand` on its `dirty`/`loopSame` path (unlike [networkMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkMarks.ts#L200) and [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L410)). In live play `flipSide` calls `restart` → `forget(true)` → `stateRows.reset()` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1033-L1034), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L165)), forcing `diff = null` and a full rebuild, so it is safe in play; guarding `LoopKept` on `rightHand` is optional hardening if `NetCache` is ever reused across a `rightHand` flip.
- Done commands (`npm run check`, `npm run test:ts`, `play.mjs` on `T-007-real-nyc.save`, `boot-smoke.mjs --city nyc`, `gates.mjs --change feature`) are valid; no edit-pricing path is affected.

CHECK: PASS WITH FIXES
