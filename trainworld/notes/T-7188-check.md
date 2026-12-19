VERDICT: simplest
Unifying ribbon membership (`n > 0`) in [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L468-L487) deletes four caller-side gates, and reading the sim's existing `shared_mid` in [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L317-L349) keeps R38's pull single-sourced rather than repairing gaps after the fact. Changing the gate alone breaks packed lone rows (probe: 134 -> 192).

2. edit time ok
[networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1208-L1210) passes `q.mid` by reference; [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L335-L337) reads `mid` per covered track alongside the `WeakMap`-cached `railProfile` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L125-L151)). No whole-world scan or per-edit whole-save work is added.

3. derived state: none
`SlotStroke.mid` is a read-only reference to `DrawnLineRow.mid` from the sim; no second copy is stored or repaired after edits.

4. visible: as asked
Removes the 2-4 px sideways jogs where a lone line's row meets its pair at zoom 15-16 on the five held saves and Tashkent, in both packed and published builds.

4b. limits: ok
Stop rules compare master and tree in the same run (no fixed speed/memory numbers), no penalty/rule/test limit is removed, and 0 track rule rows are added or rewritten.

5. gaps: three fixes needed in L2 before launch
- **`strokeWidth.test.ts` will fail (omitted from Readers and Production files, and contradicts line 100 "pass unchanged"):** [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L151-L152) asserts verbatim `STROKE_VS.includes("... n > 1.0 ? 1.0 : 0.0);")`, and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1042-L1047) compiles `LINE_SHIFT_GLSL` with `new Function(..., "inRibbon", ..., shiftBody)`, which breaks if `inRibbon` is renamed or calls a new GLSL helper. Update [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L151) and [:1044](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1044) alongside [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L199-L204) and add it to Production files.
- **`ribbonSlots.ts` cache invalidation misses `SlotStroke.mid`:** [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L100-L104) (`shapeOf` and `sameStrokes`) will reuse stale `LineSlots` if an edit changes a row's `shared_mid` without changing `e/w0/w1/rev/key/tracks/drawnOff/rowEnds/drawn`. Include `x.mid` in `sameStrokes` (`sameBytes`) and `shapeOf`.
- **`railMean` vs `valAt` contradiction:** plan line 92 says "`#railMean` / `#members` take a covered track at its R38 place (packed)... `valAt` unchanged", but [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L431) (`valAt`) calls `railMean(e, tracks, f)` to subtract the stroke's own rail offset. If `railMean` itself adds `mid`, `valAt` will subtract `mid` back out; add `mid` only on the `members` (place) side so `valAt` still subtracts the raw rail offset.
- Note on [oneWayMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L83-L86) and [:605-611](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L605-L611): `band.n` is already available (`trainChevrons` reads `bandAt`, and `setNetwork` receives `bands: Int16Array`), and `a_more.w` (`chevronLook`) is unused for loop chevrons (`lone` only at [:433](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L433)); passing `n` rather than falling back to `loss > 0.0` avoids leaving lone one-way loop chevrons double-shifted against their stroke.

6. goal L2 still untrue: 6 class-C pair-to-pair sideways steps remain on day-77/99/121; held by T-7189
goals: none further away
No track, line, performance, or demand goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44) is made less true; L2 ("no gaps at joins") moves closer (134 -> 6 on held saves, 8 -> 0 on Tashkent).

CHECK: PASS WITH FIXES
