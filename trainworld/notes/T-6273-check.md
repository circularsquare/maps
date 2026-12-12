VERDICT: simplest
- Ribbons must distinguish a member's stretches so Traffic view can ease across width changes at stops ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L506-L512), [trafficBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trafficBands.ts#L117-L131)); keying ribbons by `(l.stops[s], occurrence)` instead of stretch index makes ribbon identity invariant to renumbering, and translating `key -> stretch` once in `tableOf` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L178-L204)) keeps the `SlotTable` format and [trafficBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trafficBands.ts) / [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts) untouched.

2. edit time ok
- Adds O(stops) key building per line in `planOf` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1089-L1108)), O(strokes) multiset diff for `moved` lines only, and O(strokes) `key -> stretch` map per line inside `tableOf` (only when `any || whole`). Removes the full-route `dirty` spread ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L101-L111)) and `lineSlots` rebuilds for lines beside unchanged stretches; `st.table` reference stability for [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L221-L225) is preserved.

3. derived state: `SlotState.table`'s stretch numbers, rebuilt from keys in `tableOf` only
- `SlotStroke.key` is computed fresh per call in `planOf` (like `stretch`); `st.lines` already stores `{ strokes, out }` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L60)) and refreshing `strokes` on every call keeps `tableOf`'s lookup and freshness check in sync with no new cached structure.

4. visible: as asked
- Faster stop clicks, reorders, and group-panel end-stop drops only; Line and Traffic view rendering, numbers, and strings are unchanged.

4b. limits: ok
- Step 1's stop rule compares `n.lines.slots` against `b.corridors` and the rest of the same master row (no fixed ms threshold), and Done compares against master's `t6273steps` row. No penalty, rule, or test limit is removed.

5. gaps: none
- Verified all readers via `git grep` across `trainworld/app/src` (`SlotStroke`, `SlotState`, `ribbonSlots`, `readSlotTable`, `sameSlotTable`, `.ribs`, `.cov`, `.ribId`): every call site matches the plan's readers table (minor doc typo at plan line 95: "4 files change" vs the 3 listed under Production files).
- Both `?patch=check` paths remain sound: `lineText` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L150)) compares keyed ribbons against a fresh keyed pass, and `clockPost.ts:388` ([clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L387-L390)) runs `sameSlotTable` on the translated `tableOf` output.
- Done commands, NYC fixture (`T-007-real-nyc.save`), `edit_bench` budget row, and `t6273steps` wait condition (not yet in `edit-ledger.jsonl`) are all accounted for; no edit pricing/charging paths are touched.

CHECK: PASS
