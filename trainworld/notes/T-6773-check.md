VERDICT: simplest
Storing `anchor: Anchor` once on `Entry` ([pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L78-L97)) and shifting lazily in `atNow(e)` on read (`compose`) and before merge (`pendingSent`, `pendingWord`) avoids both rewriting every `ahead()` caller/buffer to lng/lat and splitting `aheadParts`'s joined GPU buffers per anchor ([lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L225-L293)).

2. edit time ok
`atNow(e)` is a single reference comparison when the anchor has not moved; on an anchor move it shifts only the few pending entries' own points once. `pendingTaken` ([pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L422-L447)) only checks pending entries (`entries.some(...)`), with no whole-world scan or per-edit work added.

3. derived state: none
`Entry.anchor` is the coordinate unit of `Entry.show`, written with it at creation (`ahead`, `pendingSent`, `pendingWord`), replacement (`Ahead.set`), and shift (`atNow`), all inside [pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts).

4. visible: as asked
Placed track and station boxes stay drawn where placed across an anchor move until the network holding them arrives; no new controls or player text.

4b. limits: ok
The probe compares master against the change on geometry distance (100 km jump vs < 2 m), with no fixed speed or memory limit and no penalty, rule, or test limit removed.

5. gaps: two fixes needed before launch (readers table, done command, fixture [trainsworld-north-america-day-792.save](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save), and standing checks verified; no off-by-default setting and no post-edit pricing step added)
- **Worker-only import boundary (`movedStrokes`):** the plan puts `movedStrokes` in [network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L1-L4) and imports it from main-thread [pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts). `network.ts` is explicitly worker-only ("never pulling worker-only modules (`lineBands`, `corridors`, `facilityPlace`, `buildingNet`, `terminalBays`) into the UI bundle"). `repacked` already lives in shared [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L1-L4) ([trackStrokes.ts:223](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L223)). **Fix:** export `movedStrokes` from `map/trackStrokes.ts` (add it to Production files), call it from both `game/pending.ts` and `map/network.ts` `shiftNetCache`.
- **Double-shift in `movedRawStations`:** the plan shifts `st` x/y, `shape` mx/my, and `line` x/y ([T-6773-plan.md:56](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6773-plan.md#L56)). In the code, `shape.xy` and `line` are offsets *from* `a_st.xy` ([rendererShaders.ts:735](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L735), [rendererShaders.ts:742](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L742), [rendererShaders.ts:798](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L798) `vec2 mid = a_st.xy + a_shape.xy;`, [stationGeometry.ts:40-56](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L40-L56), [stationGeometry.ts:152](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L152)). Shifting them would double-shift `mid` by `(2*dx, 2*dy)` and break undo stand-in stations across an anchor move. **Fix:** `movedRawStations(r, dx, dy)` must shift only `st` x and y every 3; `axis`, `shape`, and `line` stay untouched.

6. goal P1 still untrue: on big saves an anchor move still holds edits ~11 s and other edit-path waits remain; held by T-6774, T-6766, T-6767, T-6772 ([TASKS.md:205-220](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L205-L220), [GOALS.md:33](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L33))
goals: none further away

CHECK: PASS WITH FIXES
